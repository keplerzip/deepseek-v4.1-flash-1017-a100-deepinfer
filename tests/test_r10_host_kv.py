"""R10 host data and native vLLM integration tests. No CUDA probes."""
import hashlib
import os
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import build_offloading_config
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec, FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec,
    KVCacheTensor, SlidingWindowSpec,
)
from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext, make_offload_key
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig, OffloadingConfig, OffloadingGroupConfig,
    OffloadingModelConfig, OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

from adapter.host_kv_budget import GIB, configure_host_kv
from adapter.host_ram_store import HostRamStore

PAGE = 4096


def row(byte):
    return memoryview(bytes([byte]) * PAGE)


def wait_for(predicate):
    deadline = time.monotonic() + 8
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Host tier failed to complete a local transfer')
        time.sleep(0.003)


class HostStoreTests(unittest.TestCase):
    def test_default_whole_node_plan_and_zero(self):
        cfg = {}
        plan = configure_host_kv(cfg, 768, headroom=1000 * GIB)
        self.assertEqual((plan['capacity_gib'], plan['staging_gib'], plan['bulk_limit_gib']),
                         (768, 32, 736))
        self.assertEqual(plan['reserve_gib'], 500)
        native = KVTransferConfig(**cfg['kv_transfer_config'])
        self.assertEqual(native.kv_load_failure_policy, 'recompute')
        self.assertNotIn('block_size', native.kv_connector_extra_config)
        self.assertEqual(cfg['prefix_cache_retention_interval'], 1024)
        for requested, headroom, expected in [(768, 220*GIB, 220), (768, -GIB, 0),
                                               (0, 1000*GIB, 0)]:
            config = {}
            p = configure_host_kv(config, requested, headroom=headroom)
            self.assertEqual(p['capacity_gib'], expected)
            self.assertEqual('kv_transfer_config' in config, expected > 0)

    def test_large_logical_size_sparse_actual_bytes_and_reset(self):
        store = HostRamStore(736 * GIB, PAGE, lambda: 2 * GIB)
        self.addCleanup(store.close)
        self.assertEqual(store.stats()['bulk_allocated_bytes'], 0)
        self.assertTrue(store.store(b'a', row(17)))
        self.assertEqual(store.stats()['bulk_allocated_bytes'], PAGE)
        dest = memoryview(bytearray(PAGE))
        self.assertTrue(store.load(b'a', dest))
        self.assertEqual(dest, row(17))
        store.clear()
        self.assertFalse(store.load(b'a', dest))
        self.assertEqual(store.stats()['bulk_allocated_bytes'], 0)

    def test_byte_exact_read_and_hole_punch_at_end_of_736_gib(self):
        size = 4 << 20
        headroom = [2*GIB]
        store = HostRamStore(736*GIB, size, lambda: headroom[0])
        self.addCleanup(store.close)
        # Exercise Linux 64-bit offsets without committing hundreds of GiB.
        store._next_slot = store.limit - 1
        value = memoryview(bytes(range(256))*(size//256))
        self.assertTrue(store.store(b'last-slot', value))
        self.assertEqual(os.fstat(store._fd).st_size, 736*GIB)
        copy = memoryview(bytearray(size))
        self.assertTrue(store.load(b'last-slot',copy))
        self.assertEqual(copy,value)
        self.assertEqual(store.stats()['bulk_allocated_bytes'],size)
        headroom[0] = -size
        wait_for(lambda: (store.reclaim(), not store.contains(b'last-slot'))[1])
        self.assertEqual(store.stats()['bulk_allocated_bytes'],0)

    def test_pressure_cannot_evict_inflight_reader_or_cross_keys(self):
        room = [GIB]
        store = HostRamStore(2 * PAGE, PAGE, lambda: room[0])
        self.addCleanup(store.close)
        first = make_offload_key(b'prefix-content', 1)
        second = make_offload_key(b'prefix-content', 2)
        self.assertTrue(store.store(first, row(41)))
        self.assertTrue(store.store(second, row(91)))
        started, release = threading.Event(), threading.Event()
        preadv = os.preadv
        def slow_read(*args):
            started.set()
            if not release.wait(4):
                raise TimeoutError()
            return preadv(*args)
        dst = memoryview(bytearray(PAGE))
        with patch('adapter.host_ram_store.os.preadv', slow_read), ThreadPoolExecutor(1) as pool:
            future = pool.submit(store.load, first, dst)
            try:
                self.assertTrue(started.wait(4))
                room[0] = -2 * PAGE
                wait_for(lambda: (store.reclaim(), not store.contains(second))[1])
                self.assertEqual(store.stats()['bulk_allocated_bytes'], PAGE)
                self.assertFalse(store.store(b'third', row(54)))
            finally:
                release.set()
            self.assertTrue(future.result())
        self.assertEqual(dst, row(41))
        wait_for(lambda: (store.reclaim(), not store.contains(first))[1])
        self.assertEqual(store.stats()['bulk_allocated_bytes'], 0)

    def test_lru_short_write_and_retry(self):
        store = HostRamStore(2 * PAGE, PAGE, lambda: GIB)
        self.addCleanup(store.close)
        self.assertTrue(store.store(b'a', row(1)))
        self.assertTrue(store.store(b'b', row(2)))
        self.assertTrue(store.contains(b'a'))
        self.assertTrue(store.store(b'c', row(3)))
        self.assertFalse(store.contains(b'b'))
        with patch('adapter.host_ram_store.os.pwrite', return_value=1):
            self.assertFalse(store.store(b'd', row(4)))
        self.assertFalse(store.contains(b'd'))
        self.assertTrue(store.store(b'd', row(4)))
        dst = memoryview(bytearray(PAGE))
        self.assertTrue(store.load(b'd', dst))
        self.assertEqual(dst, row(4))

    def test_short_restore_invalidates_and_can_be_refilled(self):
        store = HostRamStore(PAGE, PAGE, lambda: GIB)
        self.addCleanup(store.close)
        self.assertTrue(store.store(b'retry', row(53)))
        with patch('adapter.host_ram_store.os.preadv', return_value=7):
            self.assertFalse(store.load(b'retry', memoryview(bytearray(PAGE))))
        self.assertFalse(store.contains(b'retry'))
        self.assertTrue(store.store(b'retry', row(53)))
        dest = memoryview(bytearray(PAGE))
        self.assertTrue(store.load(b'retry', dest))
        self.assertEqual(dest, row(53))

    def test_readers_never_see_partial_publish(self):
        store = HostRamStore(PAGE, PAGE, lambda: GIB)
        self.addCleanup(store.close)
        started, release = threading.Event(), threading.Event()
        pwrite = os.pwrite
        def slow_write(*args):
            started.set()
            if not release.wait(4):
                raise TimeoutError()
            return pwrite(*args)
        with patch('adapter.host_ram_store.os.pwrite', slow_write), ThreadPoolExecutor(1) as pool:
            future = pool.submit(store.store, b'x', row(22))
            try:
                self.assertTrue(started.wait(4))
                self.assertFalse(store.contains(b'x'))
                self.assertFalse(store.store(b'y', row(11)))
            finally:
                release.set()
            self.assertTrue(future.result())
        self.assertTrue(store.contains(b'x'))


class EngineTierTests(unittest.TestCase):
    def test_post_model_budget_is_shared_by_all_ranks(self):
        from adapter.host_offloading_spec import stage_budget
        with TemporaryDirectory() as directory:
            def choose(rank):
                return stage_budget(directory, 'same-engine', 32*GIB, 736*GIB,
                                    lambda: (240+rank)*GIB)
            with ThreadPoolExecutor(8) as pool:
                plans = list(pool.map(choose, range(8)))
            self.assertEqual(len(set(plans)), 1)
            staging, bulk = plans[0]
            self.assertGreaterEqual(staging+bulk, 240*GIB)
            self.assertLessEqual(staging+bulk, 247*GIB)
            self.assertEqual(staging, (staging+bulk)//8)
            self.assertEqual(stage_budget(directory,'new-model',32*GIB,736*GIB,
                                          lambda: -GIB), (0, 0))

    def test_zero_post_model_headroom_serves_with_zero_offload_slots(self):
        opts = {}
        configure_host_kv(opts,768,headroom=1000*GIB)
        extra = opts['kv_transfer_config']['kv_connector_extra_config']
        with TemporaryDirectory() as directory, patch.dict(os.environ, {'DEEPINFER_KV_STAGING_DIR':directory}), \
             patch('adapter.host_offloading_spec.memory_headroom',return_value=-GIB):
            extra['secondary_tiers'][0]['status_path'] = str(Path(directory)/'status.json')
            cfg = OffloadingConfig((OffloadingGroupConfig(32,('layer',),0),), PAGE, False,
                  extra, 'low-available', OffloadingModelConfig('1017','nvfp4_ds_mla',524288),
                  OffloadingCacheConfig(32,8), OffloadingParallelConfig(0,8,8,1,1,1,0,1,None,False),
                  kv_cache_layout='BLHNC')
            spec = OffloadingSpecFactory.create_spec(cfg)
            manager = spec.get_manager()
            self.addCleanup(manager.shutdown)
            self.assertEqual(spec.num_chunks, 0)
            ctx = ReqContext('new')
            manager.on_new_request(ctx)
            key = make_offload_key(b'miss',0)
            self.assertIs(manager.lookup(key,ctx), LookupResult.MISS)
            self.assertIsNone(manager.prepare_store([key],ctx))
            self.assertIn('DISABLED_FOR_RESERVE',(Path(directory)/'status.json').read_text())
            self.assertFalse(list(Path(directory).glob('*.mmap')))

    def test_private_staging_namespace(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {'DEEPINFER_KV_STAGING_DIR':directory}):
            region = SharedOffloadRegion('r10-test-private', 3, 0, PAGE, PAGE)
            path = Path(region.mmap_path)
            try:
                self.assertEqual(path.parent, Path(directory))
                self.assertTrue(path.exists())
            finally:
                region.cleanup()
            self.assertFalse(path.exists())

    def test_cuda_registration_boundaries_and_rollback(self):
        from vllm.v1.kv_offload.cpu import gpu_worker
        stride = 3 * (1 << 20)
        region = Mock(rank=0, total_size_bytes=220 * stride, cpu_page_size=stride,
                      page_size=PAGE, pinned_addresses=[], is_pinned=False)
        region._row_stride = stride
        region._base.data_ptr.return_value = 1 << 30
        base = region._base.data_ptr()
        with patch.dict(os.environ, {'DEEPINFER_KV_STAGING_DIR':'/private-staging'}), \
             patch.object(gpu_worker,'host_register',side_effect=[True,True,False]) as register, \
             patch.object(gpu_worker,'host_unregister') as unregister:
            gpu_worker.pin_mmap_region(region, worker_slot_only=True)
        self.assertEqual(len(register.call_args_list),3)
        for call in register.call_args_list:
            address, size = call.args
            self.assertEqual((address-base) % stride, 0)
            self.assertEqual(size % stride, 0)
            self.assertLessEqual(size, 256 << 20)
        self.assertEqual([c.args[0] for c in unregister.call_args_list],
                         [c.args[0] for c in reversed(register.call_args_list[:2])])
        self.assertFalse(region.is_pinned)

    def test_native_1017_mixed_blocks_and_scratch(self):
        cfg = Mock()
        command = {}
        configure_host_kv(command, 768, headroom=1000*GIB)
        cfg.kv_transfer_config = KVTransferConfig(**command['kv_transfer_config'])
        par = cfg.parallel_config
        par.decode_context_parallel_size = par.prefill_context_parallel_size = par.pipeline_parallel_size = 1
        par.rank = par.data_parallel_index = 0
        par.data_parallel_size = 1
        par.tensor_parallel_size = par.world_size = 8
        par.distributed_executor_backend = 'mp'
        par.nnodes_within_dp = 1
        cfg.model_config.use_mla = True
        cfg.model_config.model = 'DeepSeek-V4.1-Flash-1017'
        cfg.model_config.max_model_len = 524288
        cfg.cache_config.enable_prefix_caching = True
        cfg.cache_config.prefix_match_unit = None
        cfg.cache_config.cache_dtype = 'nvfp4_ds_mla'
        cfg.cache_config.kv_cache_layout = 'BLHNC'
        cfg.kv_events_config = None
        sizes = [32]*8 + [128, 8]
        groups = []
        for i, size in enumerate(sizes):
            cls = CircularBufferSpec if i == 9 else FullAttentionSpec if i == 8 else SlidingWindowSpec
            opts = {'sliding_window': 128} if cls is SlidingWindowSpec else {}
            groups.append(KVCacheGroupSpec([f'layer{i}'], cls(block_size=size,
                          num_kv_heads=1, head_size=64, dtype=torch.uint8, **opts)))
        num_blocks = 64
        kv = KVCacheConfig(num_blocks, [KVCacheTensor(size=num_blocks * 4096,
                           layers=['layer0'], layer_stride=4096, block_stride=4096)], groups)
        offload = build_offloading_config(cfg, kv)
        self.assertEqual([g.tokens_per_block for g in offload.groups], sizes[:9])
        self.assertEqual(offload.cache.tokens_per_hash, 32)
        self.assertEqual(offload.cache.blocks_per_chunk, 8)
        self.assertTrue(all(g.tokens_per_block % offload.cache.tokens_per_hash == 0 for g in offload.groups))

    def test_native_stage_to_ram_eviction_and_tp8_restore(self):
        # Drive the real TieringOffloadingSpec, manager, TP row views and secondary
        # factory. Eight host views stand in for ranks; CUDA DMA is not executed.
        ranks = 8
        row_bytes = ranks * PAGE
        policy = {}
        configure_host_kv(policy, 768, headroom=1000*GIB)
        opts = policy['kv_transfer_config']['kv_connector_extra_config'].copy()
        opts['cpu_bytes_to_use'] = 2 * row_bytes
        opts['blocks_per_chunk'] = 1
        opts['secondary_tiers'] = [dict(opts['secondary_tiers'][0], capacity_bytes=6*row_bytes,
                                        reserve_bytes=0, margin_bytes=0, status_path=None)]
        identity = 'r10-test-' + uuid.uuid4().hex
        config = OffloadingConfig((OffloadingGroupConfig(32, ('layer',), 0),), PAGE, False,
                                  opts, identity, OffloadingModelConfig('1017', 'nvfp4_ds_mla', 524288),
                                  OffloadingCacheConfig(32,1), OffloadingParallelConfig(
                                  0,8,8,1,1,1,0,1,None,False), kv_cache_layout='BLHNC')
        spec = OffloadingSpecFactory.create_spec(config)
        manager = spec.get_manager()
        self.addCleanup(manager.shutdown)
        regions, views = [], []
        def close_views():
            views.clear()
            for region in regions:
                region.cleanup()
        self.addCleanup(close_views)
        for rank in range(ranks):
            region = SharedOffloadRegion(identity, 2, rank, row_bytes, PAGE)
            regions.append(region)
            views.append(region.create_next_worker_view(PAGE).numpy().view('uint8'))
        ctx = ReqContext('r10-roundtrip')
        manager.on_new_request(ctx)
        secondary = manager.secondary_tiers[0]
        step = ScheduleEndContext([], [])
        keys = [make_offload_key(hashlib.sha256(str(i).encode()).digest(), 0) for i in range(4)]
        for index, key in enumerate(keys):
            result = manager.prepare_store([key], ctx)
            slot = int(result.store_spec.chunk_ids[0])
            for rank in range(ranks):
                views[rank][slot].fill(index * 10 + rank)
            manager.complete_store([key], ctx)
            wait_for(lambda: (manager.on_schedule_end(step), secondary.store.contains(key)
                              and not secondary.has_pending_work())[1])
        self.assertIs(manager.primary_tier.lookup(keys[0], ctx), LookupResult.MISS)
        self.assertIs(manager.lookup(keys[0], ctx), LookupResult.HIT_PENDING)
        wait_for(lambda: (manager.on_schedule_end(step),
                          manager.lookup(keys[0],ctx) is LookupResult.HIT)[1])
        load = manager.prepare_load([keys[0]], ctx)
        for rank in range(ranks):
            self.assertTrue((views[rank][int(load.chunk_ids[0])] == rank).all())
        manager.complete_load([keys[0]], ctx)
        self.assertGreater(secondary.store.stats()['restored_rows'], 0)
        manager.on_request_finished(ctx)
        manager.reset_cache()
        self.assertFalse(secondary.store.contains(keys[0]))
        manager.on_reset_flushed()
