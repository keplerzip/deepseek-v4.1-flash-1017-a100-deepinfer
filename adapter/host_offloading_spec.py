"""Choose one common post-model KV budget before allocating TP worker buffers."""
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from adapter.host_kv_budget import memory_headroom


def stage_budget(directory, engine_id, staging, bulk, headroom):
    """Every TP rank and the scheduler must derive exactly the same row count."""
    stem = hashlib.sha256(engine_id.encode()).hexdigest()
    path = Path(directory) / (stem + '.json')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            result = json.loads(path.read_text())
            return result['staging'], result['bulk']
        # Native connector construction happens during KV cache initialization,
        # after weights are loaded. Account for Engram and other host consumers.
        try:
            free = max(0, headroom())
        except (ValueError, OSError):
            free = 0
        total = min(staging + bulk, free)
        if total < staging + bulk:
            staging = min(staging, total // 8)
            bulk = total - staging
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(staging=staging, bulk=bulk)))
        tmp.replace(path)
        return staging, bulk


class HostOffloadingSpec(TieringOffloadingSpec):
    def __init__(self, config):
        extra = dict(config.extra_config)
        bulk = dict(extra['secondary_tiers'][0])
        staging = extra['cpu_bytes_to_use']
        directory = os.environ.get('DEEPINFER_KV_STAGING_DIR')
        if directory and config.worker_kv_bytes_per_block:
            staging, bulk['capacity_bytes'] = stage_budget(
                directory, config.engine_id, staging, bulk['capacity_bytes'],
                lambda: memory_headroom(bulk['reserve_bytes'], bulk['margin_bytes']))
        # The native spec accepts positive byte budgets and rounds down to
        # complete aligned rows. A one-byte limit gives zero slots on Linux.
        extra['cpu_bytes_to_use'] = max(1, staging)
        extra['secondary_tiers'] = [bulk]
        super().__init__(replace(config, extra_config=extra))
        self._status_path = bulk['status_path']
        self._bypass = self.num_chunks == 0

    def get_manager(self):
        if self._bypass:
            if self._status_path:
                Path(self._status_path).write_text(json.dumps({
                    'status': 'DISABLED_FOR_RESERVE',
                    'staging_bytes': 0, 'bulk_limit_bytes': 0,
                    'reason': 'post-model headroom cannot fit one complete staging row',
                }, indent=2) + '\n')
            return CPUOffloadingSpec.get_manager(self)
        return super().get_manager()

    def create_worker(self, kv_caches):
        if self._bypass:
            # The native single-tier worker has a tested zero-slot path.
            return CPUOffloadingSpec.create_worker(self, kv_caches)
        return super().create_worker(kv_caches)
