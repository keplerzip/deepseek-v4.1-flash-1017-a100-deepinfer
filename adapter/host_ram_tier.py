"""vLLM secondary tier for the R10 engine's private anonymous host RAM."""
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from vllm.v1.kv_offload.base import Locality, LookupResult, Medium, RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

from adapter.host_kv_budget import memory_headroom
from adapter.host_ram_store import HostRamStore

log = logging.getLogger(__name__)


@dataclass
class CopyJob:
    promotion: bool
    count: int
    completed: list = field(default_factory=list)


class HostRamTier(SecondaryTierManager):
    medium = Medium.CPU

    def __init__(self, offloading_spec, primary_kv_view, tier_type, capacity_bytes,
                 reserve_bytes, margin_bytes, status_path=None, backpressure_detector=None):
        super().__init__(offloading_spec, primary_kv_view, tier_type, backpressure_detector)
        self.locality = Locality.LOCAL
        self._flat = primary_kv_view.cast('B')
        # Native staging may remain partly pageable after a CUDA registration
        # fallback. Reserve its unwritten pages before growing the bulk pool.
        staging_path = Path(offloading_spec._scheduler_mmap.mmap_path)
        def growth_room():
            headroom = memory_headroom(reserve_bytes, margin_bytes)
            try:
                charged = staging_path.stat().st_blocks * 512
            except FileNotFoundError:
                charged = 0
            return headroom - max(0, self._flat.nbytes - charged)

        self.store = HostRamStore(capacity_bytes, self.block_size_bytes, growth_room)
        self._pool = DualQueueThreadPool(2, 2, thread_name_prefix='host_kv')
        self._jobs = {}
        self._status_path = Path(status_path) if status_path else None
        self._reserve_bytes = reserve_bytes
        self._stop = threading.Event()
        self._monitor = threading.Thread(target=self._monitor_memory, name='host_kv_budget',
                                         daemon=True)
        self._monitor.start()
        log.info("R10 host KV ready: staging %.2f GiB, lazy host RAM %.2f GiB, "
                 "host reserve %.0f GiB (whole TP8 engine)",
                 self._flat.nbytes / 2**30, capacity_bytes / 2**30, reserve_bytes / 2**30)

    def _monitor_memory(self):
        next_report = 0.0
        next_warning = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                self.store.reclaim()
                if self._status_path and now >= next_report:
                    report = dict(status='ACTIVE', updated_epoch=time.time(),
                                  staging_bytes=self._flat.nbytes, reserve_bytes=self._reserve_bytes,
                                  **self.store.stats())
                    tmp = self._status_path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(report, indent=2) + '\n')
                    tmp.replace(self._status_path)
                    next_report = now + 5
            except OSError as exc:
                if now >= next_warning:
                    log.warning("Host KV accounting/reclaim: %s", exc)
                    next_warning = now + 60
            self._stop.wait(0.5)

    def lookup(self, key, req_context):
        return LookupResult.HIT if self.store.contains(key) else LookupResult.MISS

    def on_new_request(self, req_context):
        return RequestOffloadingContext()

    def _submit(self, metadata, promotion):
        keys = tuple(metadata.keys)
        chunk_ids = tuple(int(cid) for cid in metadata.chunk_ids)
        job = CopyJob(promotion, len(keys))
        self._jobs[metadata.job_id] = job

        def copy_rows():
            for key, chunk_id in zip(keys, chunk_ids, strict=True):
                start = chunk_id * self.block_size_bytes
                end = start + self.block_size_bytes
                if start < 0 or end > self._flat.nbytes:
                    raise ValueError('Staging row outside primary KV region')
                row = self._flat[start:end]
                copied = self.store.load(key, row) if promotion else self.store.store(key, row)
                if copied:
                    job.completed.append(key)

        enqueue = self._pool.enqueue_load if promotion else self._pool.enqueue_store
        enqueue(metadata.job_id, 1, [copy_rows])

    def submit_store(self, job_metadata):
        self._submit(job_metadata, False)

    def submit_load(self, job_metadata):
        self._submit(job_metadata, True)

    def get_finished_jobs(self):
        for job_id, ran, elapsed in self._pool.get_finished():
            job = self._jobs.pop(job_id)
            success = ran and len(job.completed) == job.count
            yield JobResult(job_id, success,
                            successful_keys=tuple(job.completed) if job.promotion and not success else None,
                            transfer_time=elapsed, transfer_bytes=len(job.completed) * self.block_size_bytes)

    def has_pending_work(self):
        return bool(self._jobs)

    def drain_jobs(self):
        # On the pinned engine this hook is used on cache reset. Do not serve
        # old model bytes after an explicit reset, weight reload or sleep.
        self._pool.wait_idle()
        self.store.clear()

    def shutdown(self):
        self._stop.set()
        self._monitor.join()
        self._pool.wait_idle()
        self._pool.shutdown()
        self._flat.release()
        self.store.close()
