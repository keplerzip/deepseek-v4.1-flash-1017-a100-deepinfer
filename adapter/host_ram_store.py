"""Process-private, byte-exact host KV rows on a sparse Linux memfd."""
from collections import OrderedDict
import ctypes
from itertools import islice
import mmap
import os
import threading
import time


class HostRamStore:
    def __init__(self, capacity_bytes, row_bytes, headroom):
        if row_bytes <= 0 or row_bytes % mmap.PAGESIZE:
            raise ValueError('KV rows must occupy whole host pages')
        self.row_bytes = row_bytes
        self.limit = capacity_bytes // row_bytes
        if not self.limit:
            raise ValueError('Host KV tier cannot fit one transfer row')
        self._headroom = headroom
        self._lock = threading.Lock()
        self._fd = os.memfd_create('deepinfer-r10-host-kv', os.MFD_CLOEXEC)
        try:
            os.ftruncate(self._fd, self.limit * row_bytes)
        except BaseException:
            os.close(self._fd)
            raise
        self._fallocate = ctypes.CDLL(None, use_errno=True).fallocate
        self._fallocate.argtypes = [ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int64, ctypes.c_int64]
        self._fallocate.restype = ctypes.c_int
        self._rows = {}                 # ready key -> slot
        self._evictable = OrderedDict() # ready keys with no active readers
        self._readers = {}
        self._invalid = set()
        self._writing = set()
        self._active_writes = 0
        self._free = []                 # released sparse slots
        self._next_slot = 0
        self._sample_time = float('-inf')
        self._growth = 0
        self._physical_headroom = 0
        self._counters = dict(written_rows=0, restored_rows=0, evicted_rows=0,
                              pressure_evicted_rows=0, skipped_rows=0, io_errors=0)

    def _refresh_locked(self):
        now = time.monotonic()
        if now - self._sample_time >= 0.25:
            try:
                available = self._headroom()
            except (OSError, ValueError):
                available = 0  # pause growth until memory accounting recovers
            self._physical_headroom = available
            # Count incomplete writes conservatively even if Linux has already
            # charged a few pages from them to MemAvailable.
            self._growth = available - self._active_writes * self.row_bytes
            self._sample_time = now

    def _drop_pages(self, slot):
        # FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE on our private tmpfs fd.
        if self._fallocate(self._fd, 3, slot * self.row_bytes, self.row_bytes):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    def _touch_locked(self, key):
        if key in self._evictable:
            self._evictable.move_to_end(key)

    def contains(self, key):
        with self._lock:
            if key not in self._rows or key in self._invalid:
                return False
            self._touch_locked(key)
            return True

    def _claim_locked(self):
        self._refresh_locked()
        if self._physical_headroom < 0:
            return None
        if self._growth >= self.row_bytes:
            if self._free:
                slot = self._free.pop()
            elif self._next_slot < self.limit:
                slot = self._next_slot
                self._next_slot += 1
            else:
                slot = None
            if slot is not None:
                self._growth -= self.row_bytes
                return slot
        if self._evictable:
            key, _ = self._evictable.popitem(last=False)
            self._counters['evicted_rows'] += 1
            return self._rows.pop(key)   # reuse already charged, whole pages
        return None

    def store(self, key, source):
        if source.nbytes != self.row_bytes:
            raise ValueError('Unexpected KV row size')
        with self._lock:
            if key in self._invalid:
                return False
            if key in self._rows:
                self._touch_locked(key)
                return True
            if key in self._writing:
                return False
            slot = self._claim_locked()
            if slot is None:
                self._counters['skipped_rows'] += 1
                return False
            self._writing.add(key)
            self._active_writes += 1
        success = False
        try:
            # pwrite reports ENOSPC/short writes. No partially written row
            # is visible to a lookup or eligible to be promoted.
            written = os.pwrite(self._fd, source, slot * self.row_bytes)
            success = written == self.row_bytes
            return success
        finally:
            with self._lock:
                self._writing.remove(key)
                self._active_writes -= 1
                if success:
                    self._rows[key] = slot
                    self._evictable[key] = None
                    self._counters['written_rows'] += 1
                else:
                    self._counters['io_errors'] += 1
                    self._drop_pages(slot)
                    self._free.append(slot)

    def load(self, key, destination):
        if destination.nbytes != self.row_bytes:
            raise ValueError('Unexpected KV row size')
        with self._lock:
            slot = self._rows.get(key)
            if slot is None or key in self._invalid:
                return False
            self._evictable.pop(key, None)
            self._readers[key] = self._readers.get(key, 0) + 1
        success = False
        try:
            success = os.preadv(self._fd, [destination], slot * self.row_bytes) == self.row_bytes
            return success
        finally:
            with self._lock:
                if not success:
                    self._invalid.add(key)
                readers = self._readers[key] - 1
                if readers:
                    self._readers[key] = readers
                else:
                    del self._readers[key]
                    if key in self._invalid:
                        del self._rows[key]
                        self._invalid.remove(key)
                        self._drop_pages(slot)
                        self._free.append(slot)
                    else:
                        self._evictable[key] = None
                self._counters['restored_rows' if success else 'io_errors'] += 1

    def reclaim(self):
        with self._lock:
            self._refresh_locked()
            deficit = max(0, -self._physical_headroom)
            # Bound a single lock hold; each subsequent pass samples again.
            count = min((deficit + self.row_bytes - 1) // self.row_bytes,
                        max(1, (256 << 20) // self.row_bytes), 512)
            for key in list(islice(self._evictable, count)):
                slot = self._rows[key]
                self._drop_pages(slot)
                del self._evictable[key], self._rows[key]
                self._free.append(slot)
                self._counters['pressure_evicted_rows'] += 1

    def stats(self):
        with self._lock:
            return dict(self._counters, row_bytes=self.row_bytes, ready_rows=len(self._rows),
                        bulk_limit_bytes=self.limit * self.row_bytes,
                        bulk_allocated_bytes=os.fstat(self._fd).st_blocks * 512,
                        in_flight_writes=self._active_writes,
                        active_readers=sum(self._readers.values()),
                        growth_budget_at_last_sample_bytes=self._growth)

    def clear(self):
        with self._lock:
            if self._active_writes or self._readers:
                raise RuntimeError('Host KV clear requires drained transfers')
            os.ftruncate(self._fd, 0)
            os.ftruncate(self._fd, self.limit * self.row_bytes)
            self._rows.clear()
            self._invalid.clear()
            self._evictable.clear()
            self._free.clear()
            self._next_slot = 0
            self._sample_time = float('-inf')

    def close(self):
        os.close(self._fd)
