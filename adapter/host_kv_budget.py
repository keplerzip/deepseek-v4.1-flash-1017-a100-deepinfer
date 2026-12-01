"""R10 host KV budgeting. Capacities apply to one TP8 engine."""
from pathlib import Path

GIB = 1 << 30
DEFAULT_GIB = 768
RESERVE_GIB = 500
MARGIN_GIB = 8
MAX_STAGING_GIB = 32


def memory_headroom(reserve_bytes=RESERVE_GIB * GIB, margin_bytes=MARGIN_GIB * GIB):
    """Bytes the cache may grow; negative values request reclamation.

    Linux MemAvailable already accounts for reclaimable file cache. Respect a
    smaller container limit independently of the operator's host-wide reserve.
    """
    with open('/proc/meminfo') as stream:
        for line in stream:
            if line.startswith('MemAvailable:'):
                host_bytes = int(line.split()[1]) * 1024
                break
        else:
            raise OSError('MemAvailable unavailable')
    headroom = host_bytes - reserve_bytes
    for limit_path, used_path in (
        ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
        ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
         '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
    ):
        try:
            limit = Path(limit_path).read_text().strip()
        except FileNotFoundError:
            continue
        if limit != 'max':
            headroom = min(headroom, int(limit) - int(Path(used_path).read_text()))
        break
    return headroom - margin_bytes


def configure_host_kv(config, requested_gib, headroom=None):
    if not 0 <= requested_gib <= 768:
        raise ValueError('CPU KV capacity must be in the range 0..768 GiB across TP8')
    total = requested_gib * GIB
    if total:
        free = memory_headroom() if headroom is None else headroom
        total = min(total, max(0, free) // GIB * GIB)
    staging = min(MAX_STAGING_GIB * GIB, total // 8)
    bulk = total - staging
    if total:
        config['prefix_cache_retention_interval'] = 1024
        config['kv_transfer_config'] = {
            'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
            'kv_load_failure_policy': 'recompute',
            'kv_connector_extra_config': {
                'spec_name': 'HostOffloadingSpec',
                'spec_module_path': 'adapter.host_offloading_spec',
                'cpu_bytes_to_use': staging,
                'blocks_per_chunk': 8,
                'eviction_policy': 'lru',
                'offload_prompt_only': False,
                'secondary_tiers': [{
                    'type': 'HostRamTier',
                    'module_path': 'adapter.host_ram_tier',
                    'capacity_bytes': bulk,
                    'reserve_bytes': RESERVE_GIB * GIB,
                    'margin_bytes': MARGIN_GIB * GIB,
                    'status_path': '/state/host-kv-status.json',
                }],
            },
        }
    return {
        'requested_gib': requested_gib, 'capacity_gib': total / GIB,
        'staging_gib': staging / GIB, 'bulk_limit_gib': bulk / GIB,
        'reserve_gib': RESERVE_GIB, 'safety_margin_gib': MARGIN_GIB,
        'enabled': bool(total), 'scope': 'whole TP8 engine',
        'backing': 'private anonymous Linux shmem', 'survives_restart': False,
    }
