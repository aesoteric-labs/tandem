"""Exercise the opaque cache-removal reasons and load the patched logger."""
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.stats import SchedulerStats

key = make_block_hash_with_group_id(BlockHash(b"a" * 32), 0)
pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=128)
block, = pool.get_new_blocks(1)
pool._insert_block_hash(key, block, 128)
pool.free_blocks([block])
assert pool.get_new_blocks(1) == [block]
assert pool.prefix_removals == {"capacity": 1, "expired": 0, "invalidated": 0}
pool._insert_block_hash(key, block, 128)
pool.expire_prefix_blocks(pool.prefix_deadlines[block.block_id] + 1)
assert pool.prefix_removals == {"capacity": 1, "expired": 1, "invalidated": 0}
assert block.ref_cnt == 1
pool._insert_block_hash(key, block, 128)
pool.evict_blocks({block.block_id})
assert pool.prefix_removals == {"capacity": 1, "expired": 1, "invalidated": 1}
assert SchedulerStats(prefix_cache_block_removals=pool.prefix_removals).prefix_cache_block_removals["capacity"] == 1
assert Scheduler.make_stats is not None and PrometheusStatLogger.record is not None
print("PASS: capacity reuse, TTL, invalidation, active block ownership and stats imports")
