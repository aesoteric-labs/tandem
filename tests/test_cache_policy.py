"""Check the policy in the installed engine without reserving any GPUs."""

from vllm.entrypoints.openai.chat_completion.api_router import router
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.exceptions import VLLMValidationError
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.request import Request

routes = {item.path for item in router.routes}
assert "/tandem/private/v1/chat/completions/input_tokens" in routes
assert get_max_tokens(100, 8, 92, {}) == 8
try:
    get_max_tokens(100, 9, 92, {})
except VLLMValidationError as exc:
    assert exc.parameter == "max_tokens"
else:
    raise AssertionError("excess output accepted")

protocol = ChatCompletionRequest(
    model="deepkek", messages=[{"role": "user", "content": "hello"}],
    cache_salt="qualification", prompt_cache_retention="none",
)
params = protocol.to_sampling_params(16, {})
assert params.extra_args.get("tandem_no_store") is True
request = Request(request_id="no-store", prompt_token_ids=[11]*128,
                  sampling_params=params, pooling_params=None)
assert request.skip_reading_prefix_cache and request.skip_writing_prefix_cache

pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=128)
private, cached = pool.get_new_blocks(2)
key = BlockHash(b"a" * 32)
request.block_hashes.append(key)
pool.cache_full_blocks(request, [private], 0, 1, 128, 0)
assert private.block_hash is None and not pool.prefix_deadlines
pool._insert_block_hash(make_block_hash_with_group_id(key, 0), cached, 128)
assert pool.get_cached_block(key, [0]) == [cached]
deadline = pool.prefix_deadlines[cached.block_id]
pool.touch([cached])
assert pool.prefix_deadlines[cached.block_id] >= deadline
pool.expire_prefix_blocks(pool.prefix_deadlines[cached.block_id] + 1)
assert pool.get_cached_block(key, [0]) is None and cached.ref_cnt == 2
assert not pool.prefix_deadlines
pool.free_blocks([cached, cached, private])
print("PASS: native input counting route, context overflow, no-store, expiry and live ownership")
