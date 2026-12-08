"""Capability-gated aliases for the loopback Tandem adapter."""
from fastapi import HTTPException, Request

from vllm.v1.tandem_cache_policy import PREFIX_CACHE_TTL_SECONDS


def cache_capabilities(request: Request) -> dict:
    cfg = request.app.state.vllm_config
    mm = cfg.model_config.multimodal_config
    local = not (cfg.kv_transfer_config or cfg.ec_transfer_config or cfg.cache_config.kv_offloading_size)
    return {
        "cache_policy_version": 1,
        "cache_ttl_seconds": PREFIX_CACHE_TTL_SECONDS,
        "no_store": local,
        "prefix_cache_enabled": bool(cfg.cache_config.enable_prefix_caching),
        "multimodal_cache_disabled": bool(PREFIX_CACHE_TTL_SECONDS and (mm is None or mm.mm_processor_cache_gb == 0)),
        "max_num_seqs": cfg.scheduler_config.max_num_seqs,
    }


async def require_private_policy(request: Request) -> None:
    policy = cache_capabilities(request)
    if not (policy["no_store"] and policy["prefix_cache_enabled"] and policy["multimodal_cache_disabled"]
            and 0 < policy["cache_ttl_seconds"] <= 3600):
        raise HTTPException(503, "Native cache privacy controls are unavailable")
    if request.url.path.endswith(("/completions", "/chat/completions")):
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("cache_salt"), str) or not body["cache_salt"]:
            raise HTTPException(400, "A cache scope is required")
