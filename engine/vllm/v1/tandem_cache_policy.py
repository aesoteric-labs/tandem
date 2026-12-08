"""Tandem's private serving policy, disabled unless explicitly configured."""
import os

PREFIX_CACHE_TTL_SECONDS = int(os.getenv("TANDEM_PREFIX_CACHE_TTL_SECONDS", "0"))
if PREFIX_CACHE_TTL_SECONDS < 0:
    raise ValueError("TANDEM_PREFIX_CACHE_TTL_SECONDS must be nonnegative")
