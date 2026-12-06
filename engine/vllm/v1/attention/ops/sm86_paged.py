# SPDX-License-Identifier: Apache-2.0
"""Opt-in A6000 paged DeepSeek V4.1 indexer. Keep all length checks on device."""

import torch
import triton
import triton.language as tl


@triton.jit
def _half_from_e4m3fn(raw):
    bits = raw.to(tl.uint16)
    exponent_mantissa = ((bits & 127) << 7).to(tl.uint16)
    sign = ((bits & 128) << 8).to(tl.uint16)
    half_value = (sign | exponent_mantissa).to(tl.float16, bitcast=True) * 256.0
    return tl.where((bits & 127) == 127, float("nan"), half_value).to(tl.float16)


@triton.jit
def _sm86_paged_logits(
    Q,
    K,
    W,
    L,
    T,
    OUT,
    WIDTH,
    PAGES,
    TABLE_WIDTH,
    DRAFT: tl.constexpr,
    PAGE: tl.constexpr,
    PER_ROW: tl.constexpr,
    SQB: tl.constexpr,
    SQJ: tl.constexpr,
    SQH: tl.constexpr,
    SKB: tl.constexpr,
    SWR: tl.constexpr,
    SLB: tl.constexpr,
    SLJ: tl.constexpr,
    STB: tl.constexpr,
    STC: tl.constexpr,
):
    row = tl.program_id(0)
    logical_page = tl.program_id(1)
    batch, draft_pos = row // DRAFT, row % DRAFT
    if PER_ROW:
        length = tl.load(L + batch * SLB + draft_pos * SLJ)
    else:
        length = tl.load(L + batch * SLB) - (DRAFT - 1 - draft_pos)
    start = logical_page * PAGE
    cols = start + tl.arange(0, PAGE)
    if (start < length) & (logical_page < TABLE_WIDTH):
        page = tl.load(T + batch * STB + logical_page * STC)
        base = K + tl.minimum(tl.maximum(page, 0), PAGES - 1).to(tl.int64) * SKB
        lane = tl.arange(0, PAGE)
        dim = tl.arange(0, 128)
        heads = tl.arange(0, 32)
        k = tl.load(base + lane[:, None] * 128 + dim[None, :])
        q = tl.load(
            Q + batch * SQB + draft_pos * SQJ + heads[:, None] * SQH + dim[None, :]
        )
        # The writer places all 128-byte keys first, then an aligned array of FP32 scales.
        scales = tl.load((base + PAGE * 128).to(tl.pointer_type(tl.float32)) + lane)
        dots = tl.dot(
            _half_from_e4m3fn(q), tl.trans(_half_from_e4m3fn(k)), out_dtype=tl.float32
        )
        dots *= scales[None, :]
        weight = tl.load(W + row * SWR + heads)
        logits = tl.sum(tl.maximum(dots, 0.0) * weight[:, None], axis=0)
        tl.store(
            OUT + row * WIDTH + cols,
            tl.where(cols < length, logits, -float("inf")),
            mask=cols < WIDTH,
        )
    else:
        tl.store(OUT + row * WIDTH + cols, -float("inf"), mask=cols < WIDTH)


def try_paged_logits(q, cache, weights, lens, tables, max_model_len):
    """Return FP32 logits or None so the caller can use its existing path.

    Physical pages in Tandem's BLHNC allocation can contain many layers. The
    input views supply the byte stride between physical pages and the storage
    offset of this layer's index keys. The common V4.1 indexer has 32 query
    heads of width 128, irrespective of how attention heads split over TP.
    """
    if (
        q.dtype != torch.float8_e4m3fn
        or q.ndim != 4
        or q.shape[2:] != (32, 128)
        or q.stride(-1) != 1
        or cache.ndim != 4
        or cache.shape[1] not in (64, 128)
        or cache.shape[2:] != (1, 132)
        or cache.dtype != torch.uint8
        or cache.stride(-1) != 1
        or cache.stride(1) != 132
        or cache.stride(0) % 4
        or cache.storage_offset() % 4
        or weights.ndim != 2
        or weights.dtype != torch.float32
        or weights.stride(-1) != 1
        or tables.ndim != 2
        or lens.ndim not in (1, 2)
        or lens.dtype not in (torch.int32, torch.int64)
        or tables.dtype not in (torch.int32, torch.int64)
    ):
        return None
    batch, draft, _, _ = q.shape
    if (
        tuple(weights.shape) != (batch * draft, 32)
        or tables.shape[0] != batch
        or lens.shape[0] != batch
        or (lens.ndim == 2 and lens.shape[1] != draft)
        or not cache.shape[0]
    ):
        return None
    result = torch.empty(
        (batch * draft, max_model_len), dtype=torch.float32, device=q.device
    )
    if result.numel():
        page = cache.shape[1]
        _sm86_paged_logits[(batch * draft, triton.cdiv(max_model_len, page))](
            q.view(torch.uint8),
            cache,
            weights,
            lens,
            tables,
            result,
            max_model_len,
            cache.shape[0],
            tables.shape[1],
            draft,
            page,
            lens.ndim == 2,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            cache.stride(0),
            weights.stride(0),
            lens.stride(0),
            lens.stride(1) if lens.ndim == 2 else 0,
            tables.stride(0),
            tables.stride(1),
            num_warps=4,
            num_stages=1,
        )
    return result
