"""Fused FP8 MQA indexer prefill for Tandem's SM86 V4.1 shape."""

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3fn_to_half(raw):
    # The significand and exponent fields map onto low half exponent bits.
    # Scaling by 2**(15-7) also decodes the subnormal inputs exactly.
    bits = raw.to(tl.uint16)
    magnitude = ((bits & 127) << 7).to(tl.uint16)
    sign = ((bits & 128) << 8).to(tl.uint16)
    value = (sign | magnitude).to(tl.float16, bitcast=True) * 256.0
    return tl.where((bits & 127) == 127, float("nan"), value).to(tl.float16)


@triton.jit
def _prefill_scores(
    Q,
    K,
    S,
    W,
    KS,
    KE,
    OUT,
    N,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SK: tl.constexpr,
    SW: tl.constexpr,
    SS: tl.constexpr,
    SSTART: tl.constexpr,
    SEND: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    cols = start + tl.arange(0, TILE)
    first = tl.load(KS + row * SSTART)
    end = tl.load(KE + row * SEND)
    if (start < end) & (start + TILE > first):
        h = tl.arange(0, H)
        d = tl.arange(0, D)
        q = tl.load(Q + row * SQ0 + h[:, None] * SQ1 + d[None, :])
        k = tl.load(
            K + cols[:, None] * SK + d[None, :], mask=cols[:, None] < N, other=0
        )
        scores = tl.dot(_e4m3fn_to_half(q), tl.trans(_e4m3fn_to_half(k)))
        scale = tl.load(S + cols * SS, mask=cols < N, other=0.0)
        scores *= scale[None, :]
        weight = tl.load(W + row * SW + h).to(tl.float32)
        logits = tl.sum(tl.maximum(scores, 0.0) * weight[:, None], axis=0)
        logits = tl.where((cols >= first) & (cols < end), logits, -float("inf"))
        tl.store(OUT + row * N + cols, logits, mask=cols < N)
    else:
        tl.store(OUT + row * N + cols, -float("inf"), mask=cols < N)


def prefill_scores(q, kv, weights, starts, ends):
    qv, qs = q
    k, scale = kv
    if (
        not qv.is_cuda
        or torch.cuda.get_device_capability(qv.device) != (8, 6)
        or qs is not None
        or qv.dtype != torch.float8_e4m3fn
        or k.dtype != qv.dtype
        or scale.dtype != torch.float32
        or qv.ndim != 3
        or qv.shape[1:] != (32, 128)
        or k.ndim != 2
        or k.shape[1] != 128
        or scale.numel() != k.shape[0]
        or weights.shape != qv.shape[:2]
        or starts.shape != qv.shape[:1]
        or ends.shape != starts.shape
        or qv.stride(-1) != 1
        or k.stride(-1) != 1
        or weights.stride(-1) != 1
    ):
        return None
    scale = scale.reshape(-1)
    rows, cols = qv.shape[0], k.shape[0]
    if rows >= 128 and cols >= 4096:
        from vllm.v1.attention.ops.sm86_batched_index import launch
        return launch(qv, k, scale, weights, starts, ends)
    out = torch.empty((rows, cols), dtype=torch.float32, device=qv.device)
    if rows and cols:
        tile = 64
        _prefill_scores[(rows, triton.cdiv(cols, tile))](
            qv.view(torch.uint8),
            k.view(torch.uint8),
            scale,
            weights,
            starts,
            ends,
            out,
            cols,
            qv.stride(0),
            qv.stride(1),
            k.stride(0),
            weights.stride(0),
            scale.stride(0),
            starts.stride(0),
            ends.stride(0),
            32,
            128,
            tile,
            num_warps=4,
        )
    return out
