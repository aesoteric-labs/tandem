"""Coalesce query rows with the same K tile in the Ampere FP8 indexer."""
import torch
import triton
import triton.language as tl
from vllm.v1.attention.ops.sm86_prefill import _e4m3fn_to_half

@triton.jit
def batched_scores(Q, K, S, W, KS, KE, OUT, M, N,
                   SQ0: tl.constexpr, SQ1: tl.constexpr, SK: tl.constexpr,
                   SW: tl.constexpr, SS: tl.constexpr,
                   SSTART: tl.constexpr, SEND: tl.constexpr,
                   R: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                   TILE: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    start = tl.program_id(1) * TILE
    cols = start + tl.arange(0, TILE)
    first = tl.load(KS + rows * SSTART, rows < M, other=N)
    end = tl.load(KE + rows * SEND, rows < M, other=0)
    if (start < tl.max(end, 0)) & (start + TILE > tl.min(first, 0)):
        query_heads = tl.arange(0, R * H)
        query_rows = tl.program_id(0) * R + query_heads // H
        dim = tl.arange(0, D)
        query = tl.load(Q + query_rows[:, None] * SQ0
                        + (query_heads[:, None] % H) * SQ1 + dim[None, :],
                        query_rows[:, None] < M, other=0)
        keys = tl.load(K + cols[:, None] * SK + dim[None, :], cols[:, None] < N, other=0)
        dots = tl.dot(_e4m3fn_to_half(query), tl.trans(_e4m3fn_to_half(keys)))
        scales = tl.load(S + cols * SS, cols < N, other=0.0)
        weights = tl.load(W + query_rows * SW + query_heads % H, query_rows < M, other=0.0)
        dots = tl.maximum(dots * scales[None, :], 0.0) * weights[:, None]
        scores = tl.sum(tl.reshape(dots, (R, H, TILE)), 1)
        scores = tl.where((cols[None, :] >= first[:, None]) &
                          (cols[None, :] < end[:, None]), scores, -float("inf"))
    else:
        scores = tl.full((R, TILE), -float("inf"), tl.float32)
    tl.store(OUT + rows[:, None] * N + cols[None, :], scores,
             (rows[:, None] < M) & (cols[None, :] < N))

def select_tile_rows(rows: int, cols: int) -> int:
    """Adaptive query-row tile size: 4 rows (8 warps, 0 register spills on
    SM86) halves K-tile loads on large prefills; keep 2 rows (4 warps) on
    smaller shapes to preserve SM occupancy."""
    return 4 if (rows >= 256 and cols >= 8192) else 2


def launch(q, k, scale, weights, starts, ends, tile_rows=None):
    rows, cols = q.shape[0], k.shape[0]
    if tile_rows is None:
        tile_rows = select_tile_rows(rows, cols)
    out = torch.empty((rows, cols), dtype=torch.float32, device=q.device)
    batched_scores[(triton.cdiv(rows, tile_rows), triton.cdiv(cols, 64))](
        q.view(torch.uint8), k.view(torch.uint8), scale, weights, starts, ends, out,
        rows, cols, q.stride(0), q.stride(1), k.stride(0), weights.stride(0),
        scale.stride(0), starts.stride(0), ends.stride(0), tile_rows, 32, 128, 64,
        num_warps=4 if tile_rows < 4 else 8,
    )
    return out
