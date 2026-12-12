# SPDX-License-Identifier: Apache-2.0
"""Score only published 8-token blocks on V4.1 FP8 candidate consumers.

Return the same dense FP32 logit layout as the existing fallback, preserving
its row-top-k indices and tie handling. The full-width fill and the downstream
top-k scan remain. The packed keys, FP8 scaling and head reduction match the
SM86 dense implementations. The producer must continue scoring all positions.
"""
import torch
import triton
import triton.language as tl

from vllm.v1.attention.ops.sm86_prefill import _e4m3fn_to_half


@triton.jit
def _candidate_scores(Q, K, S, W, KS, KE, C, TABLE, OUT, WIDTH, NPAGES,
                      DRAFT: tl.constexpr, PAGE: tl.constexpr,
                      SQB: tl.constexpr, SQJ: tl.constexpr, SQH: tl.constexpr,
                      SK: tl.constexpr, SS: tl.constexpr, SW: tl.constexpr,
                      SSTART: tl.constexpr, SENDB: tl.constexpr, SENDJ: tl.constexpr,
                      SCR: tl.constexpr, SCC: tl.constexpr, STB: tl.constexpr,
                      STC: tl.constexpr, TABLE_WIDTH: tl.constexpr,
                      NC: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    batch, draft = row // DRAFT, row % DRAFT
    if PAGE:
        start = 0
    else:
        start = tl.load(KS + row * SSTART).to(tl.int64)
    end = tl.load(KE + batch * SENDB + draft * SENDJ)
    lane = tl.arange(0, TILE)
    if tile == triton.cdiv(NC * 8, TILE):
        # Upstream apply_candidate_mask clamps over-width block IDs onto the
        # final packed column, including with row-relative prefill starts.
        ids = tl.arange(0, triton.next_power_of_2(NC))
        edge_block = tl.load(C + row * SCR + ids * SCC, ids < NC, other=-1).to(tl.int64)
        last = WIDTH - 1
        keep = (edge_block >= 0) & ((edge_block == (last - start) // 8) | (start + edge_block * 8 >= WIDTH))
        col = (last + lane).to(tl.int64)
        valid = (lane == 0) & (last >= start) & (last < end) & (tl.sum(keep.to(tl.int32), 0) > 0)
    else:
        ci = (tile * TILE + lane) // 8
        block = tl.load(C + row * SCR + ci * SCC, ci < NC, other=-1).to(tl.int64)
        col = start + block * 8 + lane % 8
        valid = (block >= 0) & (col < end) & (col < WIDTH - 1)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        h = tl.arange(0, 32)
        d = tl.arange(0, 128)
        if PAGE:
            logical = col // PAGE
            mapped = valid & (logical < TABLE_WIDTH)
            page = tl.load(TABLE + batch * STB + logical * STC, mapped, other=0)
            base = K + tl.minimum(tl.maximum(page, 0), NPAGES - 1).to(tl.int64) * SK
            off = col % PAGE
            kval = tl.load(base[:, None] + off[:, None] * 128 + d[None, :], mapped[:, None], other=0)
            scale = tl.load((base + PAGE * 128).to(tl.pointer_type(tl.float32)) + off, mapped, other=0)
            valid = mapped
        else:
            kval = tl.load(K + col[:, None] * SK + d[None, :], valid[:, None], other=0)
            scale = tl.load(S + col * SS, valid, other=0)
        query = tl.load(Q + batch * SQB + draft * SQJ + h[:, None] * SQH + d[None, :])
        dots = tl.dot(_e4m3fn_to_half(query), tl.trans(_e4m3fn_to_half(kval)), out_dtype=tl.float32)
        weight = tl.load(W + row * SW + h)
        logits = tl.sum(tl.maximum(dots * scale[None, :], 0.0) * weight[:, None], 0)
        # select_candidate_blocks produces unique nonnegative ids per row.
        # Atomic stores also make duplicate equivalent candidate IDs harmless.
        tl.atomic_xchg((OUT + row * WIDTH + col).to(tl.pointer_type(tl.int32)), logits.to(tl.int32, bitcast=True), mask=valid, sem="relaxed")


_COMPACT_IDX_BITS = tl.constexpr(24)
_COMPACT_IDX_MASK = tl.constexpr((1 << 24) - 1)
_COMPACT_VALID_BIT = tl.constexpr(1 << 56)
_COMPACT_IDX_MASK_PY = (1 << 24) - 1
_COMPACT_VALID_BIT_PY = 1 << 56


@triton.jit
def _pack_compact_key(score, local_col, valid):
    """Order-preserving non-negative int64 key:
        bit 56     : valid flag (1 for valid finite/NaN/+inf, 0 for invalid)
        bits 55..24: IEEE-754 order-preserving float32 bits (-0.0 -> +0.0)
        bits 23..0 : ~local_col (smaller local index wins ties, matching
                     torch.topk / top_k_per_row up to 16M context).
    """
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, tl.zeros_like(bits), bits)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000)
    ordered = tl.where(score != score, 0xFFFFFFFF, ordered)
    tie = (_COMPACT_IDX_MASK - local_col).to(tl.int64)
    key = (_COMPACT_VALID_BIT | (ordered.to(tl.int64) << _COMPACT_IDX_BITS) | tie)
    ok = valid & (score != -float("inf")) & (local_col >= 0) & (local_col <= _COMPACT_IDX_MASK)
    return tl.where(ok, key, 0)


@triton.jit
def _candidate_scores_compact(
    Q, K, S, W, KS, KE, C, TABLE, KEYS, WIDTH, NPAGES,
    DRAFT: tl.constexpr, PAGE: tl.constexpr,
    SQB: tl.constexpr, SQJ: tl.constexpr, SQH: tl.constexpr,
    SK: tl.constexpr, SS: tl.constexpr, SW: tl.constexpr,
    SSTART: tl.constexpr, SENDB: tl.constexpr, SENDJ: tl.constexpr,
    SCR: tl.constexpr, SCC: tl.constexpr, STB: tl.constexpr,
    STC: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    NC: tl.constexpr, TILE: tl.constexpr,
):
    """Score only published 8-token candidate blocks into a compact
    [M, NC * 8 + 1] int64 packed-key buffer instead of dense [M, WIDTH],
    eliminating multi-GiB logit allocations at 256K-1M context lengths."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    batch, draft = row // DRAFT, row % DRAFT
    compact_w: tl.constexpr = NC * 8 + 1
    if PAGE:
        start = tl.zeros((), dtype=tl.int64)
    else:
        start = tl.load(KS + row * SSTART).to(tl.int64)
    end = tl.load(KE + batch * SENDB + draft * SENDJ).to(tl.int64)
    lane = tl.arange(0, TILE)
    is_edge = tile == triton.cdiv(NC * 8, TILE)
    if is_edge:
        ids = tl.arange(0, triton.next_power_of_2(NC))
        edge_block = tl.load(C + row * SCR + ids * SCC, ids < NC, other=-1).to(tl.int64)
        last = WIDTH - 1
        keep = (edge_block >= 0) & (
            (edge_block == (last - start) // 8) | (start + edge_block * 8 >= WIDTH)
        )
        col = (last + lane).to(tl.int64)
        valid = (lane == 0) & (last >= start) & (last < end) & (tl.sum(keep.to(tl.int32), 0) > 0)
        slot = NC * 8 + lane
        slot_mask = lane == 0
    else:
        slot = tile * TILE + lane
        ci = slot // 8
        block = tl.load(C + row * SCR + ci * SCC, ci < NC, other=-1).to(tl.int64)
        col = start + block * 8 + (lane % 8)
        valid = (slot < NC * 8) & (block >= 0) & (col < end) & (col < WIDTH - 1)
        slot_mask = slot < NC * 8
    if tl.sum(valid.to(tl.int32), 0) > 0:
        h = tl.arange(0, 32)
        d = tl.arange(0, 128)
        if PAGE:
            logical = col // PAGE
            mapped = valid & (logical < TABLE_WIDTH)
            page = tl.load(TABLE + batch * STB + logical * STC, mapped, other=0)
            base = K + tl.minimum(tl.maximum(page, 0), NPAGES - 1).to(tl.int64) * SK
            off = col % PAGE
            kval = tl.load(base[:, None] + off[:, None] * 128 + d[None, :], mapped[:, None], other=0)
            scale = tl.load((base + PAGE * 128).to(tl.pointer_type(tl.float32)) + off, mapped, other=0)
            valid = mapped
        else:
            kval = tl.load(K + col[:, None] * SK + d[None, :], valid[:, None], other=0)
            scale = tl.load(S + col * SS, valid, other=0)
        query = tl.load(Q + batch * SQB + draft * SQJ + h[:, None] * SQH + d[None, :])
        dots = tl.dot(_e4m3fn_to_half(query), tl.trans(_e4m3fn_to_half(kval)), out_dtype=tl.float32)
        weight = tl.load(W + row * SW + h)
        logits = tl.sum(tl.maximum(dots * scale[None, :], 0.0) * weight[:, None], 0)
        local_col = col - start
        keys = _pack_compact_key(logits, local_col, valid)
        tl.store(KEYS + row * compact_w + slot, keys, mask=slot_mask)
    else:
        tl.store(KEYS + row * compact_w + slot, tl.zeros((TILE,), dtype=tl.int64), mask=slot_mask)


def _eligible(q, weights, candidates, width):
    return (q.is_cuda and torch.cuda.get_device_capability(q.device) == (8, 6)
            and q.dtype == torch.float8_e4m3fn and q.shape[-2:] == (32, 128)
            and q.stride(-1) == 1 and weights.dtype == torch.float32 and weights.stride(-1) == 1
            and candidates.ndim == 2 and candidates.shape[1] == 2048
            and candidates.dtype in (torch.int32, torch.int64)
            and weights.shape == (candidates.shape[0], 32)
            and width > candidates.shape[1] * 8
            and q.device == weights.device == candidates.device)


def _launch(q, k, scale, w, starts, ends, c, table, width, page):
    out = torch.full((c.shape[0], width), -torch.inf, dtype=torch.float32, device=q.device)
    if not c.shape[0]: return out
    tile = 64
    _candidate_scores[(c.shape[0],triton.cdiv(c.shape[1] * 8,tile)+1)](
        q.view(torch.uint8), k.view(torch.uint8), scale, w, starts, ends, c, table, out,
        width, k.shape[0], q.shape[1], page, *q.stride()[:3], k.stride(0), scale.stride(0),
        w.stride(0), starts.stride(0), *ends.stride(), *c.stride(), *table.stride(),
        table.shape[1], c.shape[1], tile, num_warps=4, num_stages=1)
    return out


def _compact_keys_to_topk(keys: torch.Tensor, topk_indices: torch.Tensor,
                          topk_tokens: int) -> None:
    """Extract top-k request-local indices (-1 padded) from compact packed
    int64 keys [M, compact_w] into `topk_indices` [M, topk_tokens]."""
    compact_w = keys.shape[1]
    k_sel = min(topk_tokens, compact_w)
    top_keys = torch.topk(keys, k_sel, dim=-1).values
    idx = torch.where(
        top_keys != 0,
        (_COMPACT_IDX_MASK_PY - (top_keys & _COMPACT_IDX_MASK_PY)).to(torch.int32),
        -1,
    )
    topk_indices[:, :k_sel].copy_(idx)
    if k_sel < topk_tokens:
        topk_indices[:, k_sel:topk_tokens].fill_(-1)


def _launch_compact_topk(q, k, scale, w, starts, ends, c, table, width, page,
                         topk_indices, topk_tokens):
    M = c.shape[0]
    if not M:
        return True
    compact_w = c.shape[1] * 8 + 1
    keys = torch.empty((M, compact_w), dtype=torch.int64, device=q.device)
    tile = 64
    _candidate_scores_compact[(M, triton.cdiv(c.shape[1] * 8, tile) + 1)](
        q.view(torch.uint8), k.view(torch.uint8), scale, w, starts, ends, c, table, keys,
        width, k.shape[0], q.shape[1], page, *q.stride()[:3], k.stride(0), scale.stride(0),
        w.stride(0), starts.stride(0), *ends.stride(), *c.stride(), *table.stride(),
        table.shape[1], c.shape[1], tile, num_warps=4, num_stages=1)
    _compact_keys_to_topk(keys, topk_indices, topk_tokens)
    return True


def prefill(q, k, scale, weights, starts, ends, candidates):
    if (q.ndim != 3 or not _eligible(q, weights, candidates, k.shape[0])
        or q.shape[0] != candidates.shape[0] or k.ndim != 2 or k.shape[1] != 128
        or k.dtype != q.dtype or k.stride(1) != 1 or scale.dtype != torch.float32
        or scale.numel() != k.shape[0] or starts.shape != q.shape[:1] or ends.shape != starts.shape
        or starts.dtype not in (torch.int32, torch.int64) or ends.dtype != starts.dtype
        or any(t.device != q.device for t in (k, scale, starts, ends))):
        return None
    # Unused pointer arguments refer to existing tensors; no copies are needed.
    return _launch(q.unsqueeze(1), k, scale.reshape(-1), weights, starts, ends[:,None],
                   candidates, candidates, k.shape[0], 0)


def prefill_topk(q, k, scale, weights, starts, ends, candidates,
                 topk_indices, topk_tokens: int) -> bool:
    """Compact candidate-only prefill scoring + top-k into `topk_indices`.
    Avoids allocating [M, width] dense logits (O(M * NC * 8) VRAM instead)."""
    width = k.shape[0]
    if (q.ndim != 3 or not _eligible(q, weights, candidates, width)
        or width > _COMPACT_IDX_MASK_PY + 1
        or q.shape[0] != candidates.shape[0] or k.ndim != 2 or k.shape[1] != 128
        or k.dtype != q.dtype or k.stride(1) != 1 or scale.dtype != torch.float32
        or scale.numel() != width or starts.shape != q.shape[:1] or ends.shape != starts.shape
        or starts.dtype not in (torch.int32, torch.int64) or ends.dtype != starts.dtype
        or topk_indices.shape != (q.shape[0], topk_tokens)
        or topk_indices.dtype != torch.int32
        or any(t.device != q.device for t in (k, scale, starts, ends, topk_indices))):
        return False
    return _launch_compact_topk(
        q.unsqueeze(1), k, scale.reshape(-1), weights, starts, ends[:, None],
        candidates, candidates, width, 0, topk_indices, topk_tokens)


def decode(q, k, weights, ends, table, candidates, width):
    if (q.ndim != 4 or not _eligible(q, weights, candidates, width)
        or q.shape[0]*q.shape[1] != candidates.shape[0] or ends.shape != q.shape[:2]
        or ends.dtype not in (torch.int32, torch.int64) or table.ndim != 2 or table.shape[0] != q.shape[0]
        or table.dtype not in (torch.int32, torch.int64) or k.ndim != 4 or not k.shape[0]
        or k.shape[1] not in (64,128) or k.shape[2:] != (1,132) or k.dtype != torch.uint8
        or k.stride(-1) != 1 or k.stride(1)!=132 or k.stride(0)%4 or k.storage_offset()%4
        or any(t.device != q.device for t in (k, ends, table))):
        return None
    return _launch(q, k, weights, weights, ends, ends, candidates, table, width, k.shape[1])


def decode_topk(q, k, weights, ends, table, candidates, width,
                topk_indices, topk_tokens: int) -> bool:
    """Compact candidate-only decode scoring + top-k into `topk_indices`.
    Avoids allocating [M, max_model_len] dense logits."""
    if (q.ndim != 4 or not _eligible(q, weights, candidates, width)
        or width > _COMPACT_IDX_MASK_PY + 1
        or q.shape[0] * q.shape[1] != candidates.shape[0] or ends.shape != q.shape[:2]
        or ends.dtype not in (torch.int32, torch.int64) or table.ndim != 2 or table.shape[0] != q.shape[0]
        or table.dtype not in (torch.int32, torch.int64) or k.ndim != 4 or not k.shape[0]
        or k.shape[1] not in (64, 128) or k.shape[2:] != (1, 132) or k.dtype != torch.uint8
        or k.stride(-1) != 1 or k.stride(1) != 132 or k.stride(0) % 4 or k.storage_offset() % 4
        or topk_indices.shape != (candidates.shape[0], topk_tokens)
        or topk_indices.dtype != torch.int32
        or any(t.device != q.device for t in (k, ends, table, topk_indices))):
        return False
    ok = _launch_compact_topk(
        q, k, weights, weights, ends, ends, candidates, table, width, k.shape[1],
        topk_indices, topk_tokens)
    if ok:
        from vllm.model_executor.layers.indexer_topk import (
            _STABLE_TOPK,
            _sort_topk_inplace,
        )
        if _STABLE_TOPK:
            _sort_topk_inplace(topk_indices)
    return ok
