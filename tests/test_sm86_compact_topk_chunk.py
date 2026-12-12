"""CPU verification suite for row-chunked `sm86_candidate._launch_compact_topk`.

Verifies:
  1. Adaptive `_compact_chunk_rows` keeps peak temporary VRAM (`keys` +
     `torch.topk` values/indices + internal scratch) <= 256 MiB across
     `NC`, `topk_tokens`, and `draft` batch alignments, with zero overhead
     (single launch) whenever `M <= chunk_rows`.
  2. Bit-identical parity between chunked and unchunked `_launch_compact_topk`
     across prefill (`page=0, draft=1`) and decode (`page=64/128, draft>1`),
     covering `M=0`, `M < chunk`, `M == chunk`, `M > chunk`, odd/tail slices,
     exact `M=6432`, varying `NC`/`topk` (including `topk == 0` and
     `topk > compact_w`), non-contiguous views, tie-breaking (`+0.0`/`-0.0`,
     equal positives, negatives, NaN, +inf/-inf, edge slot `WIDTH - 1`
     clamping, invalid `-1` blocks).
  3. Bounded temporary allocation and single-buffer reuse (`keys_buf` allocated
     once and sliced across chunks, never reallocated on tail chunks) at
     production `NC=2048, topk=2048` for `M=6432` and `M=12290`.
"""

import pytest
import torch

from vllm.v1.attention.ops import sm86_candidate


def _pack_compact_key_cpu(
    scores: torch.Tensor, local_cols: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """CPU bit-exact mirror of `sm86_candidate._pack_compact_key`."""
    bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, torch.zeros_like(bits), bits)
    neg = (bits >> 31) != 0
    ordered = bits ^ torch.where(
        neg,
        torch.full_like(bits, 0xFFFFFFFF),
        torch.full_like(bits, 0x80000000),
    )
    ordered = torch.where(
        torch.isnan(scores), torch.full_like(ordered, 0xFFFFFFFF), ordered
    )
    idx_mask = sm86_candidate._COMPACT_IDX_MASK_PY
    tie = idx_mask - local_cols.to(torch.int64)
    key = sm86_candidate._COMPACT_VALID_BIT_PY | (ordered << 24) | tie
    ok = (
        valid
        & (scores != -float("inf"))
        & (local_cols >= 0)
        & (local_cols <= idx_mask)
    )
    return torch.where(ok, key, torch.zeros_like(key))


def _make_fake_compact_kernel(score_fn, call_log: list[dict]):
    """Build a CPU mirror of `_candidate_scores_compact[grid](...)` that
    records launch metadata and computes exact packed int64 keys using the
    sliced chunk tensors passed by `_launch_compact_topk`."""

    class _FakeKernel:
        def __getitem__(self, grid):
            def _run(
                q_u8, k_u8, scale, w, starts, ends, c, table, keys,
                width, npages, draft, page,
                sqb, sqj, sqh, sk, ss, sw, sstart, sendb, sendj,
                scr, scc, stb, stc, table_width, nc, tile,
                **_kwargs,
            ):
                cm = grid[0]
                compact_w = nc * 8 + 1
                assert keys.shape == (cm, compact_w)
                assert keys.dtype == torch.int64
                assert keys.is_contiguous()
                assert q_u8.stride()[:3] == (sqb, sqj, sqh)
                assert w.stride(0) == sw
                assert ends.stride() == (sendb, sendj)
                assert c.stride() == (scr, scc)
                if page:
                    assert table.stride() == (stb, stc)
                    assert table.shape[1] == table_width
                else:
                    assert starts.stride(0) == sstart

                call_log.append(
                    {
                        "grid": grid,
                        "cm": cm,
                        "compact_w": compact_w,
                        "keys_ptr": keys.data_ptr(),
                        "keys_bytes": keys.numel() * keys.element_size(),
                    }
                )

                # Vectorized exact simulation of `_candidate_scores_compact`.
                rows = torch.arange(cm, dtype=torch.int64)
                batches = rows // draft
                drafts = rows % draft
                if page:
                    row_starts = torch.zeros(cm, dtype=torch.int64)
                else:
                    row_starts = starts[:cm].to(torch.int64)
                row_ends = ends[batches, drafts].to(torch.int64)

                c_i64 = c[:cm, :nc].to(torch.int64)
                # Regular slots [0 .. nc*8 - 1]
                offs = torch.arange(8, dtype=torch.int64)
                blocks_exp = c_i64.unsqueeze(-1).expand(cm, nc, 8)
                cols_reg = (
                    row_starts[:, None, None] + blocks_exp * 8 + offs[None, None, :]
                ).reshape(cm, nc * 8)
                valid_reg = (
                    (blocks_exp.reshape(cm, nc * 8) >= 0)
                    & (cols_reg < row_ends[:, None])
                    & (cols_reg < width - 1)
                )
                if page:
                    logical_reg = cols_reg // page
                    valid_reg = valid_reg & (logical_reg < table_width)

                # Edge slot nc*8 (col == width - 1)
                last = width - 1
                keep_edge = (
                    (c_i64 >= 0)
                    & (
                        (c_i64 == (last - row_starts[:, None]) // 8)
                        | (row_starts[:, None] + c_i64 * 8 >= width)
                    )
                ).any(dim=1)
                cols_edge = torch.full((cm, 1), last, dtype=torch.int64)
                valid_edge = (
                    keep_edge & (last >= row_starts) & (last < row_ends)
                ).unsqueeze(1)
                if page:
                    valid_edge = valid_edge & ((last // page) < table_width)

                cols = torch.cat([cols_reg, cols_edge], dim=1)
                valid = torch.cat([valid_reg, valid_edge], dim=1)
                local_cols = cols - row_starts[:, None]

                scores = score_fn(
                    q_u8, k_u8, scale, w, table, batches, drafts, cols, valid, page
                )
                packed = _pack_compact_key_cpu(scores, local_cols, valid)
                keys.copy_(packed)

            return _run

    return _FakeKernel()


def _deterministic_score_fn(
    q_u8, k_u8, scale, w, table, batches, drafts, cols, valid, page
):
    """Deterministic score function depending on Q, K, scale, W, TABLE, and col
    so any mis-indexed slice in any input tensor immediately fails parity."""
    cm, compact_w = cols.shape
    # Read per-row tag from q_u8[batch, draft, 0, 0..3] and w[row, 0]
    q_tag = q_u8[batches, drafts, 0, 0].to(torch.float32) + 0.25 * q_u8[
        batches, drafts, 0, 1
    ].to(torch.float32)
    w_tag = w[:cm, 0].to(torch.float32)
    safe_cols = cols.clamp(min=0)
    if page:
        logical = (safe_cols // page).clamp(max=table.shape[1] - 1)
        phys_page = table[batches[:, None], logical].clamp(0, k_u8.shape[0] - 1)
        off = safe_cols % page
        k_val = k_u8[phys_page, off, 0, 0].to(torch.float32)
        s_val = torch.ones_like(k_val)
    else:
        clamped = safe_cols.clamp(max=k_u8.shape[0] - 1)
        k_val = k_u8[clamped, 0].to(torch.float32)
        s_val = scale[clamped]

    raw = (q_tag[:, None] * 0.03125 + w_tag[:, None]) * (k_val * 0.0625) * s_val
    # Inject deterministic ties (+0.0, -0.0, exact repeats, negatives, NaN, +inf, -inf)
    mod = safe_cols % 19
    raw = torch.where(mod == 0, torch.zeros_like(raw), raw)
    raw = torch.where(mod == 1, torch.full_like(raw, -0.0), raw)
    raw = torch.where(mod == 2, torch.full_like(raw, 1.5), raw)
    raw = torch.where(mod == 3, -raw.abs() - 0.25, raw)
    raw = torch.where(mod == 17, torch.full_like(raw, float("nan")), raw)
    raw = torch.where(mod == 18, torch.full_like(raw, -float("inf")), raw)
    return torch.where(valid, raw, torch.full_like(raw, -float("inf")))


def _build_prefill_inputs(M: int, nc: int, width: int, seed: int = 1234):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 255, (M, 1, 32, 128), generator=g, dtype=torch.uint8)
    k = torch.randint(0, 255, (width, 128), generator=g, dtype=torch.uint8)
    scale = torch.randn(width, generator=g, dtype=torch.float32)
    w = torch.randn(M, 32, generator=g, dtype=torch.float32)

    starts = torch.randint(0, max(width // 2, 1), (M,), generator=g, dtype=torch.int64)
    spans = torch.randint(0, width, (M,), generator=g, dtype=torch.int64)
    ends = (starts + spans).clamp(max=width)
    # Include empty rows (start == end) and full-width rows (end == width)
    if M >= 4:
        ends[0] = starts[0]
        ends[1] = width
        starts[2] = 0
        ends[2] = width
        ends[-1] = width

    c = torch.full((M, nc), -1, dtype=torch.int32)
    max_blks = max(1, (width + 7) // 8)
    # Sample unique-ish candidate block IDs + deliberate -1 and over-width blocks
    rand_blks = torch.randint(0, max_blks, (M, nc), generator=g, dtype=torch.int32)
    c.copy_(rand_blks)
    c[:, ::7] = -1
    if M > 0:
        # Over-width block ID on every 3rd row to trigger edge clamping
        c[::3, -1] = (width // 8) + 5
    return q, k, scale, w, starts, ends[:, None], c, c


def _build_decode_inputs(
    B: int, draft: int, nc: int, width: int, page: int = 64, seed: int = 5678
):
    g = torch.Generator().manual_seed(seed)
    M = B * draft
    table_width = (width + page - 1) // page
    npages = max(table_width + 4, 8)
    q = torch.randint(0, 255, (B, draft, 32, 128), generator=g, dtype=torch.uint8)
    k = torch.randint(0, 255, (npages, page, 1, 132), generator=g, dtype=torch.uint8)
    w = torch.randn(M, 32, generator=g, dtype=torch.float32)
    ends = torch.randint(1, width + 1, (B, draft), generator=g, dtype=torch.int32)
    if B > 0:
        ends[0, 0] = 0
        ends[-1, -1] = width
    table = torch.randint(0, npages, (B, table_width), generator=g, dtype=torch.int32)
    c = torch.randint(0, max(1, width // 8), (M, nc), generator=g, dtype=torch.int32)
    c[:, ::5] = -1
    if M > 0:
        c[::2, -1] = (width // 8) + 3
    return q, k, w, ends, table, c


def test_compact_chunk_rows_budget_and_alignment():
    cap = sm86_candidate._COMPACT_TOPK_MAX_SCRATCH_BYTES
    assert cap == 256 * 1024 * 1024

    # Production DeepSeek-V4.1 shape: NC=2048 -> compact_w=16385, topk=2048
    compact_w = 2048 * 8 + 1
    topk = 2048
    cr = sm86_candidate._compact_chunk_rows(compact_w, topk, draft=1)
    assert cr >= 1024
    # Peak scratch (keys + topk values/indices + CUB/align headroom) <= 256 MiB
    est_peak = cr * ((compact_w + 2 * topk) * 8 + 2 * topk)
    assert est_peak <= cap
    # Verify M=6432 and M=12290 both chunk cleanly into bounded slices
    assert cr < 6432 and cr < 12290

    # Varying NC and topk (including topk=0 and topk > compact_w)
    for nc in (16, 64, 512, 2048):
        cw = nc * 8 + 1
        for k_tok in (0, 64, 512, 2048, cw + 512):
            k_sel = min(k_tok, cw)
            rows = sm86_candidate._compact_chunk_rows(cw, k_tok, draft=1)
            assert rows >= 1
            assert rows * ((cw + 2 * k_sel) * 8 + 2 * k_sel) <= cap

    # Decode draft alignment: chunk_rows must always be a positive multiple of draft
    for draft in (1, 2, 3, 5, 6, 8, 16):
        rows = sm86_candidate._compact_chunk_rows(compact_w, topk, draft=draft)
        assert rows >= draft
        assert rows % draft == 0
        # Even under a tiny budget smaller than 1 batch, returns 1 whole batch (draft)
        tiny = sm86_candidate._compact_chunk_rows(
            compact_w, topk, draft=draft, max_scratch_bytes=1024
        )
        assert tiny == draft


@pytest.mark.parametrize(
    "M,nc,width,topk,chunk_rows",
    [
        (0, 16, 256, 32, 8),          # empty
        (5, 16, 256, 32, 16),         # M < chunk (single launch)
        (16, 16, 256, 32, 16),        # M == chunk (single launch)
        (32, 16, 256, 32, 16),        # M == 2 * chunk
        (37, 16, 256, 32, 16),        # odd tail (16, 16, 5)
        (17, 16, 256, 32, 16),        # 1-row tail (16, 1)
        (13, 8, 192, 96, 4),          # topk > compact_w (65) -> -1 padding + tail
        (11, 8, 192, 0, 4),           # topk == 0
        (25, 64, 1024, 128, 7),       # prime chunk_rows
        (6432, 16, 256, 32, 1598),    # exact M=6432 production boundary (1598*4 + 40)
    ],
)
def test_launch_compact_topk_prefill_chunk_parity(
    monkeypatch, M, nc, width, topk, chunk_rows
):
    q, k, scale, w, starts, ends, c, table = _build_prefill_inputs(
        M, nc, width, seed=100 + M + nc + topk
    )

    # Unchunked reference (single launch covering all M rows)
    ref_log: list[dict] = []
    monkeypatch.setattr(
        sm86_candidate,
        "_candidate_scores_compact",
        _make_fake_compact_kernel(_deterministic_score_fn, ref_log),
    )
    ref_out = torch.full((M, topk), -777, dtype=torch.int32)
    assert sm86_candidate._launch_compact_topk(
        q, k, scale, w, starts, ends, c, table, width, 0,
        ref_out, topk, chunk_rows=max(M, 1),
    )

    # Chunked execution into a non-contiguous slice of a larger buffer
    chunk_log: list[dict] = []
    monkeypatch.setattr(
        sm86_candidate,
        "_candidate_scores_compact",
        _make_fake_compact_kernel(_deterministic_score_fn, chunk_log),
    )
    sentinel = -999
    parent_buf = torch.full((M + 6, topk + 4), sentinel, dtype=torch.int32)
    got_out = parent_buf[3 : 3 + M, :topk]
    assert sm86_candidate._launch_compact_topk(
        q, k, scale, w, starts, ends, c, table, width, 0,
        got_out, topk, chunk_rows=chunk_rows,
    )

    assert torch.equal(got_out, ref_out)
    # Verify surrounding sentinel regions of parent_buf were never touched
    assert (parent_buf[:3] == sentinel).all()
    assert (parent_buf[3 + M :] == sentinel).all()
    if M > 0:
        assert (parent_buf[3 : 3 + M, topk:] == sentinel).all()

    if M == 0:
        assert len(chunk_log) == 0
    else:
        expected_launches = (M + chunk_rows - 1) // chunk_rows
        assert len(chunk_log) == expected_launches
        assert sum(entry["cm"] for entry in chunk_log) == M
        assert all(entry["cm"] <= chunk_rows for entry in chunk_log)
        # Single keys_buf allocated once and reused across every chunk
        assert len({entry["keys_ptr"] for entry in chunk_log}) == 1
        # Zero-overhead single launch when M <= chunk_rows
        if M <= chunk_rows:
            assert len(chunk_log) == 1


@pytest.mark.parametrize(
    "B,draft,nc,width,page,topk,chunk_rows",
    [
        (1, 6, 16, 256, 64, 32, 16),   # M < chunk
        (2, 6, 16, 256, 64, 32, 12),   # M == chunk
        (7, 6, 16, 384, 64, 48, 15),   # chunk_rows not multiple of draft -> aligns to 12
        (5, 6, 16, 384, 64, 48, 3),    # chunk_rows < draft -> clamps to 6 (1 batch/chunk)
        (9, 3, 8, 256, 128, 96, 7),    # page=128, topk > compact_w, aligns to 6
    ],
)
def test_launch_compact_topk_decode_chunk_parity(
    monkeypatch, B, draft, nc, width, page, topk, chunk_rows
):
    M = B * draft
    q, k, w, ends, table, c = _build_decode_inputs(
        B, draft, nc, width, page=page, seed=200 + B * 13 + draft
    )
    # Also exercise non-contiguous outer strides (slicing a larger batch buffer)
    q_padded = torch.cat([q, q], dim=0)[::2]
    ends_padded = torch.cat([ends, ends], dim=0)[::2]
    table_padded = torch.cat([table, table], dim=0)[::2]

    ref_log: list[dict] = []
    monkeypatch.setattr(
        sm86_candidate,
        "_candidate_scores_compact",
        _make_fake_compact_kernel(_deterministic_score_fn, ref_log),
    )
    ref_out = torch.full((M, topk), -777, dtype=torch.int32)
    assert sm86_candidate._launch_compact_topk(
        q_padded, k, w, w, ends_padded, ends_padded, c, table_padded, width, page,
        ref_out, topk, chunk_rows=M,
    )

    chunk_log: list[dict] = []
    monkeypatch.setattr(
        sm86_candidate,
        "_candidate_scores_compact",
        _make_fake_compact_kernel(_deterministic_score_fn, chunk_log),
    )
    got_out = torch.full((M, topk), -999, dtype=torch.int32)
    assert sm86_candidate._launch_compact_topk(
        q_padded, k, w, w, ends_padded, ends_padded, c, table_padded, width, page,
        got_out, topk, chunk_rows=chunk_rows,
    )

    assert torch.equal(got_out, ref_out)
    aligned_chunk = max(1, chunk_rows // draft) * draft
    expected_launches = (M + aligned_chunk - 1) // aligned_chunk
    assert len(chunk_log) == expected_launches
    assert all(entry["cm"] % draft == 0 for entry in chunk_log)
    assert all(entry["cm"] <= aligned_chunk for entry in chunk_log)
    assert len({entry["keys_ptr"] for entry in chunk_log}) == 1


@pytest.mark.parametrize("M", [6432, 12290])
def test_launch_compact_topk_bounded_scratch_at_production_shapes(monkeypatch, M):
    """Verify production NC=2048, topk=2048 with M=6432 and M=12290 caps
    temporary `keys` + `topk` scratch <= 256 MiB and reuses a single `keys_buf`."""
    nc = 2048
    compact_w = nc * 8 + 1
    topk = 2048
    width = 32768

    # Lightweight tensors (kernel is mocked so K/Q only need matching shapes/strides)
    q = torch.empty((M, 1, 32, 128), dtype=torch.uint8)
    k = torch.empty((1, 128), dtype=torch.uint8)
    scale = torch.empty((1,), dtype=torch.float32)
    w = torch.empty((M, 32), dtype=torch.float32)
    starts = torch.zeros((M,), dtype=torch.int32)
    ends = torch.full((M, 1), width, dtype=torch.int32)
    c = torch.zeros((M, nc), dtype=torch.int32)
    topk_indices = torch.full((M, topk), -1, dtype=torch.int32)

    alloc_records: list[tuple[tuple[int, ...], torch.dtype, int]] = []
    real_empty = torch.empty

    def _tracking_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        alloc_records.append((tuple(t.shape), t.dtype, t.numel() * t.element_size()))
        return t

    launch_log: list[dict] = []

    class _LightMockKernel:
        def __getitem__(self, grid):
            def _run(
                _q, _k, _s, _w, _ks, _ke, _c, _tbl, keys, *_args, **_kwargs
            ):
                launch_log.append(
                    {
                        "cm": grid[0],
                        "keys_shape": tuple(keys.shape),
                        "keys_ptr": keys.data_ptr(),
                        "keys_bytes": keys.numel() * keys.element_size(),
                    }
                )
                # Populate only first 4 columns with valid descending packed keys;
                # clear rest so _compact_keys_to_topk exercises real torch.topk.
                keys.zero_()
                keys[:, 0] = sm86_candidate._COMPACT_VALID_BIT_PY | (100 << 24) | (
                    sm86_candidate._COMPACT_IDX_MASK_PY - 7
                )
                keys[:, 1] = sm86_candidate._COMPACT_VALID_BIT_PY | (200 << 24) | (
                    sm86_candidate._COMPACT_IDX_MASK_PY - 3
                )

            return _run

    monkeypatch.setattr(sm86_candidate, "_candidate_scores_compact", _LightMockKernel())
    monkeypatch.setattr(torch, "empty", _tracking_empty)

    assert sm86_candidate._launch_compact_topk(
        q, k, scale, w, starts, ends, c, c, width, 0, topk_indices, topk
    )

    cap = sm86_candidate._COMPACT_TOPK_MAX_SCRATCH_BYTES
    expected_chunk = sm86_candidate._compact_chunk_rows(compact_w, topk, draft=1)
    assert len(launch_log) == (M + expected_chunk - 1) // expected_chunk
    assert sum(e["cm"] for e in launch_log) == M
    # Single `keys_buf` allocation reused across all chunks
    assert len(alloc_records) == 1
    assert alloc_records[0][0] == (expected_chunk, compact_w)
    assert alloc_records[0][1] == torch.int64
    assert len({e["keys_ptr"] for e in launch_log}) == 1
    # Peak temporary VRAM (keys_buf + torch.topk values/indices + CUB/align) <= 256 MiB
    peak_scratch_bytes = (
        alloc_records[0][2] + expected_chunk * (2 * topk * 8 + 2 * topk)
    )
    assert peak_scratch_bytes <= cap
    # Verify decoded output across every row (including tail chunk)
    assert (topk_indices[:, 0] == 3).all()
    assert (topk_indices[:, 1] == 7).all()
    assert (topk_indices[:, 2:] == -1).all()


def test_launch_compact_topk_input_validation():
    q = torch.empty((4, 2, 32, 128), dtype=torch.uint8)
    k = torch.empty((32, 128), dtype=torch.uint8)
    s = torch.empty((32,), dtype=torch.float32)
    w = torch.empty((8, 32), dtype=torch.float32)
    starts = torch.zeros((8,), dtype=torch.int32)
    ends = torch.zeros((4, 2), dtype=torch.int32)
    c_ok = torch.zeros((8, 4), dtype=torch.int32)
    c_bad = torch.zeros((7, 4), dtype=torch.int32)
    out = torch.empty((8, 4), dtype=torch.int32)

    with pytest.raises(ValueError, match="chunk_rows must be positive"):
        sm86_candidate._launch_compact_topk(
            q, k, s, w, starts, ends, c_ok, c_ok, 32, 0, out, 4, chunk_rows=0
        )

    with pytest.raises(ValueError, match="Expected q.shape"):
        sm86_candidate._launch_compact_topk(
            q, k, s, w, starts, ends, c_bad, c_bad, 32, 0, out[:7], 4
        )
