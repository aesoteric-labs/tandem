"""GPU regression tests for split-row Triton top-p masking (`_topp_sb_mask_kernel`).

Covers the float32 ULP-absorption bug in vLLM v0.31.0's split-row top-p kernel,
where adding `M` back to `log(pivot) + log(Z)` rounds `pivot_logit` up to `M`
when `M` is large (e.g. `1.0e9f` forced by `thinking_token_budget`, where
`ULP(1.0e9f) = 64.0f`), causing `x > pivot_logit` to mask every token
(including the argmax) to `-inf`.
"""

import pytest
import torch

from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required to execute Triton top-p kernels",
)

VOCAB_SIZE = 129_280
FORCED_TID = 128_822


def _reference_top_p(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch sort-based top-p reference in float32."""
    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(probs, dim=-1)
    # Keep all tokens up to and including the first token that reaches `p`.
    remove = (cumprobs - probs) >= p.unsqueeze(-1)
    remove[:, 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.empty_like(logits)
    out.scatter_(-1, sorted_indices, sorted_logits)
    return out


@pytest.mark.parametrize("forced_val", [1.0e9, 2.0e9])
@pytest.mark.parametrize("p_val", [0.5, 0.95, 0.99])
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_forced_large_logit_preserved(
    batch_size: int, p_val: float, forced_val: float
) -> None:
    """Forced `</think>` logit (`1e9`/`2e9`) under standalone top-p must survive."""
    gen = torch.Generator(device="cuda").manual_seed(42 + batch_size)
    logits = torch.empty(
        (batch_size, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    logits[:, FORCED_TID] = forced_val

    p = torch.full((batch_size,), p_val, dtype=torch.float32, device="cuda")
    out = apply_top_k_top_p_triton(logits.clone(), k=None, p=p)

    # Forced token must stay finite and unmodified, and remain argmax.
    forced_out = out[:, FORCED_TID]
    assert torch.isfinite(forced_out).all(), (
        f"Forced token masked out for B={batch_size}, p={p_val}, val={forced_val}"
    )
    assert torch.equal(forced_out, torch.full_like(forced_out, forced_val))
    assert (out.argmax(dim=-1) == FORCED_TID).all()

    # Every other normal logit has negligible probability (~exp(-1e9)) and must be -inf.
    other_mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device="cuda")
    other_mask[FORCED_TID] = False
    assert torch.isneginf(out[:, other_mask]).all()


def test_two_large_logits_1e9_preserved() -> None:
    """Two large logits (`1.0e9` and `1.0e9 - 0.5`) with p=0.95 both survive.

    In float32 `1.0e9 - 0.5 == 1.0e9` (ULP=64), giving two equal max logits
    with 0.5 probability each. Unpatched `pivot_logit = log(pivot)+logZ+M`
    rounds to `1.0e9` and masks both to `-inf`; shifted-space keeps both.
    """
    tid_a, tid_b = FORCED_TID, 100
    gen = torch.Generator(device="cuda").manual_seed(123)
    logits = torch.empty(
        (2, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    logits[:, tid_a] = 1.0e9
    logits[:, tid_b] = 1.0e9 - 0.5

    p = torch.full((2,), 0.95, dtype=torch.float32, device="cuda")
    out = apply_top_k_top_p_triton(logits.clone(), k=None, p=p)

    assert torch.isfinite(out[:, tid_a]).all()
    assert torch.isfinite(out[:, tid_b]).all()
    other_mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device="cuda")
    other_mask[tid_a] = False
    other_mask[tid_b] = False
    assert torch.isneginf(out[:, other_mask]).all()

    # With p=0.4 (each tied 1e9 token has prob 0.5), deterministic index-ordered
    # tie-breaking keeps only the lower-indexed token (tid_b=100).
    p_tie = torch.full((2,), 0.4, dtype=torch.float32, device="cuda")
    out_tie = apply_top_k_top_p_triton(logits.clone(), k=None, p=p_tie)
    assert torch.isfinite(out_tie[:, tid_b]).all()
    assert torch.isneginf(out_tie[:, tid_a]).all()
    assert torch.isneginf(out_tie[:, other_mask]).all()


@pytest.mark.parametrize(
    "hi,delta",
    [
        (1.0e6, 0.5),     # ULP(1e6)=0.0625; distinct fp32 values, p1~0.622, p2~0.378
        (1.0e6, 0.0625),  # 1-ULP gap at 1e6; p1~0.516, p2~0.484, pivot_shifted in (-0.0625, 0)
        (1.0e7, 1.0),     # ULP(1e7)=1.0;    distinct fp32 values, p1~0.731, p2~0.269
    ],
)
def test_two_distinct_large_logits_shifted_precision(
    hi: float, delta: float
) -> None:
    """Distinct large logits keep exact relative separation in shifted space."""
    tid_a, tid_b = FORCED_TID, 42
    gen = torch.Generator(device="cuda").manual_seed(777)
    base = torch.empty(
        (2, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    base[:, tid_a] = hi
    base[:, tid_b] = hi - delta
    assert float(base[0, tid_a]) > float(base[0, tid_b])

    # With p=0.95, top-1 probability (<0.75) is below p, so both must survive.
    out_95 = apply_top_k_top_p_triton(
        base.clone(),
        k=None,
        p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
    )
    assert torch.isfinite(out_95[:, tid_a]).all()
    assert torch.isfinite(out_95[:, tid_b]).all()
    other_mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device="cuda")
    other_mask[tid_a] = False
    other_mask[tid_b] = False
    assert torch.isneginf(out_95[:, other_mask]).all()

    # With p=0.5, top-1 probability (>0.5) alone exceeds p, so only tid_a survives.
    # On unpatched code, adding M back to the negative log-pivot rounds up to M
    # under ULP absorption (e.g. hi=1e6 with 1-ULP gap), masking even tid_a to -inf.
    out_50 = apply_top_k_top_p_triton(
        base.clone(),
        k=None,
        p=torch.full((2,), 0.5, dtype=torch.float32, device="cuda"),
    )
    assert torch.isfinite(out_50[:, tid_a]).all()
    assert torch.isneginf(out_50[:, tid_b]).all()
    assert torch.isneginf(out_50[:, other_mask]).all()


@pytest.mark.parametrize("p_val", [0.1, 0.5, 0.9, 0.95, 0.99])
def test_normal_logits_match_reference(p_val: float) -> None:
    """Normal logits in [-10, 10] match exact PyTorch top-p with zero regression."""
    batch_size = 4
    gen = torch.Generator(device="cuda").manual_seed(2026)
    logits = torch.empty(
        (batch_size, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    # Add a few peaked tokens so the distribution has realistic head/tail mass.
    logits[:, 10] += 8.0
    logits[:, 20] += 6.5
    logits[:, 30] += 5.0

    p = torch.full((batch_size,), p_val, dtype=torch.float32, device="cuda")
    out = apply_top_k_top_p_triton(logits.clone(), k=None, p=p)
    ref = _reference_top_p(logits, p)

    probs = torch.softmax(logits, dim=-1)
    for row in range(batch_size):
        kept = torch.isfinite(out[row])
        masked = torch.isneginf(out[row])
        assert kept.any(), f"Row {row} masked all tokens for p={p_val}"
        assert (kept | masked).all()
        # Kept tokens retain their exact original logits.
        assert torch.equal(out[row, kept], logits[row, kept])
        # Argmax is preserved.
        assert int(out[row].argmax()) == int(logits[row].argmax())
        # Monotonicity: every kept logit >= every masked logit.
        if masked.any():
            assert float(logits[row, kept].min()) >= float(logits[row, masked].max())
        # Top-p mass invariant and tight agreement with exact sort reference.
        kept_mass = float(probs[row, kept].sum())
        ref_kept = torch.isfinite(ref[row])
        ref_mass = float(probs[row, ref_kept].sum())
        assert kept_mass >= p_val - 1e-4
        assert abs(kept_mass - ref_mass) < 5e-3


def test_edge_cases_p1_tiny_p_equal_and_neginf() -> None:
    """Cover p=1.0, tiny p, equal, -inf, large negative M, and +inf logits."""
    gen = torch.Generator(device="cuda").manual_seed(999)

    # 1. p = 1.0: complete no-op even with forced 1.0e9 logit.
    logits_p1 = torch.empty(
        (2, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    logits_p1[0, FORCED_TID] = 1.0e9
    out_p1 = apply_top_k_top_p_triton(
        logits_p1.clone(),
        k=None,
        p=torch.ones(2, dtype=torch.float32, device="cuda"),
    )
    assert torch.equal(out_p1, logits_p1)

    # 2. Tiny p (pivot approaches 1/Z): never masks all tokens, argmax survives.
    logits_small_p = torch.empty(
        (3, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    logits_small_p[0, FORCED_TID] = 1.0e9
    # Row 1: two dominant, nearly tied top logits so each has prob ~0.5 and
    # the top-p boundary sits tightly below 1/Z (pivot * Z ~ 1.0 - 1e-5).
    logits_small_p[1, 5] = 20.0
    logits_small_p[1, 6] = 20.0 - 1e-5
    p_small = torch.full((3,), 1e-5, dtype=torch.float32, device="cuda")
    out_small_p = apply_top_k_top_p_triton(logits_small_p.clone(), k=None, p=p_small)
    assert torch.isfinite(out_small_p).any(dim=-1).all()
    assert torch.equal(out_small_p.argmax(dim=-1), logits_small_p.argmax(dim=-1))
    assert torch.isfinite(out_small_p[0, FORCED_TID])
    assert torch.isfinite(out_small_p[1, 5])

    # 3. All-equal logits (0.0 and 1.0e9): uniform row keeps everything.
    for val in (0.0, -5.0, 1.0e9):
        eq_logits = torch.full(
            (2, VOCAB_SIZE), val, dtype=torch.float32, device="cuda"
        )
        out_eq = apply_top_k_top_p_triton(
            eq_logits.clone(),
            k=None,
            p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
        )
        assert torch.equal(out_eq, eq_logits)

    # 4. Pre-masked -inf logits (e.g. grammar mask) + forced 1.0e9 token.
    masked_logits = torch.full(
        (2, VOCAB_SIZE), float("-inf"), dtype=torch.float32, device="cuda"
    )
    masked_logits[:, :16] = torch.linspace(-2.0, 2.0, 16, device="cuda")
    masked_logits[:, FORCED_TID] = 1.0e9
    out_masked = apply_top_k_top_p_triton(
        masked_logits.clone(),
        k=None,
        p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
    )
    assert torch.isfinite(out_masked[:, FORCED_TID]).all()
    assert (out_masked.argmax(dim=-1) == FORCED_TID).all()
    other_mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device="cuda")
    other_mask[FORCED_TID] = False
    assert torch.isneginf(out_masked[:, other_mask]).all()

    # 5. All -inf row: stays -inf without NaN or crash.
    all_neginf = torch.full(
        (2, VOCAB_SIZE), float("-inf"), dtype=torch.float32, device="cuda"
    )
    out_neginf = apply_top_k_top_p_triton(
        all_neginf.clone(),
        k=None,
        p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
    )
    assert torch.isneginf(out_neginf).all()

    # 6. Large negative M (-1.0e9 vs -1.0e9 - 64.0): symmetric negative-M
    # shifted subtraction keeps only the argmax token (-1.0e9) and masks the rest.
    neg_large = torch.full(
        (2, VOCAB_SIZE), -1.0e9 - 64.0, dtype=torch.float32, device="cuda"
    )
    neg_large[:, FORCED_TID] = -1.0e9
    out_neg_large = apply_top_k_top_p_triton(
        neg_large.clone(),
        k=None,
        p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
    )
    assert torch.isfinite(out_neg_large[:, FORCED_TID]).all()
    assert torch.equal(
        out_neg_large[:, FORCED_TID],
        torch.full((2,), -1.0e9, dtype=torch.float32, device="cuda"),
    )
    assert (out_neg_large.argmax(dim=-1) == FORCED_TID).all()
    assert torch.isneginf(out_neg_large[:, other_mask]).all()

    # 7. +inf logit: non-finite guard leaves the row unmasked and NaN-free.
    posinf_logits = torch.empty(
        (2, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    posinf_logits[:, FORCED_TID] = float("inf")
    out_posinf = apply_top_k_top_p_triton(
        posinf_logits.clone(),
        k=None,
        p=torch.full((2,), 0.95, dtype=torch.float32, device="cuda"),
    )
    assert not torch.isnan(out_posinf).any()
    assert torch.equal(out_posinf, posinf_logits)


def test_mixed_batch_k_disables_topk_on_p_only_rows() -> None:
    """Mixed batch where k >= V routes p-only rows to split-row pipeline (`HAS_K=True`)."""
    gen = torch.Generator(device="cuda").manual_seed(314)
    logits = torch.empty(
        (3, VOCAB_SIZE), dtype=torch.float32, device="cuda"
    ).uniform_(-10.0, 10.0, generator=gen)
    logits[0, FORCED_TID] = 1.0e9  # p-only row (k=VOCAB_SIZE) -> split-row kernel
    logits[1, FORCED_TID] = 1.0e9  # active top-k + top-p row (k=64) -> monolithic
    logits[2, 7] = 12.0  # p-only normal row (k=VOCAB_SIZE)

    k = torch.tensor([VOCAB_SIZE, 64, VOCAB_SIZE], dtype=torch.int32, device="cuda")
    p = torch.tensor([0.95, 0.95, 0.95], dtype=torch.float32, device="cuda")
    out = apply_top_k_top_p_triton(logits.clone(), k=k, p=p)

    # Row 0 (split-row, HAS_K=True): forced logit preserved, rest masked.
    assert torch.isfinite(out[0, FORCED_TID])
    assert int(out[0].argmax()) == FORCED_TID
    other_mask = torch.ones(VOCAB_SIZE, dtype=torch.bool, device="cuda")
    other_mask[FORCED_TID] = False
    assert torch.isneginf(out[0, other_mask]).all()

    # Row 1 (monolithic top-k + top-p): forced logit stays finite and argmax.
    assert torch.isfinite(out[1, FORCED_TID])
    assert int(out[1].argmax()) == FORCED_TID

    # Row 2 (split-row normal): argmax preserved and finite.
    assert int(out[2].argmax()) == 7
    assert torch.isfinite(out[2, 7])
