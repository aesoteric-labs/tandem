"""CPU and AOT verification suite for the next-wave SM86 (3x RTX A6000)
optimizations:

  1. W4A8-INT8 prefill GEMM (`w4s_i8` in moe_w2_mma.py / moe_w2_cubit.py)
     + W8A8-INT8 MXFP8 dense/shared prefill GEMM (emulation.py).
  2. 3-GPU pipelined prefill (`HELPER_GPU=0` in moe_w2_helper.py / moe_w2_cpu.py
     / moe_w2_cubit.py / moe_w2_delta.py).
  3. Adaptive context-lookup sparse indexer (sparse_attn_indexer.py,
     sm86_candidate.py, sm86_batched_index.py).

Runs completely on CPU without touching live GPUs:
  - Exhaustive 65,536-case verification of `dec4n_s8` and CPU numerical parity
    of `w4s_i8` (`op_case_w4_i8`).
  - MXFP8 W8A8-INT8 block-32 matmul parity (>0.9999 cosine similarity vs BF16
    reference across normal, subnormal, non-tight UE8M0, zero-block, and bias
    cases).
  - Real `nvcc -cubin -Xptxas=-v` compilation of `w4s_i8` across sm_86, sm_90,
    sm_100, sm_120 proving 0 errors, 0 register spills, and INT8 MMA emission.
  - Real Triton AOT compilation + `ptxas --gpu-name=sm_86 -v` verification for
    MXFP8 W8A8-INT8, `PAIR_W4` desc builders, `_fill_causal_topk_prefill`,
    `_candidate_scores_compact`, and `batched_scores` (R=2 and R=4).
  - 3-GPU helper prefill route partitioning, EP disjointness, FP4 preservation,
    H2D ensure skip, and `_DynHelper` prefill-in-flight safety.
  - Exact short-context causal bypass and compact candidate-only top-k
    equivalence (ties, -0.0/+0.0, edge slot clamping, -1 padding).
"""

import ast
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS_DIR = os.path.join(
    REPO_ROOT, "engine/vllm/model_executor/layers/quantization/utils"
)


def _extract_module_str(path: str, name: str) -> str:
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def _real_triton_fn(fn):
    """If vllm.triton_utils stubbed @triton.jit on a CPU-only container,
    re-wrap with real triton.jit so triton.compile(ASTSource(...)) works."""
    import triton
    if hasattr(fn, "arg_names"):
        return fn
    fn.__globals__["tl"] = triton.language
    fn.__globals__["triton"] = triton
    return triton.jit(fn)


def _ptxas_check(ptx: str, arch: str = "sm_86", allow_spills: bool = False) -> str:
    ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if not os.path.exists(ptxas):
        pytest.skip("ptxas not available")
    with tempfile.TemporaryDirectory() as td:
        ptx_path = os.path.join(td, "k.ptx")
        cubin_path = os.path.join(td, "k.cubin")
        with open(ptx_path, "w") as f:
            f.write(ptx)
        r = subprocess.run(
            [ptxas, f"--gpu-name={arch}", "-v", ptx_path, "-o", cubin_path],
            capture_output=True, text=True, check=True,
        )
        if not allow_spills:
            assert "0 bytes spill stores, 0 bytes spill loads" in r.stderr, r.stderr
            assert not re.search(r"[1-9]\d* bytes spill", r.stderr), r.stderr
        return r.stderr


# ---------------------------------------------------------------------------
# 1. W4A8-INT8: dec4n_s8 exhaustive check + CPU parity + nvcc multi-arch
# ---------------------------------------------------------------------------

def _prmt_py(a: int, b: int, sel: int) -> int:
    """Bit-exact Python model of PTX prmt.b32 (default mode, bit 3 = sign ext)."""
    src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [
        (b >> (8 * i)) & 0xFF for i in range(4)
    ]
    out = 0
    for i in range(4):
        s = (sel >> (4 * i)) & 0xF
        byte = src[s & 7]
        if s & 8:
            byte = 0xFF if (byte & 0x80) else 0x00
        out |= byte << (8 * i)
    return out


def _dec4n_s8_py(v: int) -> int:
    sel = v & 0x7777
    pos = _prmt_py(0x03020100, 0x0C080604, sel)
    neg = _prmt_py(0xFDFEFF00, 0xF4F8FAFC, sel)
    msk = _prmt_py(v, (v << 4) & 0xFFFFFFFF, 0x9D8C)
    return ((pos & (~msk & 0xFFFFFFFF)) | (neg & msk)) & 0xFFFFFFFF


def test_dec4n_s8_exhaustive_all_65536_nibbles():
    e2m1_x2 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    for v in range(65536):
        got = _dec4n_s8_py(v)
        exp = 0
        for i in range(4):
            nib = (v >> (4 * i)) & 0xF
            exp |= (e2m1_x2[nib] & 0xFF) << (8 * i)
        assert got == exp, f"v={v:#06x} got={got:#010x} exp={exp:#010x}"


def test_w4s_i8_cpu_reference_parity():
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_mma,
        moe_w2_planes as P,
    )

    for ag in (32, 64):
        N, K, M = 256, 512, 37
        desc, bufs, ref = moe_w2_mma.op_case_w4_i8(
            K, N, M, seed=13 + ag, ag=ag, dev="cpu"
        )
        a_i8, a_s, plane, sc, _out = bufs
        assert a_i8.dtype == torch.int8
        assert int(desc[5]) == M

        # Reconstruct exact kernel math from packed plane + packed UE8M0 scales:
        # unpack_fp4_fragment_major -> dec4n_s8 (2 * e2m1 in int8) * (0.5 * ue8m0)
        nib = P.unpack_fp4_fragment_major(plane, N, K)
        e2m1_x2_lut = torch.tensor(
            [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
            dtype=torch.int8,
        )
        w_i8 = e2m1_x2_lut[nib.long()]  # exact int8 in [-12, +12]
        sc_unpacked = P.unpack_scales(sc, N, K)
        r_scale = 0.5 * torch.exp2(sc_unpacked.float() - 127.0)  # [N, K/32]

        # Simulate per-k32 int32 MMA + fmaf rescale
        acc = torch.zeros((M, N), dtype=torch.float32)
        for g in range(K // 32):
            a_blk = a_i8[:, 32 * g : 32 * (g + 1)].to(torch.int32)
            w_blk = w_i8[:, 32 * g : 32 * (g + 1)].to(torch.int32)
            p_i32 = a_blk @ w_blk.T  # exact s8 x s8 -> s32
            assert int(p_i32.abs().max()) <= 32 * 12 * 127
            acc += p_i32.float() * (a_s[:, g : g + 1] * r_scale[:, g].unsqueeze(0))

        rel_f32 = float((acc - ref).norm() / ref.norm())
        rel_bf16 = float((acc.to(torch.bfloat16).float() - ref).norm() / ref.norm())
        assert rel_f32 < 1e-6, f"ag={ag} f32 rel={rel_f32}"
        assert rel_bf16 < 3e-3, f"ag={ag} bf16 rel={rel_bf16}"


def test_nvcc_compile_w4s_i8_multi_arch_zero_spills():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        pytest.skip("nvcc not available")

    mma_src = _extract_module_str(os.path.join(UTILS_DIR, "moe_w2_mma.py"), "_SRC")
    w4_smem_src = _extract_module_str(
        os.path.join(UTILS_DIR, "moe_w2_mma.py"), "_SRC_W4_SMEM"
    )
    entry = _extract_module_str(
        os.path.join(UTILS_DIR, "moe_w2_mma.py"), "_ENTRY_W4_SMEM_I8"
    )

    cu = (
        mma_src
        + w4_smem_src
        + entry.format(
            threads=256, name="k_w4s_i8_k5120_a0", K=5120, NB=16, MT=128,
            WR=4, WT=2, S=3, SA64=0,
        )
        + entry.format(
            threads=256, name="k_w4s_i8_k2304_a1", K=2304, NB=16, MT=128,
            WR=4, WT=2, S=3, SA64=1,
        )
    )

    with tempfile.TemporaryDirectory() as td:
        cu_path = os.path.join(td, "w4s_i8.cu")
        with open(cu_path, "w") as f:
            f.write(cu)

        ptx_path = os.path.join(td, "sm86.ptx")
        subprocess.run(
            [nvcc, "-ptx", "-arch=sm_86", "--std=c++17", cu_path, "-o", ptx_path],
            capture_output=True, text=True, check=True,
        )
        ptx = open(ptx_path).read()
        for kname in ("k_w4s_i8_k5120_a0", "k_w4s_i8_k2304_a1"):
            m = re.search(rf"\.visible \.entry {kname}\b.*?\n\}}", ptx, flags=re.DOTALL)
            assert m is not None, f"missing entry {kname}"
            assert "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" in m.group(0)

        for arch in ("sm_86", "sm_90", "sm_100", "sm_120"):
            cubin = os.path.join(td, f"{arch}.cubin")
            rc = subprocess.run(
                [nvcc, "-cubin", f"-arch={arch}", "--std=c++17", "-Xptxas=-v",
                 cu_path, "-o", cubin],
                capture_output=True, text=True, check=True,
            )
            assert "0 bytes spill stores, 0 bytes spill loads" in rc.stderr, rc.stderr
            assert not re.search(r"[1-9]\d* bytes spill", rc.stderr), rc.stderr

    from vllm.model_executor.layers.quantization.utils import moe_w2_mma
    sb = moe_w2_mma.w4_smem_bytes(16, 128, 3)
    assert sb == 90624
    assert sb < 99 * 1024


# ---------------------------------------------------------------------------
# 2. MXFP8 W8A8-INT8 prefill GEMM: accuracy + Triton AOT on sm_86
# ---------------------------------------------------------------------------

def _sw_e4m3_to_f32_scaled(w_u8: torch.Tensor) -> torch.Tensor:
    """Exact bit-level replica of the SM86 software E4M3 -> FP16 shift path
    in emulation.py (produces e4m3_val * 2^-8, compensated by sc - 119)."""
    bi = w_u8.to(torch.int32)
    h = (((bi & 0x80) << 8) | ((bi & 0x7F) << 7)).to(torch.int16)
    return h.view(torch.float16).to(torch.float32)


def _mxfp8_w8a8_i8_cpu_ref(
    x: torch.Tensor,
    w_e4: torch.Tensor,
    ws_u8: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU reference matching _quant_act_k32_i8_kernel +
    _w8a8_i8_linear_prefill_kernel (HW_FP8=False, SM86 software decode)."""
    M, K = x.shape
    N = w_e4.shape[0]
    G = K // 32

    # 1. Per-32 symmetric INT8 activation quantization
    xb = x.float().view(M, G, 32)
    x_amax = xb.abs().amax(dim=-1).clamp_min(1e-10)
    x_sc = x_amax * (1.0 / 127.0)
    x_i8 = (xb / x_sc.unsqueeze(-1)).clamp(-127.0, 127.0).round().to(torch.int8)

    # 2. Software E4M3 decode + per-32 dynamic INT8 weight quantization
    wq = _sw_e4m3_to_f32_scaled(w_e4.view(torch.uint8)).view(N, G, 32)
    w_amax = wq.abs().amax(dim=-1).clamp_min(1e-12)
    sw_dyn = w_amax * (1.0 / 127.0)
    w_i8 = (wq / sw_dyn.unsqueeze(-1)).clamp(-127.0, 127.0).round().to(torch.int8)
    w_sc = sw_dyn * torch.exp2(ws_u8.to(torch.int32).float() - 119.0)

    # 3. Per-32 INT8->INT32 dot + FP32 scale fold
    acc = torch.zeros((M, N), dtype=torch.float32)
    for g in range(G):
        dot = x_i8[:, g, :].to(torch.int32) @ w_i8[:, g, :].to(torch.int32).T
        acc += dot.float() * (x_sc[:, g : g + 1] * w_sc[:, g].unsqueeze(0))
    y = acc.to(x.dtype)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y


def test_mxfp8_w8a8_i8_accuracy_and_sw_e4m3_exactness():
    # First verify bit-exactness of software E4M3 decode for ALL 254 finite bytes
    raw = torch.arange(256, dtype=torch.uint8)
    raw[0x7F] = 0
    raw[0xFF] = 0
    sw_vals = _sw_e4m3_to_f32_scaled(raw) * 256.0
    ref_vals = raw.view(torch.float8_e4m3fn).float()
    assert torch.equal(sw_vals, ref_vals)

    g = torch.Generator().manual_seed(123)
    for case_name, non_tight, zero_blocks, use_bias in [
        ("standard_mxfp8", False, False, False),
        ("non_tight_ue8m0_and_subnormals", True, False, True),
        ("sparse_zero_blocks_and_outliers", False, True, True),
    ]:
        M, N, K = 96, 256, 512
        x = (torch.randn(M, K, generator=g) * 1.5).to(torch.bfloat16)
        if zero_blocks:
            x[:, :64] = 0.0
            x[0, 64] = 25.0  # outlier channel

        w_fp32 = torch.randn(N, K, generator=g) * 0.25
        if zero_blocks:
            w_fp32[:16, :128] = 0.0
        wb = w_fp32.view(N, K // 32, 32)
        amax = wb.abs().amax(dim=-1)
        exp = torch.where(
            amax > 0,
            torch.ceil(torch.log2(amax / 448.0 + 1e-30)),
            torch.full_like(amax, -127.0),
        ).clamp(-127.0, 127.0)
        if non_tight:
            # Deliberately inflate half the UE8M0 exponents by +4 octaves to
            # exercise subnormal/small E4M3 mantissas.
            exp[:, ::2] = (exp[:, ::2] + 4.0).clamp(-127.0, 127.0)
        ws_u8 = (exp + 127.0).to(torch.uint8)
        w_e4 = (wb / torch.exp2(exp).unsqueeze(-1)).clamp(-448.0, 448.0).to(
            torch.float8_e4m3fn
        ).view(N, K)

        bias = (torch.randn(N, generator=g) * 0.1).to(torch.bfloat16) if use_bias else None

        # Exact BF16 reference (what dequant_mxfp8_to_bf16 + F.linear computes)
        w_deq = (
            w_e4.float().view(N, K // 32, 32)
            * torch.exp2(ws_u8.float() - 127.0).unsqueeze(-1)
        ).view(N, K).to(torch.bfloat16)
        ref = torch.nn.functional.linear(x, w_deq, bias)
        got = _mxfp8_w8a8_i8_cpu_ref(x, w_e4, ws_u8, bias)

        cos = float(
            torch.nn.functional.cosine_similarity(
                got.float().flatten(), ref.float().flatten(), dim=0
            )
        )
        rel = float((got.float() - ref.float()).norm() / ref.float().norm())
        assert cos > 0.9999, f"{case_name}: cosine similarity too low: {cos}"
        assert rel < 1.2e-2, f"{case_name}: rel error too high: {rel}"


def test_triton_aot_mxfp8_w8a8_i8_and_w4_desc_sm86():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.model_executor.kernels.linear.mxfp8 import emulation
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit

    q_fn = _real_triton_fn(emulation._quant_act_k32_i8_kernel)
    gemm_fn = _real_triton_fn(emulation._w8a8_i8_linear_prefill_kernel)

    tgt86 = GPUTarget("cuda", 86, 32)
    src_q = ASTSource(
        fn=q_fn,
        signature={
            "x_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32",
            "K": "i32", "sxm": "i32", "sqm": "i32", "ssm": "i32", "eps": "fp32",
        },
        constexprs={"GROUPS": 8},
    )
    cq = triton.compile(src_q, target=tgt86, options={"num_warps": 4})
    _ptxas_check(cq.asm["ptx"], "sm_86")

    for bm, nw in ((64, 4), (128, 8)):
        src_g = ASTSource(
            fn=gemm_fn,
            signature={
                "xq_ptr": "*i8", "xs_ptr": "*fp32", "w_ptr": "*u8",
                "ws_ptr": "*u8", "y_ptr": "*bf16",
                "M": "i32", "N": "i32", "K": "i32",
                "sxqm": "i32", "sxsm": "i32", "swn": "i32",
                "swsn": "i32", "sym": "i32",
            },
            constexprs={
                "HW_FP8": False, "BLOCK_M": bm, "BLOCK_N": 64, "BLOCK_K": 32,
            },
        )
        cg = triton.compile(src_g, target=tgt86, options={"num_warps": nw, "num_stages": 3})
        ptx = cg.asm["ptx"]
        assert "mma.sync.aligned.m16n8k32.row.col" in ptx
        assert ".s32.s8.s8.s32" in ptx
        _ptxas_check(ptx, "sm_86")

    # Also verify PAIR_W4=True compiles cleanly on sm_86/sm_90/sm_120
    for arch in (86, 90, 120):
        tgt = GPUTarget("cuda", arch, 32)
        src_d1 = ASTSource(
            fn=_real_triton_fn(moe_w2_cubit._desc_build_kernel_prefill4),
            signature={
                "eids_ptr": "*i32", "npost_ptr": "*i32", "slot_ptr": "*i32",
                "d_ptr": "*i64",
                "a1b": "i64", "as1b": "i64", "c13b": "i64",
                "a2b": "i64", "as2b": "i64", "c2b": "i64",
                "a1b_rm": "i64", "a2b_rm": "i64",
                "p13b": "i64", "s13b": "i64", "p2b": "i64", "s2b": "i64",
                "poolb": "i64",
                "p13s": "i64", "s13s": "i64", "p2s": "i64", "s2s": "i64",
                "slot_bytes": "i64", "w13_bytes": "i64",
                "a1_rb": "i64", "as1_rb": "i64", "c13_rb": "i64",
                "a2_rb": "i64", "as2_rb": "i64", "c2_rb": "i64",
                "n_experts": "i32", "pairs": "i32", "cap6": "i64", "mblock": "i32",
            },
            constexprs={"BLOCK": 256, "SUBS": 4, "PAIR_W4": True},
        )
        assert triton.compile(src_d1, target=tgt).asm["ptx"]

        src_d2 = ASTSource(
            fn=_real_triton_fn(moe_w2_cubit._desc_build_kernel_base_delta_prefill4),
            signature={
                "eids_ptr": "*i32", "npost_ptr": "*i32", "bslot_ptr": "*i32",
                "fslot_ptr": "*i32", "miss_ptr": "*i32", "d_ptr": "*i64",
                "a1b": "i64", "as1b": "i64", "c13b": "i64",
                "a2b": "i64", "as2b": "i64", "c2b": "i64",
                "a1b_rm": "i64", "a2b_rm": "i64",
                "bpoolb": "i64", "bslot_bytes": "i64",
                "off_s13": "i64", "off_c2": "i64", "off_s2": "i64",
                "fpoolb": "i64", "fslot_bytes": "i64",
                "off4_s13": "i64", "off4_c2": "i64", "off4_s2": "i64",
                "a1_rb": "i64", "as1_rb": "i64", "c13_rb": "i64",
                "a2_rb": "i64", "as2_rb": "i64", "c2_rb": "i64",
                "n_experts": "i32", "pairs": "i32", "cap6": "i64", "mblock": "i32",
            },
            constexprs={"BLOCK": 256, "SUBS": 8, "DOWN4": False, "PAIR_W4": True},
        )
        assert triton.compile(src_d2, target=tgt).asm["ptx"]


# ---------------------------------------------------------------------------
# 3. 3-GPU Pipelined Helper Prefill: EP ownership, partitioning, DynHelper lock
# ---------------------------------------------------------------------------

def test_helper_prefill_partition_ep_and_accumulation_equivalence():
    from vllm.model_executor.layers.quantization.utils import moe_w2_helper

    g = torch.Generator().manual_seed(99)
    E, T, K, H = 64, 128, 8, 32
    x = torch.randn(T, H, generator=g)
    # Random per-expert linear maps so we can verify exact MoE output sums
    W_exp = torch.randn(E, H, H, generator=g) * 0.1
    ids = torch.randint(0, E, (T, K), dtype=torch.int32, generator=g)
    w = torch.softmax(torch.randn(T, K, generator=g), dim=-1)

    def eval_routes(x_in, w_in, ids_in, emap=None):
        out = torch.zeros_like(x_in)
        for t in range(T):
            for k in range(K):
                e = int(ids_in[t, k])
                wt = float(w_in[t, k])
                if wt == 0.0 or e < 0 or e >= E:
                    continue
                if emap is not None and int(emap[e]) < 0:
                    continue
                out[t] += wt * (x_in[t] @ W_exp[e].T)
        return out

    y_global_ref = eval_routes(x, w, ids)

    # Simulate TP=2 SPLIT=ep (rank 0 owns even experts, rank 1 owns odd experts)
    # with ~30% of each rank's experts held on Helper GPU (GPU 0), plus some
    # opportunistic FP4-resident experts that must stay on main GPU.
    y_tp_sum = torch.zeros_like(x)
    for rank in (0, 1):
        ep_map = torch.tensor(
            [e if e % 2 == rank else -1 for e in range(E)], dtype=torch.int32
        )
        # Deliberately include a foreign expert bit in h_own to prove
        # partition_prefill_routes enforces EP ownership defensively!
        h_own = torch.zeros(E, dtype=torch.int32)
        for e in range(E):
            if e % 2 == rank and (e // 2) % 3 == 0:
                h_own[e] = 1
        h_own[1 - rank] = 1  # poisoned foreign expert bit

        fslot_row = torch.full((E,), -1, dtype=torch.int32)
        fslot_row[rank] = 0       # FP4-resident: must stay on main GPU even if h_own=1
        fslot_row[rank + 6] = 1   # FP4-resident: must stay on main GPU

        h_fb = torch.tensor([rank + 2], dtype=torch.int32)  # own non-helper fallback

        (main_w, main_ids, main_emap, helper_w, helper_ids,
         h_mask_e) = moe_w2_helper.partition_prefill_routes(
            h_own, h_fb, w, ids, E, ep_map=ep_map, fslot_row=fslot_row
        )

        # Invariant 1: foreign experts NEVER in h_mask_e and NEVER in helper_w
        assert not bool(h_mask_e[1 - rank])
        for e in range(E):
            if e % 2 != rank:
                assert not bool(h_mask_e[e])
                assert int(main_emap[e]) == -1
        # Invariant 2: FP4-resident experts stay on main GPU (excluded from h_mask_e)
        assert not bool(h_mask_e[rank])
        assert not bool(h_mask_e[rank + 6])
        assert int(main_emap[rank]) == rank
        # Invariant 3: exact route disjointness (main_w + helper_w == local_w)
        is_local = (ids % 2) == rank
        expected_local_w = torch.where(is_local, w, torch.zeros_like(w))
        assert torch.allclose(main_w + helper_w, expected_local_w, atol=0.0)
        assert bool(((main_w != 0) & (helper_w != 0)).sum() == 0)
        # Invariant 4: btier.ensure_resident filter drops ~30% helper experts
        ens_all = ids.view(-1)
        ens_ep = ens_all[(ens_all % 2) == rank]
        ens_main = ens_ep[~h_mask_e[ens_ep.long()]]
        assert ens_main.numel() < ens_ep.numel()
        assert bool((h_mask_e[ens_main.long()]).sum() == 0)
        # Invariant 5: main + helper output == exact rank local partial sum
        y_main = eval_routes(x, main_w, main_ids, emap=main_emap)
        y_helper = eval_routes(x, helper_w, helper_ids)
        y_rank_ref = eval_routes(x, expected_local_w, ids)
        assert torch.allclose(y_main + y_helper, y_rank_ref, atol=1e-5, rtol=1e-5)
        y_tp_sum += y_main + y_helper

    # After TP all-reduce across rank 0 and rank 1, matches full global MoE!
    assert torch.allclose(y_tp_sum, y_global_ref, atol=1e-5, rtol=1e-5)


def test_helper_prefill_scope_blocks_dynhelper_and_env_gate(monkeypatch):
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_cpu,
        moe_w2_helper,
    )

    # Env gating
    monkeypatch.setenv("VLLM_MOE_W2_HELPER_PREFILL", "auto")
    assert moe_w2_helper.prefill_enabled() is True
    monkeypatch.setenv("VLLM_MOE_W2_HELPER_PREFILL", "1")
    assert moe_w2_helper.prefill_enabled() is True
    monkeypatch.setenv("VLLM_MOE_W2_HELPER_PREFILL", "0")
    assert moe_w2_helper.prefill_enabled() is False

    # Construct minimal Helper stub to test prefill_scope + _DynHelper._pass guard
    h = object.__new__(moe_w2_helper.Helper)
    h._dyn_lock = threading.Lock()
    h._prefill_inflight = 0
    assert not h.prefill_in_flight()

    called = []

    class _MockDyn(moe_w2_cpu._DynHelper):
        def __init__(self, helper):
            self.h = helper
            self.np = np

        @property
        def bt(self):
            called.append("touched_bt")
            raise AssertionError("_DynHelper._pass must return early during prefill!")

    dyn = _MockDyn(h)
    with h.prefill_scope():
        assert h.prefill_in_flight()
        dyn._pass(0.9)  # must immediately return without touching bt/CUDA
        assert called == []
    assert not h.prefill_in_flight()


# ---------------------------------------------------------------------------
# 4. Adaptive Context-Lookup (Sparse Indexer): causal bypass + compact top-k
#    + adaptive batched_scores R=4
# ---------------------------------------------------------------------------

def test_short_context_causal_bypass_exact_parity():
    from vllm.model_executor.layers.sparse_attn_indexer import (
        _fill_causal_topk_prefill,
    )

    topk_tokens = 2048
    # Multi-request + chunked-prefill + empty-row + full-topk boundary case:
    #   req 0: cached prefix 10, query 5 tokens (row_lens 11..15, ks=0)
    #   req 1: fresh 4 tokens (row_lens 1..4, ks=15)
    #   req 2: empty padded row (row_len 0, ks=19, ke=19)
    #   req 3: exact topk boundary row (row_len = 2048, ks=19, ke=2067)
    ks_list = [0] * 5 + [15] * 4 + [19] + [19]
    ke_list = [11, 12, 13, 14, 15, 16, 17, 18, 19, 19, 19 + topk_tokens]
    ks = torch.tensor(ks_list, dtype=torch.int32)
    ke = torch.tensor(ke_list, dtype=torch.int32)
    out = torch.full((len(ks_list), topk_tokens), -999, dtype=torch.int32)

    _fill_causal_topk_prefill(ks, ke, out, topk_tokens)

    for r, (s, e) in enumerate(zip(ks_list, ke_list)):
        row_len = max(e - s, 0)
        got = out[r].tolist()
        exp = list(range(row_len)) + [-1] * (topk_tokens - row_len)
        assert got == exp, f"row {r} (ks={s}, ke={e}) mismatch"


def _pack_compact_key_cpu(
    scores: torch.Tensor, local_cols: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """CPU bit-exact mirror of sm86_candidate._pack_compact_key."""
    bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    bits = torch.where(bits == 0x80000000, torch.zeros_like(bits), bits)
    neg = (bits >> 31) != 0
    ordered = bits ^ torch.where(
        neg,
        torch.full_like(bits, 0xFFFFFFFF),
        torch.full_like(bits, 0x80000000),
    )
    ordered = torch.where(torch.isnan(scores), torch.full_like(ordered, 0xFFFFFFFF), ordered)
    idx_mask = (1 << 24) - 1
    tie = idx_mask - local_cols.to(torch.int64)
    key = (1 << 56) | (ordered << 24) | tie
    ok = (
        valid
        & (scores != -float("inf"))
        & (local_cols >= 0)
        & (local_cols <= idx_mask)
    )
    return torch.where(ok, key, torch.zeros_like(key))


def test_compact_candidate_topk_exact_equivalence():
    from vllm.v1.attention.ops.sm86_candidate import _compact_keys_to_topk

    g = torch.Generator().manual_seed(2026)
    M, NC, WIDTH, TOPK = 12, 64, 4096, 128
    # Ground-truth dense scores with deliberate ties (0.0 from ReLU, -0.0, exact
    # repeated positives, negative scores, and edge slot WIDTH - 1).
    dense_raw = torch.randn(M, WIDTH, generator=g, dtype=torch.float32)
    dense_raw[:, ::5] = 0.0
    dense_raw[:, ::11] = -0.0
    dense_raw[:, ::17] = 1.5
    dense_raw[:, WIDTH - 1] = 3.25  # edge slot value

    # Test both prefill (non-zero starts) and decode (start=0)
    for is_prefill in (True, False):
        starts = (
            torch.tensor([0, 0, 128, 128, 512, 512, 1024, 1024, 2048, 2048, 3000, 3500], dtype=torch.int64)
            if is_prefill
            else torch.zeros(M, dtype=torch.int64)
        )
        ends = torch.tensor(
            [40, 200, 128 + 300, 128 + 1000, 512 + 50, 512 + 1200,
             1024 + 2500, 1024 + 3072, 2048 + 2048, WIDTH, WIDTH, WIDTH],
            dtype=torch.int64,
        )
        # Build unique candidate block IDs per row (including -1 invalid slots
        # and an over-width block ID that clamps onto edge slot WIDTH - 1).
        cands = torch.full((M, NC), -1, dtype=torch.int64)
        for r in range(M):
            s = int(starts[r])
            e = int(ends[r])
            nblks = max(1, (e - s + 7) // 8)
            perm = torch.randperm(nblks, generator=g)[: min(NC - 1, nblks)]
            cands[r, : perm.numel()] = perm
            if r % 3 == 0:
                # Over-width block ID (clamps to WIDTH - 1 in upstream mask)
                cands[r, NC - 1] = (WIDTH - s) // 8 + 7

        # 1. Dense reference (matches _candidate_scores + top_k_per_row)
        dense_masked = torch.full((M, WIDTH), -float("inf"), dtype=torch.float32)
        for r in range(M):
            s = int(starts[r])
            e = int(ends[r])
            for ci in range(NC):
                blk = int(cands[r, ci])
                if blk < 0:
                    continue
                if s + blk * 8 >= WIDTH:
                    if WIDTH - 1 >= s and WIDTH - 1 < e:
                        dense_masked[r, WIDTH - 1] = dense_raw[r, WIDTH - 1]
                else:
                    for off in range(8):
                        col = s + blk * 8 + off
                        if col < e and col < WIDTH:
                            dense_masked[r, col] = dense_raw[r, col]
        ref_out = torch.full((M, TOPK), -1, dtype=torch.int32)
        for r in range(M):
            s = int(starts[r])
            e = min(int(ends[r]), WIDTH)
            # Exact deterministic reference: sort valid entries by
            # (score descending, local_idx ascending) with -0.0 == +0.0.
            row_scores = dense_masked[r, s:e]
            pairs = [
                (0.0 if float(v) == 0.0 else float(v), idx)
                for idx, v in enumerate(row_scores.tolist())
                if float(v) != -float("inf")
            ]
            pairs.sort(key=lambda item: (-item[0], item[1]))
            sel = [idx for _val, idx in pairs[:TOPK]]
            if sel:
                ref_out[r, : len(sel)] = torch.tensor(sel, dtype=torch.int32)

        # 2. Compact path (exact simulation of _candidate_scores_compact +
        #    _compact_keys_to_topk)
        compact_w = NC * 8 + 1
        c_scores = torch.full((M, compact_w), -float("inf"), dtype=torch.float32)
        c_lcols = torch.full((M, compact_w), -1, dtype=torch.int64)
        c_valid = torch.zeros((M, compact_w), dtype=torch.bool)
        for r in range(M):
            s = int(starts[r])
            e = int(ends[r])
            # Regular slots [0 .. NC*8 - 1]
            for ci in range(NC):
                blk = int(cands[r, ci])
                if blk < 0:
                    continue
                for off in range(8):
                    col = s + blk * 8 + off
                    if col < e and col < WIDTH - 1:
                        slot = ci * 8 + off
                        c_scores[r, slot] = dense_raw[r, col]
                        c_lcols[r, slot] = col - s
                        c_valid[r, slot] = True
            # Edge slot NC*8 (col == WIDTH - 1)
            last = WIDTH - 1
            keep_edge = False
            for ci in range(NC):
                blk = int(cands[r, ci])
                if blk >= 0 and (blk == (last - s) // 8 or s + blk * 8 >= WIDTH):
                    keep_edge = True
                    break
            if keep_edge and last >= s and last < e:
                c_scores[r, NC * 8] = dense_raw[r, last]
                c_lcols[r, NC * 8] = last - s
                c_valid[r, NC * 8] = True

        keys = _pack_compact_key_cpu(c_scores, c_lcols, c_valid)
        got_out = torch.full((M, TOPK), -999, dtype=torch.int32)
        _compact_keys_to_topk(keys, got_out, TOPK)

        assert torch.equal(got_out, ref_out), (
            f"is_prefill={is_prefill}: compact topk mismatch vs dense reference!"
        )


def test_triton_aot_sparse_indexer_kernels_sm86():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.model_executor.layers import sparse_attn_indexer
    from vllm.v1.attention.ops import sm86_batched_index, sm86_candidate

    tgt86 = GPUTarget("cuda", 86, 32)

    # 1. Adaptive tile_rows policy + batched_scores R=2 (4w) and R=4 (8w) zero spills
    assert sm86_batched_index.select_tile_rows(128, 8192) == 2
    assert sm86_batched_index.select_tile_rows(256, 4096) == 2
    assert sm86_batched_index.select_tile_rows(256, 8192) == 4
    assert sm86_batched_index.select_tile_rows(1024, 32768) == 4

    bs_fn = _real_triton_fn(sm86_batched_index.batched_scores)
    for R, nw in ((2, 4), (4, 8)):
        src = ASTSource(
            fn=bs_fn,
            signature={
                "Q": "*u8", "K": "*u8", "S": "*fp32", "W": "*fp32",
                "KS": "*i32", "KE": "*i32", "OUT": "*fp32", "M": "i32", "N": "i32",
            },
            constexprs={
                "SQ0": 4096, "SQ1": 128, "SK": 128, "SW": 32, "SS": 1,
                "SSTART": 1, "SEND": 1, "R": R, "H": 32, "D": 128, "TILE": 64,
            },
        )
        c = triton.compile(src, target=tgt86, options={"num_warps": nw})
        _ptxas_check(c.asm["ptx"], "sm_86")

    # 2. _fill_causal_topk_prefill_kernel on sm_86
    causal_fn = _real_triton_fn(sparse_attn_indexer._fill_causal_topk_prefill_kernel)
    src_c = ASTSource(
        fn=causal_fn,
        signature={
            "ks_ptr": "*i32", "ke_ptr": "*i32", "out_ptr": "*i32",
            "out_stride0": "i32", "out_stride1": "i32",
            "num_rows": "i32", "topk_tokens": "i32",
        },
        constexprs={"BLOCK": 256},
    )
    cc = triton.compile(src_c, target=tgt86, options={"num_warps": 4})
    _ptxas_check(cc.asm["ptx"], "sm_86")

    # 3. _candidate_scores_compact (prefill PAGE=0 and decode PAGE=64) on sm_86
    comp_fn = _real_triton_fn(sm86_candidate._candidate_scores_compact)
    for page, draft in ((0, 1), (64, 6)):
        src_k = ASTSource(
            fn=comp_fn,
            signature={
                "Q": "*u8", "K": "*u8", "S": "*fp32", "W": "*fp32",
                "KS": "*i32", "KE": "*i32", "C": "*i32", "TABLE": "*i32",
                "KEYS": "*i64", "WIDTH": "i32", "NPAGES": "i32",
            },
            constexprs={
                "DRAFT": draft, "PAGE": page,
                "SQB": 4096 * draft, "SQJ": 4096, "SQH": 128,
                "SK": 128 if page == 0 else page * 132,
                "SS": 1, "SW": 32, "SSTART": 1, "SENDB": draft, "SENDJ": 1,
                "SCR": 2048, "SCC": 1, "STB": 4096, "STC": 1,
                "TABLE_WIDTH": 4096, "NC": 2048, "TILE": 64,
            },
        )
        ck = triton.compile(src_k, target=tgt86, options={"num_warps": 4, "num_stages": 1})
        _ptxas_check(ck.asm["ptx"], "sm_86")
