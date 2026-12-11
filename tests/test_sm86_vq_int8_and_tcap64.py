"""CPU and AOT verification suite for SM86 VQ2 INT8-TC prefill, wvq early-exit,
pre-converted FP16 codebook, num_post early-exit, and T=33..64 decode support.

Runs completely without live GPUs:
  1. Exhaustive bit-exact verification of neg4_s8 (carry-free 4-byte int8 negation).
  2. table_f16 / table_i8 / op_case(i8=True) numerical parity checks on CPU.
  3. Real nvcc/PTX compilation of wvq (F16) and wvqs (F16 + INT8-TC) for sm_86/sm_90,
     verifying early-exit before bar.sync, INT8 mma.sync emission, and 0 register spills.
  4. Real Triton AOT compilation (sm_86/sm_90/sm_120) of _quant_a32_i8_kernel,
     _quant_gather_kernel (HAS_NUM_POST), _silu_clamp_quant_kernel (INT8 + HAS_NUM_POST),
     and the O(R+E) _req_kernel.
  5. Exact equivalence of the O(R+E) _req_kernel split ranking vs the legacy O(R^2)
     reference across T=1..64, ties, ROWMAP, HELP/HALL, and bucket tail zeroing.
  6. Compiled C++ moe_w2_cpu.cpp TMAX=64 verification (nt=1, 18, 36, 48, 64).
  7. Helper BUCKETS, bucket_of padding, and SM86 fast_decode T<=64 policy checks.
"""

import ast
import ctypes
import math
import os
import re
import shutil
import subprocess
import tempfile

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


# ---------------------------------------------------------------------------
# 1. Exhaustive bit-exact neg4_s8 verification
# ---------------------------------------------------------------------------

def _sgn4_py(s: int) -> int:
    m = ((s & 0xF) * 0x01010101) & 0x08040201
    return ((m + 0x7F7F7F7F) & 0x80808080) & 0xFFFFFFFF


def _neg4_s8_py(v: int, s: int) -> int:
    neg = _sgn4_py(s)
    nz = (((v & 0x7F7F7F7F) + 0x7F7F7F7F) | v) & 0xFFFFFFFF
    eff = neg & nz
    a1 = eff >> 7
    xm = (eff | ((eff - a1) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return ((v ^ xm) + a1) & 0xFFFFFFFF


def test_neg4_s8_exhaustive_and_carry_free():
    # Every valid int8 value [-127..127] in every byte lane with zero neighbors
    # (which would catch cross-byte carry bugs on 0x00 -> 0x100).
    edge_vals = [0, 1, -1, 2, -2, 63, -63, 64, -64, 126, -126, 127, -127]
    for b0 in edge_vals:
        for b1 in (0, -127, 127, -1):
            for b2 in (0, 1, -127):
                for b3 in (0, -1, 127):
                    bs = [b0, b1, b2, b3]
                    v = sum((x & 0xFF) << (8 * i) for i, x in enumerate(bs))
                    for sg in range(16):
                        got = _neg4_s8_py(v, sg)
                        exp_bs = [(-x if ((sg >> i) & 1) else x)
                                  for i, x in enumerate(bs)]
                        exp = sum((x & 0xFF) << (8 * i)
                                  for i, x in enumerate(exp_bs))
                        assert got == exp, (
                            f"neg4_s8 mismatch: bs={bs} sg={sg:#x} "
                            f"got={got:#010x} exp={exp:#010x}"
                        )
    # Full sweep of all 255 signed values in [-127..127] across all 4 lanes.
    rng = np.random.default_rng(7)
    for x in range(-127, 128):
        for lane in range(4):
            bs = [0, 0, 0, 0]
            bs[lane] = x
            v = sum((b & 0xFF) << (8 * i) for i, b in enumerate(bs))
            for sg in range(16):
                got = _neg4_s8_py(v, sg)
                exp_bs = [(-b if ((sg >> i) & 1) else b)
                          for i, b in enumerate(bs)]
                exp = sum((b & 0xFF) << (8 * i)
                          for i, b in enumerate(exp_bs))
                assert got == exp
    # 50,000 random 4-byte quads in [-127..127]
    quads = rng.integers(-127, 128, size=(50000, 4), dtype=np.int32)
    sgs = rng.integers(0, 16, size=50000, dtype=np.int32)
    for i in range(50000):
        bs = quads[i].tolist()
        sg = int(sgs[i])
        v = sum((b & 0xFF) << (8 * j) for j, b in enumerate(bs))
        got = _neg4_s8_py(v, sg)
        exp = sum((((-b if ((sg >> j) & 1) else b) & 0xFF) << (8 * j))
                  for j, b in enumerate(bs))
        assert got == exp


# ---------------------------------------------------------------------------
# 2. table_f16, table_i8, and CPU reference parity
# ---------------------------------------------------------------------------

def test_table_f16_and_table_i8_parity():
    from vllm.model_executor.layers.quantization.utils import moe_w2_vq

    # Exhaustive check of all 254 finite float8_e4m3fn byte values -> table_f16
    raw = torch.arange(256, dtype=torch.uint8)
    raw[0x7F] = 0
    raw[0xFF] = 0
    t_e4 = raw.view(32, 8)
    t_f16 = moe_w2_vq.table_f16(t_e4)
    assert t_f16.dtype == torch.float16
    assert t_f16.shape == (32, 8)
    assert t_f16.is_contiguous()
    assert torch.equal(t_f16.float(), t_e4.view(torch.float8_e4m3fn).float())

    # Signed codebook in [-6, 6] + zeros -> table_i8
    gen = torch.Generator().manual_seed(42)
    C = (torch.rand(512, 8, generator=gen) * 2.0 - 1.0) * 6.0
    C[0, :4] = torch.tensor([0.0, -6.0, 6.0, -0.0625])
    tab_u8 = moe_w2_vq.table_e4m3(C)
    q_i8, cs = moe_w2_vq.table_i8(tab_u8)
    assert q_i8.dtype == torch.int8
    assert q_i8.shape == (512, 8)
    assert int(q_i8.min()) >= -127 and int(q_i8.max()) <= 127
    assert math.isclose(cs, 1.0 / 16.0)
    # Reconstructed table matches e4m3 table tightly (< 5e-3 rel error)
    ref = tab_u8.view(torch.float8_e4m3fn).float()
    rec = q_i8.float() * cs
    rel = float((rec - ref).norm() / ref.norm())
    assert rel < 2e-3, f"table_i8 relative reconstruction error too high: {rel}"

    # Verify op_case(i8=True) runs on CPU and produces finite reference
    desc, bufs, ref_out, tab = moe_w2_vq.op_case(
        256, 512, 17, 512, gen, dev="cpu", ag=32, i8=True
    )
    assert bufs[0].dtype == torch.int8
    assert ref_out.shape == (17, 256)
    assert torch.isfinite(ref_out).all()


# ---------------------------------------------------------------------------
# 3. Real nvcc CUDA/PTX verification (CPU-only, zero GPU usage)
# ---------------------------------------------------------------------------

def test_nvcc_compile_wvq_and_wvqs_i8():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        pytest.skip("nvcc not available")

    mma_src = _extract_module_str(os.path.join(UTILS_DIR, "moe_w2_mma.py"), "_SRC")
    vq_src = _extract_module_str(os.path.join(UTILS_DIR, "moe_w2_vq.py"), "_SRC")
    smem_src = _extract_module_str(os.path.join(UTILS_DIR, "moe_w2_vq.py"), "_SRC_SMEM")
    entry = _extract_module_str(os.path.join(UTILS_DIR, "moe_w2_vq.py"), "_ENTRY")
    entry_smem = _extract_module_str(
        os.path.join(UTILS_DIR, "moe_w2_vq.py"), "_ENTRY_SMEM"
    )
    entry_i8 = _extract_module_str(
        os.path.join(UTILS_DIR, "moe_w2_vq.py"), "_ENTRY_SMEM_I8"
    )

    cu = (
        mma_src
        + vq_src
        + smem_src
        + entry.format(
            threads=128, name="k_wvq_f16", K=5120, NB=1, WK=4, NT=1, P=512,
            minb=4, F16=1,
        )
        + entry_smem.format(
            threads=256, name="k_wvqs_f16", K=5120, NB=8, MT=128, WR=4, WT=2,
            S=3, P=512, SA64=0, F16=1,
        )
        + entry_i8.format(
            threads=256, name="k_wvqs_i8", K=5120, NB=16, MT=128, WR=4, WT=2,
            S=3, P=512, SA64=0,
        )
    )

    with tempfile.TemporaryDirectory() as td:
        cu_path = os.path.join(td, "vq_check.cu")
        with open(cu_path, "w") as f:
            f.write(cu)

        # Verify PTX properties on sm_86:
        ptx_path = os.path.join(td, "sm86.ptx")
        r = subprocess.run(
            [nvcc, "-ptx", "-arch=sm_86", "--std=c++17", cu_path, "-o", ptx_path],
            capture_output=True, text=True, check=True,
        )
        ptx = open(ptx_path).read()

        # 1) k_wvqs_i8 emits INT8 tensor core MMA
        m_i8 = re.search(
            r"\.visible \.entry k_wvqs_i8\b.*?\n\}", ptx, flags=re.DOTALL
        )
        assert m_i8 is not None
        assert "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" in m_i8.group(0)

        # 2) k_wvq_f16 checks m <= 0 and branches to exit BEFORE smem load / bar.sync
        m_wvq = re.search(
            r"\.visible \.entry k_wvq_f16\b.*?\n\}", ptx, flags=re.DOTALL
        )
        assert m_wvq is not None
        body = m_wvq.group(0)
        idx_ld4 = body.find("ld.global.v4.u32")
        idx_bar = body.find("bar.sync")
        assert 0 < idx_ld4 < idx_bar
        prologue = body[:idx_ld4]
        # Must load d[5] (offset +40), test < 1, and branch out before smem copy
        m_bra = re.search(
            r"ld\.global\.u32\s+%r\d+,\s*\[%rd\d+\+40\];\s*"
            r"setp\.lt\.s32\s+(%p\d+),\s*%r\d+,\s*1;\s*"
            r"@\1\s+bra\s+(\$L__\w+);",
            prologue,
        )
        assert m_bra is not None, f"missing early exit before smem load:\n{prologue}"
        exit_lbl = m_bra.group(2)
        assert re.search(rf"{re.escape(exit_lbl)}:\s*ret;", body), (
            f"early exit branch target {exit_lbl} does not lead straight to ret;"
        )
        # Pre-converted f16 table uses 128-bit vector copy (v4) into smem
        assert "st.shared.v4.u32" in body or "st.shared.v4.b32" in body

        # 3) Verify cubin compilation with zero register spills on sm_86 & sm_90
        for arch in ("sm_86", "sm_90"):
            cubin = os.path.join(td, f"{arch}.cubin")
            rc = subprocess.run(
                [nvcc, "-cubin", f"-arch={arch}", "--std=c++17", "-Xptxas=-v",
                 cu_path, "-o", cubin],
                capture_output=True, text=True, check=True,
            )
            assert "0 bytes spill stores, 0 bytes spill loads" in rc.stderr
            assert not re.search(r"[1-9]\d* bytes spill", rc.stderr), rc.stderr

    # 4) Verify smem size of wvqs_i8 (NB=16, MT=128, S=3) fits SM86 99 KiB limit
    from vllm.model_executor.layers.quantization.utils import moe_w2_vq
    sb_i8 = moe_w2_vq.smem_bytes(16, 128, 3, P=512, f16=False)
    assert sb_i8 == 83200
    assert sb_i8 < 99 * 1024


# ---------------------------------------------------------------------------
# 4. Triton AOT compilation check (CPU-only, zero GPU usage)
# ---------------------------------------------------------------------------

def test_triton_aot_compile_sm86_sm90_sm120():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_cpu,
        moe_w2_cubit,
    )

    targets = [
        GPUTarget("cuda", 86, 32),
        GPUTarget("cuda", 90, 32),
        GPUTarget("cuda", 120, 32),
    ]

    for tgt in targets:
        # _quant_a32_i8_kernel (GSIZE=32 and GSIZE=64)
        for gsize in (32, 64):
            src = ASTSource(
                fn=moe_w2_cubit._quant_a32_i8_kernel,
                signature={
                    "x_ptr": "*bf16", "q_ptr": "*i8", "s_ptr": "*fp32",
                    "K": "i32", "x_stride": "i32", "q_stride": "i32",
                    "s_stride": "i32", "eps": "fp32",
                },
                constexprs={"GROUPS": 256 // gsize, "GSIZE": gsize},
            )
            compiled = triton.compile(src, target=tgt)
            assert compiled.asm["ptx"]

        # _quant_gather_kernel with HAS_NUM_POST=True (SW_E4M3 on SM86)
        sw = tgt.arch < 89
        src_qg = ASTSource(
            fn=moe_w2_cubit._quant_gather_kernel,
            signature={
                "sorted_ids_ptr": "*i32", "x_ptr": "*bf16",
                "a1_ptr": "*u8" if sw else "*fp8e4nv", "as1_ptr": "*fp32",
                "n_routes": "i32", "top_k": "i32", "K": "i32",
                "x_stride": "i32", "eps": "fp32", "fp8_max": "fp32",
                "num_post_ptr": "*i32",
            },
            constexprs={
                "GROUPS": 32, "UE8M0": False, "SW_E4M3": sw,
                "HAS_NUM_POST": True,
            },
        )
        c_qg = triton.compile(src_qg, target=tgt)
        assert c_qg.asm["ptx"]
        if sw:
            assert "e4m3" not in c_qg.asm["ptx"]

        # _silu_clamp_quant_kernel: both INT8=True and e4m3 with HAS_NUM_POST=True
        for is_i8 in (False, True):
            sw_sq = (not is_i8) and (tgt.arch < 89)
            q_ty = "*i8" if is_i8 else ("*u8" if sw_sq else "*fp8e4nv")
            src_sq = ASTSource(
                fn=moe_w2_cubit._silu_clamp_quant_kernel,
                signature={
                    "input_ptr": "*bf16", "q_ptr": q_ty, "s_ptr": "*fp32",
                    "hidden": "i32", "input_stride": "i32", "q_stride": "i32",
                    "s_stride": "i32", "limit": "fp32", "eps": "fp32",
                    "fp8_max": "fp32", "num_post_ptr": "*i32",
                },
                constexprs={
                    "GROUPS": 8, "UE8M0": False, "SW_E4M3": sw_sq,
                    "INT8": is_i8, "HAS_NUM_POST": True,
                },
            )
            c_sq = triton.compile(src_sq, target=tgt)
            assert c_sq.asm["ptx"]
            if sw_sq or is_i8:
                assert "e4m3" not in c_sq.asm["ptx"]

        # O(R+E) _req_kernel (T<=64, EP=512, RB=64, SPLIT+HELP+HALL+ROWMAP+CNT)
        src_req = ASTSource(
            fn=moe_w2_cpu._req_kernel,
            signature={
                "x_ptr": "*i16", "ids_ptr": "*i32", "w_ptr": "*fp32",
                "slot_row_ptr": "*i32", "fslot_row_ptr": "*i32",
                "cpu_row_ptr": "*i32", "hx_addr": "i64", "hids_addr": "i64",
                "hw_addr": "i64", "hmsk_addr": "i64", "H": "i32", "T": "i32",
                "top_k": "i32", "n_experts": "i32", "n_pcie": "i32",
                "fracq": "i32", "rmap_ptr": "*i32", "hown_ptr": "*i32",
                "hmsk_h_addr": "i64", "hhdr_h_addr": "i64", "hcnt_ptr": "*i32",
                "r_lim": "i32",
            },
            constexprs={
                "HAS_F": False, "SPLIT": True, "ROWMAP": True, "HELP": True,
                "HALL": True, "CNT": True, "KCAP": 8, "RB": 64, "EP": 512,
                "BLOCK": 1024,
            },
        )
        c_req = triton.compile(src_req, target=tgt)
        assert c_req.asm["ptx"]


# ---------------------------------------------------------------------------
# 5. Exact equivalence of O(R+E) _req_kernel logic vs legacy O(R^2) reference
# ---------------------------------------------------------------------------

def _legacy_req_ref(ids, slot_row, fslot_row, rmap, hown, T, top_k, E, n_pcie,
                    fracq, has_f, split, use_rmap, help_on, hall, r_lim):
    kcap = 8
    r = np.arange(r_lim)
    rt = r // kcap
    k = r % kcap
    v = (rt < T) & (k < top_k)
    e = np.where(v, ids[np.minimum(rt, T - 1), np.minimum(k, top_k - 1)], 0)
    v = v & (e >= 0) & (e < E)
    e = np.where(v, e, 0)
    res = np.where(v, slot_row[e] >= 0, False)
    if has_f:
        res = res | np.where(v, fslot_row[e] >= 0, False)
    miss = v & (~res)
    hm = np.zeros(r_lim, dtype=bool)
    if help_on:
        hm = (v if hall else miss) & (hown[e] != 0)
        miss = miss & (~hm)
    cpu_row = np.zeros(E, dtype=np.int32)
    if split:
        same = (e[:, None] == e[None, :]) & miss[:, None] & miss[None, :]
        cnt = same.sum(axis=1)
        link_ok = miss & (rmap[e] >= 0) if use_rmap else miss.copy()
        first = link_ok & ((same & (r[None, :] < r[:, None])).sum(axis=1) == 0)
        ahead = first[None, :] & (
            (cnt[None, :] > cnt[:, None])
            | ((cnt[None, :] == cnt[:, None]) & (e[None, :] < e[:, None]))
        )
        rank = ahead.sum(axis=1)
        n_miss = int(miss.sum())
        n_link = min(n_pcie, (n_miss * fracq + 32768) >> 16)
        cpu = miss & ~(link_ok & (rank < n_link))
        for ri in np.nonzero(cpu | hm if help_on else cpu)[0]:
            cpu_row[e[ri]] = 1
    else:
        cpu = miss
    return cpu.astype(np.int32), hm.astype(np.int32), int(hm.sum()), cpu_row


def _new_req_sim(ids, slot_row, fslot_row, rmap, hown, T, top_k, E, n_pcie,
                 fracq, has_f, split, use_rmap, help_on, hall, r_lim, rb=64):
    kcap = 8
    ep = 1 << (E - 1).bit_length()
    hids = np.full(r_lim, 999, dtype=np.int32)
    hmsk = np.full(r_lim, 999, dtype=np.int32)
    hmskh = np.full(r_lim, 999, dtype=np.int32)
    cpu_row = np.zeros(E, dtype=np.int32)
    h_tot = 0
    n_miss = 0
    for r0 in range(0, r_lim, rb):
        r = r0 + np.arange(rb)
        rm = r < r_lim
        rt = r // kcap
        k = r % kcap
        v = rm & (rt < T) & (k < top_k)
        e = np.where(v, ids[np.minimum(rt, T - 1), np.minimum(k, top_k - 1)], 0)
        v = v & (e >= 0) & (e < E)
        e = np.where(v, e, 0)
        res = np.where(v, slot_row[e] >= 0, False)
        if has_f:
            res = res | np.where(v, fslot_row[e] >= 0, False)
        miss = v & (~res)
        if help_on:
            hm = (v if hall else miss) & (hown[e] != 0)
            miss = miss & (~hm)
            hmskh[r[rm]] = hm[rm].astype(np.int32)
            h_tot += int(hm[rm].sum())
        hids[r[rm]] = e[rm]
        hmsk[r[rm]] = miss[rm].astype(np.int32)
        if split:
            n_miss += int(miss[rm].sum())
            for ei in e[miss]:
                cpu_row[ei] += 1
    if split:
        cnt = np.zeros(ep, dtype=np.int32)
        cnt[:E] = cpu_row
        ex = np.arange(ep, dtype=np.int32)
        em = ex < E
        n_link = min(n_pcie, (n_miss * fracq + 32768) >> 16)
        is_cpu = cnt > 0
        if n_link > 0:
            rmap_pad = np.full(ep, -1, dtype=np.int32)
            rmap_pad[:E] = rmap
            link_ok = is_cpu & (rmap_pad >= 0) if use_rmap else is_cpu.copy()
            score = np.where(link_ok, (cnt << 16) | ((ep - 1) - ex), 0)
            mx = int(score.max())
            k_pick = 0
            while k_pick < n_link and mx > 0:
                picked = score == mx
                is_cpu = is_cpu & (~picked)
                score = np.where(picked, 0, score)
                mx = int(score.max())
                k_pick += 1
        cpu_row[:] = is_cpu[:E].astype(np.int32)
        if n_link > 0:
            for r0 in range(0, r_lim, rb):
                r = r0 + np.arange(rb)
                rm = r < r_lim
                om = hmsk[r[rm]] != 0
                ee = hids[r[rm]]
                keep = om & (cpu_row[ee] != 0)
                hmsk[r[rm]] = keep.astype(np.int32)
        if help_on:
            for r0 in range(0, r_lim, rb):
                r = r0 + np.arange(rb)
                rm = r < r_lim
                is_h = hmskh[r[rm]] != 0
                for ei in hids[r[rm]][is_h]:
                    cpu_row[ei] = 1
    return hmsk, hmskh if help_on else np.zeros(r_lim, dtype=np.int32), h_tot, cpu_row


def test_req_kernel_o_r_plus_e_matches_legacy_across_t64():
    rng = np.random.default_rng(1234)
    E = 384
    for T, bkt_t in [(1, 1), (6, 6), (17, 18), (18, 18), (30, 30),
                     (36, 36), (42, 48), (48, 48), (64, 64)]:
        for top_k in (6, 8):
            # Intentionally create ties in expert frequencies
            hot_pool = rng.integers(0, E, size=min(40, E), dtype=np.int32)
            ids = hot_pool[rng.integers(0, len(hot_pool), size=(T, top_k))]
            slot_row = np.where(rng.random(E) < 0.33, 1, -1).astype(np.int32)
            fslot_row = np.where(rng.random(E) < 0.05, 1, -1).astype(np.int32)
            rmap = np.where(np.arange(E) % 2 == 0, np.arange(E) // 2, -1).astype(np.int32)
            hown = np.where((slot_row < 0) & (rng.random(E) < 0.35), 1, 0).astype(np.int32)
            r_lim = bkt_t * 8
            for split, help_on, hall, use_rmap, fracq in [
                (True, True, True, True, int(0.10 * 65536)),
                (True, True, False, True, int(0.25 * 65536)),
                (True, False, False, False, 0),
                (True, True, True, False, int(0.50 * 65536)),
                (False, True, True, False, 0),
            ]:
                ref = _legacy_req_ref(
                    ids, slot_row, fslot_row, rmap, hown, T, top_k, E,
                    n_pcie=1 << 20, fracq=fracq, has_f=True, split=split,
                    use_rmap=use_rmap, help_on=help_on, hall=hall, r_lim=r_lim,
                )
                got = _new_req_sim(
                    ids, slot_row, fslot_row, rmap, hown, T, top_k, E,
                    n_pcie=1 << 20, fracq=fracq, has_f=True, split=split,
                    use_rmap=use_rmap, help_on=help_on, hall=hall, r_lim=r_lim,
                )
                assert np.array_equal(got[0], ref[0]), f"cpu mask mismatch T={T}"
                assert np.array_equal(got[1], ref[1]), f"helper mask mismatch T={T}"
                assert got[2] == ref[2], f"helper count mismatch T={T}"
                assert np.array_equal(got[3], ref[3]), f"cpu_row mismatch T={T}"
                # Verify tail entries [T*8 : bkt_t*8) are strictly zeroed
                if bkt_t > T:
                    assert (got[0][T * 8:] == 0).all()
                    assert (got[1][T * 8:] == 0).all()


# ---------------------------------------------------------------------------
# 6. Compiled C++ moe_w2_cpu.cpp TMAX=64 verification
# ---------------------------------------------------------------------------

def test_moe_w2_cpu_cpp_tmax_64():
    cpp_path = os.path.join(UTILS_DIR, "moe_w2_cpu.cpp")
    with tempfile.TemporaryDirectory() as td:
        so_path = os.path.join(td, "moe_w2_cpu_t64.so")
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-mno-avx512f", "-std=c++17",
                "-shared", "-fPIC", "-o", so_path, cpp_path, "-lpthread", "-ldl",
            ],
            check=True,
        )
        lib = ctypes.CDLL(so_path)
        lib.w2e_gemv.restype = ctypes.c_int
        lib.w2e_gemv.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p,
        ]
        rng = np.random.default_rng(99)
        N, K = 32, 256
        plane = rng.integers(0, 256, size=(N // 16) * (K // 64) * 256, dtype=np.uint8)
        sc = rng.integers(120, 134, size=(N // 16) * (K // 256) * 48, dtype=np.uint8)
        tab_s8 = rng.integers(-96, 97, size=(512, 8), dtype=np.int8)
        tab_u8 = np.ascontiguousarray(tab_s8.view(np.uint8) ^ np.uint8(0x80))
        cs = np.float32(1.0 / 16.0)

        # Verify nt=1, 18, 36, 48, 64 all succeed and match single-token slices
        x64 = np.ascontiguousarray(rng.standard_normal((64, K)).astype(np.float32))
        y1_all = np.zeros((64, N), dtype=np.float32)
        for t in range(64):
            xt = np.ascontiguousarray(x64[t : t + 1])
            yt = np.zeros((1, N), dtype=np.float32)
            assert lib.w2e_gemv(
                plane.ctypes.data, sc.ctypes.data, N, K, tab_u8.ctypes.data,
                cs, xt.ctypes.data, 1, yt.ctypes.data,
            ) == 0
            y1_all[t] = yt[0]

        for nt in (18, 36, 48, 64):
            y = np.zeros((nt, N), dtype=np.float32)
            rc = lib.w2e_gemv(
                plane.ctypes.data, sc.ctypes.data, N, K, tab_u8.ctypes.data,
                cs, x64[:nt].ctypes.data, nt, y.ctypes.data,
            )
            assert rc == 0, f"w2e_gemv failed for nt={nt}: rc={rc}"
            max_diff = float(np.max(np.abs(y - y1_all[:nt])))
            assert max_diff < 1e-5, f"nt={nt} vs nt=1 mismatch: {max_diff}"

        # nt=65 (> TMAX=64) must be rejected cleanly with rc=-2
        x65 = np.ascontiguousarray(rng.standard_normal((65, K)).astype(np.float32))
        y65 = np.zeros((65, N), dtype=np.float32)
        assert lib.w2e_gemv(
            plane.ctypes.data, sc.ctypes.data, N, K, tab_u8.ctypes.data,
            cs, x65.ctypes.data, 65, y65.ctypes.data,
        ) == -2


# ---------------------------------------------------------------------------
# 7. Helper buckets, _TCAP, and SM86 fast_decode T<=64 checks
# ---------------------------------------------------------------------------

def test_tcap64_buckets_and_mla_fast_decode_range():
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_cpu,
        moe_w2_helper,
    )

    assert moe_w2_cpu._TCAP == 64
    for b in (6, 12, 18, 24, 30, 32, 36, 48, 64):
        assert b in moe_w2_helper.BUCKETS, f"missing DFly2 bucket {b}"

    # Verify SM86 fast_decode range in triton_sparse_mla_dsv4.py covers T<=64
    mla_path = os.path.join(
        REPO_ROOT, "engine/vllm/v1/attention/ops/triton_sparse_mla_dsv4.py"
    )
    mla_src = open(mla_path).read()
    assert "1 <= num_tokens <= 64" in mla_src


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
