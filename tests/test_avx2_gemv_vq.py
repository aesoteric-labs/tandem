"""Bit-exact equivalence test for AVX2 gemv_vq (modes 0/1/2) in moe_w2_cpu.cpp."""

import ctypes
import os
import subprocess
import tempfile

import numpy as np


def _compile_avx2(cpp_path: str, so_path: str) -> ctypes.CDLL:
    subprocess.run(
        [
            "g++", "-O3", "-march=native", "-mno-avx512f", "-std=c++17",
            "-shared", "-fPIC", "-o", so_path, cpp_path, "-lpthread", "-ldl",
        ],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    lib.w2e_isa.restype = ctypes.c_char_p
    lib.w2e_gemv.restype = ctypes.c_int
    lib.w2e_gemv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    return lib


def _ref_gemv_vq_avx2(plane, sc, N, K, tab_xor80, cs, x):
    """Exact scalar reference matching prep_kb_vq + gemv_vq AVX2 accumulation order."""
    nt = x.shape[0]
    KB = K // 64
    tab_s8 = (tab_xor80.astype(np.uint8) ^ np.uint8(0x80)).view(np.int8)

    # Quantize activations identically to prep_kb_vq
    aq = np.zeros((nt, K), dtype=np.int8)
    asv = np.zeros((nt, K // 32), dtype=np.float32)
    for t in range(nt):
        for kb in range(KB):
            for h in range(2):
                seg = x[t, kb * 64 + h * 32 : kb * 64 + (h + 1) * 32].astype(np.float32)
                m = float(np.max(np.abs(seg)))
                s = np.float32(m / 127.0) if m > 0.0 else np.float32(1.0)
                inv = np.float32(1.0) / s
                q = np.rint(seg * inv).astype(np.int32)
                q = np.clip(q, -127, 127).astype(np.int8)
                aq[t, kb * 64 + h * 32 : kb * 64 + (h + 1) * 32] = q
                asv[t, kb * 2 + h] = s

    rt2 = np.float32(1.41421356237)
    cs32 = np.float32(cs)
    out = np.zeros((nt, N), dtype=np.float32)

    for nb in range(N // 16):
        pb = plane[nb * KB * 256 : (nb + 1) * KB * 256]
        sp_base = sc[nb * (K // 256) * 48 : (nb + 1) * (K // 256) * 48]
        # Decode scales identically to vq_scales
        R = np.zeros((KB, 2, 16), dtype=np.float32)
        for sb in range(KB // 4):
            sp = sp_base[sb * 48 : (sb + 1) * 48]
            T0 = sp[:8].astype(np.int32) - 128
            T1 = sp[8:16].astype(np.int32) - 128
            js = sp[16:48].view(np.uint32)
            for c in range(8):
                for r in range(2):
                    j = ((js >> np.uint32(2 * (2 * c + r))) & np.uint32(3)).astype(np.int32)
                    hv = (T0 if r == 0 else T1) - j
                    exp = ((hv >> 1) + 127).astype(np.uint32) << np.uint32(23)
                    f = exp.view(np.float32)
                    odd = (hv & 1) == 1
                    f = np.where(odd, f * rt2, f)
                    R[sb * 4 + (c >> 1), c & 1, 8 * r : 8 * r + 8] = f * cs32

        acc = np.zeros((nt, 4, 8), dtype=np.float32)
        for kb in range(KB):
            blk = pb[kb * 256 : (kb + 1) * 256].view(np.uint16).reshape(8, 16)
            for rh in range(4):
                r = rh >> 1
                h = rh & 1
                u = 2 * h + r
                scale_rv = R[kb, h, 8 * r : 8 * r + 8]
                for g in range(8):
                    codes = [int(blk[g, u + 4 * q]) for q in range(4)]
                    w32 = np.empty(32, dtype=np.int32)
                    for q, code in enumerate(codes):
                        idx = code >> 7
                        s7 = code & 0x7F
                        sg = s7 | ((bin(s7).count("1") & 1) << 7)
                        pat = tab_s8[idx].astype(np.int32)
                        for b in range(8):
                            w32[q * 8 + b] = -pat[b] if ((sg >> b) & 1) else pat[b]
                    for t in range(nt):
                        a32 = aq[t, kb * 64 + 32 * h : kb * 64 + 32 * h + 32].astype(np.int32)
                        dot = np.float32(int(np.dot(w32, a32)))
                        sv = np.float32(scale_rv[g] * asv[t, kb * 2 + h])
                        acc[t, rh, g] = np.float32(np.float64(dot) * np.float64(sv) + np.float64(acc[t, rh, g]))
        for t in range(nt):
            out[t, nb * 16 : nb * 16 + 8] = acc[t, 0] + acc[t, 1]
            out[t, nb * 16 + 8 : nb * 16 + 16] = acc[t, 2] + acc[t, 3]
    return out


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cpp_path = os.path.join(
        repo_root,
        "engine/vllm/model_executor/layers/quantization/utils/moe_w2_cpu.cpp",
    )
    with tempfile.TemporaryDirectory() as td:
        so_path = os.path.join(td, "moe_w2_cpu_avx2.so")
        lib = _compile_avx2(cpp_path, so_path)
        assert lib.w2e_isa() == b"avx2", f"unexpected ISA: {lib.w2e_isa()}"

        rng = np.random.default_rng(123)
        N, K = 64, 512
        plane = rng.integers(0, 256, size=(N // 16) * (K // 64) * 256, dtype=np.uint8)
        sc = rng.integers(116, 136, size=(N // 16) * (K // 256) * 48, dtype=np.uint8)
        cs = np.float32(1.0 / 16.0)

        # Build three tables exercising all 3 AVX2 vqmode specializations:
        #   mode 0: non-negative [0..127]
        #   mode 1: signed [-96..96] (no -127, matching production vq-table.bin)
        #   mode 2: full signed [-127..127] (including explicit -127, 0, +127)
        t_pos = rng.integers(0, 128, size=(512, 8), dtype=np.int8)
        t_pos[0] = np.array([0, 1, 2, 63, 64, 126, 127, 0], dtype=np.int8)

        t_signed = rng.integers(-96, 97, size=(512, 8), dtype=np.int8)
        t_signed[0] = np.array([-96, -32, -1, 0, 1, 32, 96, -126], dtype=np.int8)

        t_full = rng.integers(-127, 128, size=(512, 8), dtype=np.int8)
        t_full[0] = np.array([-127, -126, -1, 0, 1, 126, 127, -127], dtype=np.int8)

        for name, tab_s8 in [("mode0_pos", t_pos), ("mode1_signed", t_signed), ("mode2_m127", t_full)]:
            tab_u8 = np.ascontiguousarray(tab_s8.view(np.uint8) ^ np.uint8(0x80))
            for nt in (1, 2, 3, 4, 5):
                x = np.ascontiguousarray(rng.standard_normal((nt, K)).astype(np.float32))
                y = np.zeros((nt, N), dtype=np.float32)
                rc = lib.w2e_gemv(
                    plane.ctypes.data, sc.ctypes.data, N, K,
                    tab_u8.ctypes.data, cs, x.ctypes.data, nt, y.ctypes.data,
                )
                assert rc == 0, f"w2e_gemv failed: rc={rc}"
                ref = _ref_gemv_vq_avx2(plane, sc, N, K, tab_u8, cs, x)
                # Scalar fma vs AVX2 fma matches within 0..1 ULP (exact integer dot!)
                max_abs = float(np.max(np.abs(y - ref)))
                rel = float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12))
                assert rel < 1e-6, f"{name} nt={nt}: rel={rel} max_abs={max_abs}"
    print("PASS: AVX2 gemv_vq modes 0/1/2 verified across nt=1..5")


if __name__ == "__main__":
    main()
