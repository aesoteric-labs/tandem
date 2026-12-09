"""Bit-exact parity test for engram_files.cpp (decode pool vs sorted/dedup prefill pool)."""

import ctypes
import os
import subprocess
import tempfile
import time

import numpy as np


def _compile(src: str, out_so: str) -> ctypes.CDLL:
    subprocess.run(
        [
            "g++", "-O3", "-march=native", "-std=c++17",
            "-shared", "-fPIC", "-o", out_so, src, "-lpthread",
        ],
        check=True,
    )
    lib = ctypes.CDLL(out_so)
    lib.ef_create.restype = ctypes.c_void_p
    lib.ef_create.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 9
        + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
    )
    lib.ef_create_v2.restype = ctypes.c_void_p
    lib.ef_create_v2.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 9
        + [ctypes.c_uint64, ctypes.c_uint64]
        + [ctypes.c_int] * 4
    )
    lib.ef_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.ef_destroy.argtypes = [ctypes.c_void_p]
    return lib


def _run_fetch(lib, wpath: bytes, spath: bytes, n_rows: int, vb: int, sb: int,
               reqs: np.ndarray, *, v2: bool, n_thr: int, n_pf_thr: int,
               preload: int = 0) -> tuple[np.ndarray, np.ndarray]:
    max_rows = len(reqs)
    hdr = np.zeros(16, dtype=np.int32)
    req_buf = np.ascontiguousarray(reqs, dtype=np.int32)
    lv = np.full((max_rows, vb), 0xAA, dtype=np.uint8)
    ls = np.full((max_rows, sb), 0x55, dtype=np.uint8)

    c_wp = (ctypes.c_char_p * 1)(wpath)
    c_wo = (ctypes.c_int64 * 1)(0)
    c_sp = (ctypes.c_char_p * 1)(spath)
    c_so = (ctypes.c_int64 * 1)(0)
    c_nr = (ctypes.c_int64 * 1)(n_rows)
    c_hdr = (ctypes.c_void_p * 1)(hdr.ctypes.data)
    c_req = (ctypes.c_void_p * 1)(req_buf.ctypes.data)
    c_lv = (ctypes.c_void_p * 1)(lv.ctypes.data)
    c_ls = (ctypes.c_void_p * 1)(ls.ctypes.data)

    if v2:
        f = lib.ef_create_v2(
            1, c_wp, c_wo, c_sp, c_so, c_nr, c_hdr, c_req, c_lv, c_ls,
            vb, sb, n_thr, n_pf_thr, preload, 0,
        )
    else:
        f = lib.ef_create(
            1, c_wp, c_wo, c_sp, c_so, c_nr, c_hdr, c_req, c_lv, c_ls,
            vb, sb, n_thr,
        )
    assert f, "ef_create failed"
    try:
        hdr[2] = max_rows
        hdr[0] = 1
        deadline = time.monotonic() + 30.0
        while hdr[1] != 1:
            if time.monotonic() > deadline:
                raise TimeoutError("engram_files fetcher timed out")
            time.sleep(0.0005)
    finally:
        lib.ef_destroy(f)
    return lv, ls


def main() -> None:
    src = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "engine/vllm/models/deepseek_v41/common/engram_files.cpp",
    )
    rng = np.random.default_rng(1234)
    n_rows, vb, sb = 4096, 128, 8
    w = rng.integers(0, 256, size=(n_rows, vb), dtype=np.uint8)
    s = rng.integers(0, 256, size=(n_rows, sb), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        so = os.path.join(tmp, "engram_files.so")
        lib = _compile(src, so)
        wp = os.path.join(tmp, "w.bin")
        sp = os.path.join(tmp, "s.bin")
        w.tofile(wp)
        s.tofile(sp)

        # 1) Decode (<1024 rows) + Prefill (>=1024 rows, heavy duplicates + out-of-range ids)
        for n_req in (64, 1024, 16384):
            reqs = rng.integers(-50, n_rows + 50, size=n_req, dtype=np.int32)
            # Inject duplicate runs
            reqs[10:200] = 777
            reqs[500:600] = -1
            reqs[600:700] = n_rows

            ref_v = np.zeros((n_req, vb), dtype=np.uint8)
            ref_s = np.zeros((n_req, sb), dtype=np.uint8)
            valid = (reqs >= 0) & (reqs < n_rows)
            ref_v[valid] = w[reqs[valid]]
            ref_s[valid] = s[reqs[valid]]

            lv, ls = _run_fetch(
                lib, wp.encode(), sp.encode(), n_rows, vb, sb, reqs,
                v2=True, n_thr=4, n_pf_thr=16, preload=1,
            )
            assert np.array_equal(lv, ref_v), f"values mismatch for n_req={n_req}"
            assert np.array_equal(ls, ref_s), f"scales mismatch for n_req={n_req}"

            # Also verify backwards-compatible ef_create
            lv1, ls1 = _run_fetch(
                lib, wp.encode(), sp.encode(), n_rows, vb, sb, reqs,
                v2=False, n_thr=4, n_pf_thr=4,
            )
            assert np.array_equal(lv1, ref_v)
            assert np.array_equal(ls1, ref_s)

        # 2) All out-of-range prefill batch (n_valid == 0)
        bad_reqs = np.full(2048, -1, dtype=np.int32)
        lv0, ls0 = _run_fetch(
            lib, wp.encode(), sp.encode(), n_rows, vb, sb, bad_reqs,
            v2=True, n_thr=4, n_pf_thr=16, preload=0,
        )
        assert not lv0.any() and not ls0.any()

    print("PASS: engram_files decode, sorted+dedup prefill, preload, and edge-case parity")


if __name__ == "__main__":
    main()
