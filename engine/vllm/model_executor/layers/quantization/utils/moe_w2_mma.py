# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native mma.sync decode kernel for the 2-bit w2 tier (SM89 and newer).

The SM120 path runs hand-written SASS (QMMA.SF block-scaled MMA). Other
GPUs have FP8 tensor cores but no block-scaled MMA, and the Triton
emulation (moe_w2_triton) is latency/ALU bound at decode: Triton's tile
layouts do not match the fragment-major 2-bit planes, so most of its
instructions are address arithmetic and layout conversion. This kernel
reads the planes in their native order instead:

  * weights are the mma A operand (16 rows = one n-block); each lane's
    8 plane bytes of a 64-k block ARE its A fragments for two k32 groups
    (pack_fragment_major was built for this), decoded 4 codes per PRMT
    through the e4m3 LUT {-4, -1, 1, 4}
  * tokens are the mma B operand (n8: m <= 8 per pair; decode uses m <= 4)
  * mma.sync.m16n8k32 e4m3 x e4m3 -> f32 per k32 group, then both scales
    are folded into an f32 accumulator (exact for UE8M0 scales)
  * split-K across the warps of a CTA, reduced through shared memory in a
    fixed order: deterministic, so the replay contract holds

Same 6-field descriptor ABI and grid shape family as the cubins
({a, as, b, bs, c, m_rows}; one pair per blockIdx.y), compiled at boot by
NVRTC for the device's own sm_XY (no prebuilt artifacts per arch).

Fragment decode and the A/B role assignment follow the Ada decode
prototype in vllm-moet-sm89-w2 (kernels/cuda/moe_w2_sm89_decode.cu,
Apache-2.0); generalized to any K, multiple n-blocks per CTA, split-K
warps and loads kept in flight.
"""

import ctypes
import glob
import os

import torch

_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

__device__ __forceinline__ u32 dec4(u32 b) {
  // 4 2-bit codes (low byte) -> 4 e4m3 bytes: 0 -> -4, 1 -> -1, 2 -> 1, 3 -> 4
  u32 sel = (b & 0x3u) | ((b & 0xcu) << 2) | ((b & 0x30u) << 4) |
            ((b & 0xc0u) << 6);
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(0x4838b8c8u), "r"(0u),
      "r"(sel));
  return d;
}

// two code bytes (bits 0-7, 8-15) -> e4m3 words for byte 0 (*d0), byte 1 (*d1)
__device__ __forceinline__ void dec8(u32 x, u32 &d0, u32 &d1) {
  u32 t = (x | (x << 8)) & 0x00ff00ffu;
  t = (t | (t << 4)) & 0x0f0f0f0fu;
  t = (t | (t << 2)) & 0x33333333u;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(0x4838b8c8u), "r"(0u),
      "r"(t));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(0x4838b8c8u), "r"(0u),
      "r"(t >> 16));
}

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// f16 path: two code bytes P (bits 0-7) and Q (bits 16-23) -> f16x2 words
// o = {P(c0,c1), P(c2,c3), Q(c0,c1), Q(c2,c3)}; {-4,-1,1,4} are exact in
// f16 (hi bytes C4 BC 3C 44, lo byte 0)
__device__ __forceinline__ void dec2_f16(u32 x, u32 (&o)[4]) {
  const u32 v = (x | (x << 6)) & 0x33333333u;      // nibbles c0 c2 c1 c3
  const u32 sa = ((v << 4) & 0xf0f0f0f0u) | 0x04040404u;
  const u32 sb = (v & 0xf0f0f0f0u) | 0x04040404u;
  o[0] = prmt(0x443cbcc4u, 0u, sa);
  o[1] = prmt(0x443cbcc4u, 0u, sb);
  o[2] = prmt(0x443cbcc4u, 0u, sa >> 16);
  o[3] = prmt(0x443cbcc4u, 0u, sb >> 16);
}

// 4 e4m3 bytes -> f16x2 (e0,e1), (e2,e3); exact
__device__ __forceinline__ void e4m3x4_f16(u32 x, u32 &b0, u32 &b1) {
#if __CUDA_ARCH__ >= 890
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2;"
      " cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }"
      : "=r"(b0), "=r"(b1) : "r"(x));
#else
  // e4m3 bits << 7 is an f16 with exponent bias 15 instead of 7: x 2^8
  const u32 y0 = prmt(x, 0u, 0x4140u), y1 = prmt(x, 0u, 0x4342u);
  const u32 f0 = ((y0 << 7) & 0x3f803f80u) | ((y0 << 8) & 0x80008000u);
  const u32 f1 = ((y1 << 7) & 0x3f803f80u) | ((y1 << 8) & 0x80008000u);
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(b0) : "r"(f0), "r"(0x5c005c00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(b1) : "r"(f1), "r"(0x5c005c00u));
#endif
}

__device__ __forceinline__ void mma16(float (&c)[4], u32 a0, u32 a1, u32 a2,
                                      u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ue8m0(u32 s) {
  // UE8M0 0 (2^-127) maps to 0.0: an all-but-zero block, no visible change
  return __uint_as_float(s << 23);
}

__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2,
                                    u32 a3, u32 b0, u32 b1) {
  c[0] = c[1] = c[2] = c[3] = 0.f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u16 bf16(float v) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
  return r;
}

// e2m1 nibbles (16 bits: n0..n3, k4 order) -> 4 e4m3 bytes in k4 order:
// magnitude by an 8-byte PRMT LUT, sign bits by PRMT sign replication
__device__ __forceinline__ u32 dec4n_e4m3(u32 v) {
  const u32 mag = prmt(0x3c383000u, 0x4c484440u, v & 0x7777u);
  const u32 sgn = prmt(v, v << 4, 0x9d8cu);
  return mag | (sgn & 0x80808080u);
}

// e2m1 nibbles (16 bits: n0..n3, k4 order) -> 4 packed signed int8 bytes
// holding exact 2 * e2m1 in [-12, +12]; the 0.5 factor folds into the per-32
// UE8M0 weight scale (zero quantization error, zero LUT loads).
__device__ __forceinline__ u32 dec4n_s8(u32 v) {
  const u32 sel = v & 0x7777u;
  const u32 pos = prmt(0x03020100u, 0x0c080604u, sel);
  const u32 neg = prmt(0xfdfeff00u, 0xf4f8fafcu, sel);
  const u32 msk = prmt(v, v << 4, 0x9d8cu);
  return (pos & ~msk) | (neg & msk);
}

// e2m1 nibbles -> f16x2 words A = (n1, n3), B = (n0, n2) (k is permuted
// to match: activations use e4m3x4_f16 of bytes (e1, e3, e0, e2))
__device__ __forceinline__ void dec4n_f16(u32 v, u32 &a, u32 &b) {
  const u32 y = v << 4;
  a = prmt(0x3e3c3800u, 0x46444240u, v & 0x7070u) |
      (prmt(v, 0u, 0x9484u) & 0x80008000u);
  b = prmt(0x3e3c3800u, 0x46444240u, y & 0x7070u) |
      (prmt(y, 0u, 0x9484u) & 0x80008000u);
}

// One CTA: NB n-blocks (16 rows each) of one pair; WK warps split the K/64
// blocks (warp w takes kb = w, w + WK, ...). W4: e2m1 nibble plane (16 B
// per lane per 64-k block) instead of 2-bit codes (8 B). NT token tiles of
// 8 (m <= 8 * NT).
template <int K, int NB, int WK, int F16, int W4, int NT>
__device__ __forceinline__ void wdec(const u64 *descs) {
  const u64 *d = descs + blockIdx.y * 6;
  const int m = (int)d[5];
  if (m <= 0) return;
  const u8 *A = (const u8 *)d[0];
  const float *AS = (const float *)d[1];
  const u8 *W = (const u8 *)d[2];
  const u8 *WS = (const u8 *)d[3];
  u16 *C = (u16 *)d[4];
  const int n_rows = gridDim.x * NB * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int nb0 = blockIdx.x * NB;
  constexpr int KB = K / 64, G = K / 32, BB = W4 ? 512 : 256;
  bool act[NT], v0[NT], v1[NT];
  const u8 *ap[NT];
  const float *as0[NT], *as1[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    act[n] = gid + 8 * n < m;
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
    v0[n] = t0 < m;
    v1[n] = t1 < m;
    ap[n] = A + (size_t)(act[n] ? gid + 8 * n : 0) * K + tid * 4;
    as0[n] = AS + (v0[n] ? t0 : 0) * G;
    as1[n] = AS + (v1[n] ? t1 : 0) * G;
  }

  float acc[NT][NB][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < NB; ++j)
      acc[n][j][0] = acc[n][j][1] = acc[n][j][2] = acc[n][j][3] = 0.f;

  // per n-block base pointers (lane / row offsets folded in once)
  const u8 *wp[NB];
  const u8 *sp[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    wp[j] = W + (size_t)(nb0 + j) * KB * BB + lane * (BB / 32);
    sp[j] = WS + (size_t)(nb0 + j) * G * 16 + gid;
  }
  for (int kb = warp; kb < KB; kb += WK) {
    // lane words: W2 2 x u32 (tile0 | tile1, bytes k32*2 + half);
    // W4 4 x u32 (tile*2 + k32, bytes half*2 + k4/2)
    u32 w[NB][W4 ? 4 : 2];
    u32 sc[NB][2];         // weight scale bytes: k32 x (row g | row g+8)
    u32 b[NT][4];          // activations, (k32, half) = q / 2, q % 2
    float sa[NT][2][2];    // [tile][k32][token t0/t1]
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (W4) {
        const uint4 x = __ldg((const uint4 *)(wp[j] + (size_t)kb * BB));
        w[j][0] = x.x; w[j][1] = x.y;
        w[j][W4 ? 2 : 0] = x.z; w[j][W4 ? 3 : 1] = x.w;
      } else {
        const uint2 x = __ldg((const uint2 *)(wp[j] + (size_t)kb * BB));
        w[j][0] = x.x; w[j][1] = x.y;
      }
      const u8 *s = sp[j] + kb * 32;
      sc[j][0] = (u32)__ldg(s) | ((u32)__ldg(s + 8) << 8);
      sc[j][1] = (u32)__ldg(s + 16) | ((u32)__ldg(s + 24) << 8);
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const u8 *a = ap[n] + kb * 64;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        b[n][q] = act[n] ? __ldg((const u32 *)(a + 16 * q)) : 0u;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sa[n][h][0] = v0[n] ? __ldg(as0[n] + kb * 2 + h) : 0.f;
        sa[n][h][1] = v1[n] ? __ldg(as1[n] + kb * 2 + h) : 0.f;
      }
    }
    // f16 path: B fragments as f16x2, in the k order the A decode produces
    u32 bh[NT][4][2];
    if (F16) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          e4m3x4_f16(W4 ? prmt(b[n][q], 0u, 0x2031u) : b[n][q], bh[n][q][0],
                     bh[n][q][1]);
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      // A fragments: [k32 h][half][tile = row g / g+8][f16 word] (e4m3: word 0)
      u32 a[2][2][2][2];
      if (W4) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const u32 v = (w[j][t * 2 + h] >> (16 * f)) & 0xffffu;
              if (F16) dec4n_f16(v, a[h][f][t][0], a[h][f][t][1]);
              else a[h][f][t][0] = dec4n_e4m3(v);
            }
      } else if (F16) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            // bytes k32*2 + half: P / Q = k32 0 / 1 of half f
            u32 o[4];
            dec2_f16((w[j][t] >> (8 * f)) & 0x00ff00ffu, o);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              a[h][f][t][0] = o[2 * h];
              a[h][f][t][1] = o[2 * h + 1];
            }
          }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int t = 0; t < 2; ++t)
            dec8((w[j][t] >> (16 * h)) & 0xffffu, a[h][0][t][0], a[h][1][t][0]);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float r0 = ue8m0(sc[j][h] & 0xffu);
        const float r8 = ue8m0(sc[j][h] >> 8);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          float p[4] = {0.f, 0.f, 0.f, 0.f};
          if (F16) {
            mma16(p, a[h][0][0][0], a[h][0][1][0], a[h][0][0][1],
                  a[h][0][1][1], bh[n][2 * h][0], bh[n][2 * h][1]);
            mma16(p, a[h][1][0][0], a[h][1][1][0], a[h][1][0][1],
                  a[h][1][1][1], bh[n][2 * h + 1][0], bh[n][2 * h + 1][1]);
          } else {
            mma(p, a[h][0][0][0], a[h][0][1][0], a[h][1][0][0],
                a[h][1][1][0], b[n][2 * h], b[n][2 * h + 1]);
          }
          acc[n][j][0] = fmaf(p[0], sa[n][h][0] * r0, acc[n][j][0]);
          acc[n][j][1] = fmaf(p[1], sa[n][h][1] * r0, acc[n][j][1]);
          acc[n][j][2] = fmaf(p[2], sa[n][h][0] * r8, acc[n][j][2]);
          acc[n][j][3] = fmaf(p[3], sa[n][h][1] * r8, acc[n][j][3]);
        }
      }
    }
  }

  if (WK > 1) {
    __shared__ float red[WK][NT * NB * 4][32];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          red[warp][(n * NB + j) * 4 + i][lane] = acc[n][j][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float s = red[0][(n * NB + j) * 4 + i][lane];
#pragma unroll
          for (int w2 = 1; w2 < WK; ++w2) s += red[w2][(n * NB + j) * 4 + i][lane];
          acc[n][j][i] = s;
        }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int row = (nb0 + j) * 16 + gid;
      if (v0[n]) {
        C[(size_t)t0 * n_rows + row] = bf16(acc[n][j][0]);
        C[(size_t)t0 * n_rows + row + 8] = bf16(acc[n][j][2]);
      }
      if (v1[n]) {
        C[(size_t)t1 * n_rows + row] = bf16(acc[n][j][1]);
        C[(size_t)t1 * n_rows + row + 8] = bf16(acc[n][j][3]);
      }
    }
  }
}
"""

_ENTRY = r"""
extern "C" __global__ void __launch_bounds__({threads}, {minb})
{name}(const u64 *descs) {{ wdec<{K}, {NB}, {WK}, {F16}, {W4}, {NT}>(descs); }}
"""

# default decode config (n-blocks per CTA, split-K warps, k-blocks in flight)
# (n-blocks per CTA, split-K warps, k-blocks per step, min CTAs per SM);
# H200 sweep (K 2048/4096, 8-64 pairs): 4,4,1,4 best or within 3%
_CFG = tuple(int(x) for x in os.getenv("VLLM_MOE_W2_MMA_CFG",
                                       "4,4,1,4").split(","))
# w4 (FP4 decode) has its own (nb, wk): 2 x the bytes of a 2-bit row, so fewer
# n-blocks per CTA (more CTAs at 1-2 pairs) and 8 warps over K. Cold-weight
# microbench, 1x PRO 6000, K=5120 N=4608: 1 pair 15.6 -> 10.7 us, 2 pairs
# 20.4 -> 18.3 us (1.23 -> 1.37 TB/s); K=2304: 7.7 -> 5.5, 10.7 -> 9.8 us
_W4_CFG = tuple(int(x) for x in os.getenv("VLLM_MOE_W2_MMA_W4_CFG",
                                          "2,8").split(","))

_nvrtc = None
_modules = []                # keep loaded modules alive


def _lib_nvrtc():
    global _nvrtc
    if _nvrtc is None:
        cands = []
        try:
            import nvidia
            for root in nvidia.__path__:
                cands += sorted(glob.glob(os.path.join(root, "*", "lib",
                                                       "libnvrtc.so*")))
        except ImportError:
            pass
        cands += ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
        err = None
        for c in cands:
            if "builtins" in c or ".alt." in c:
                continue
            try:
                _nvrtc = ctypes.CDLL(c)
                break
            except OSError as e:
                err = e
        if _nvrtc is None:
            raise RuntimeError(f"moe_w2_mma: libnvrtc not found ({err})")
    return _nvrtc


def _compile(src: str, arch: str) -> bytes:
    nv = _lib_nvrtc()
    prog = ctypes.c_void_p()
    r = nv.nvrtcCreateProgram(ctypes.byref(prog), src.encode(),
                              b"moe_w2_mma.cu", 0, None, None)
    if r:
        raise RuntimeError(f"nvrtcCreateProgram failed ({r})")
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++17",
            b"-default-device"]
    argv = (ctypes.c_char_p * len(opts))(*opts)
    r = nv.nvrtcCompileProgram(prog, len(opts), argv)
    if r:
        n = ctypes.c_size_t()
        nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        nv.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("moe_w2_mma: NVRTC compile failed:\n"
                           + log.value.decode(errors="replace"))
    n = ctypes.c_size_t()
    nv.nvrtcGetCUBINSize(prog, ctypes.byref(n))
    img = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetCUBIN(prog, img)
    nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return img.raw


def supported() -> bool:
    return torch.cuda.get_device_capability() >= (8, 0)


def dot_mode() -> str:
    """"e4m3": native mma.sync e4m3 (SM89, SM120). "f16": codes decoded to
    f16 + native f16 mma (SM80/86: no fp8 MMA; SM90/SM100: fp8 only via
    wgmma/tcgen05, mma.sync e4m3 is emulated with extra conversions)."""
    m = os.getenv("VLLM_MOE_W2_MMA_DOT", "auto").lower()
    if m in ("e4m3", "f16"):
        return m
    cap = torch.cuda.get_device_capability()
    return "e4m3" if cap == (8, 9) or cap[0] == 12 else "f16"


# tier -> (W4, NT): w2 decode (m <= 8), w2mc4 prefill (m <= 16), w4 FP4
# recovery tier (m <= 4: prefill dispatches it as M<=4 sub-entries)
_TIERS = {"w2": (0, 1), "w2mc4": (0, 2), "w4": (1, 1)}


def make_launchers(ks, cfg=None, dot=None, fallback=None,
                   tiers=("w2", "w2mc4", "w4")) -> dict:
    """{(tier, K): fn(desc, n_rows, pairs, stream=None)} for every tier and
    K, from one NVRTC build for this device."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    nb, wk = (cfg or _CFG)[:2]
    minb = (cfg or _CFG)[3] if len(cfg or _CFG) > 3 else 1
    dot = dot or dot_mode()
    torch.zeros(1, device="cuda")      # primary context current on this thread
    cap = torch.cuda.get_device_capability()
    # VLLM_MOE_W2_MMA_ARCH=sm_80: build an older same-major target (tests the
    # pre-SM89 software e4m3 conversion on an SM89 GPU)
    arch = os.getenv("VLLM_MOE_W2_MMA_ARCH") or f"sm_{cap[0]}{cap[1]}"
    src = _SRC
    names = {}
    tcfg = {}
    for tier in tiers:
        w4, nt = _TIERS[tier]
        tnb, twk = (_W4_CFG[0], _W4_CFG[1]) if (w4 and cfg is None) else (nb, wk)
        tmin = max(1, min(minb, 1024 // (32 * twk)))
        tcfg[tier] = (tnb, twk)
        for k in ks:
            if k % 64:
                continue
            name = f"moe_{tier}_mma_k{k}_nb{tnb}_wk{twk}_b{tmin}_{dot}"
            names[(tier, k)] = name
            src += _ENTRY.format(threads=32 * twk, name=name, K=k, NB=tnb,
                                 WK=twk, F16=int(dot == "f16"), W4=w4, NT=nt,
                                 minb=tmin)
    img = _compile(src, arch)
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img),
                     "cuModuleLoadData moe_w2_mma")
    _modules.append((mod, img))
    fns = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod,
                                                name.encode()),
                         f"cuModuleGetFunction {name}")
        tnb, twk = tcfg[key[0]]
        fns[key] = _launcher(fn, key[1], tnb, twk, (fallback or {}).get(key),
                             dot, key[0])
    return fns


def _launcher(fn, K, nb, wk, fallback=None, dot="f16", tier="w2"):
    """fallback: launcher for n_rows that are not a multiple of 16 * nb."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    cu = moe_w2_cubit._driver()
    rows = 16 * nb

    def launch(desc, n_rows, pairs, stream=None):
        if n_rows % rows:
            if fallback is None:
                raise ValueError(f"moe_w2_mma: n_rows={n_rows} not a "
                                 f"multiple of {rows}")
            fallback(desc, n_rows, pairs, stream)
            return
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        elif not isinstance(stream, int):
            stream = stream.value or 0     # ctypes.c_void_p from moe_w2_cubit
        arg = ctypes.c_uint64(desc.data_ptr())
        argv = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(arg),
                                                 ctypes.c_void_p))
        moe_w2_cubit._ck(cu.cuLaunchKernel(fn, n_rows // rows, pairs, 1,
                                           32 * wk, 1, 1, 0, stream, argv,
                                           None), "launch moe_w2_mma")

    launch.tier, launch.K, launch.fp8, launch.native = tier, K, True, True
    launch.dot = dot
    return launch


# ---- prefill: shared-memory W4A8-INT8 kernel (tier "w4s") -----------------
# One CTA = NB 16-row blocks x up to MT tokens of one descriptor. Per 64-k
# block a cp.async S-stage pipeline brings the fragment-major W4 nibble plane
# (512 B/block), int8 activations (64 B/row, XOR-swizzled), f32 per-32
# activation scales (8 B/row), and UE8M0 weight scales (32 B/block) into smem.
# Each 16-row weight block is decoded ONCE via dec4n_s8 to exact 2 * e2m1 in
# [-12, +12] (with 0.5 folded into the UE8M0 weight scale) and reused across
# all WT token warps via mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
# (309.7 TOPS vs 77.4 TFLOPS F16->F32 on SM86, eliminating 4x-8x weight
# reloads from M<=4 micro-batch dispatch).
_SRC_W4_SMEM = r"""
__device__ __forceinline__ void w4_cp16(void *s, const void *g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((u32)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void w4_cp8(void *s, const void *g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((u32)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void w4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void w4_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void w4_mma_i8(int (&c)[4], u32 a0, u32 a1, u32 a2,
                                          u32 a3, u32 b0, u32 b1) {
  c[0] = c[1] = c[2] = c[3] = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int K, int NB, int MT, int WR, int WT, int S, int SA64>
__device__ __forceinline__ void w4s_i8(const u64 *descs) {
  static_assert(S >= 3, "pipeline depth");
  constexpr int NW = WR * WT, NTH = 32 * NW, KB = K / 64, G = K / 32, BB = 512;
  constexpr int JB = NB / WR, NTW = MT / 8 / WT, AST = 64;
  constexpr int SC = NB * BB, SA = MT * AST, SAS = MT * 8, SW = NB * 32;
  constexpr int SS = SC + SA + SAS + SW;
  constexpr size_t WD_B = (size_t)2 * NB * 2 * 32 * 16;
  constexpr size_t RS_B = (size_t)2 * NB * 32 * 4;
  extern __shared__ __align__(16) u8 sm[];
  uint4 *Wd = (uint4 *)sm;                                   // [2][NB][2][32]
  float *Rs = (float *)(sm + WD_B);                          // [2][NB][2][16]
  u8 *St = sm + WD_B + RS_B;                                 // [S][SS]
  const u64 *d = descs + blockIdx.y * 6;
  const int m = (int)d[5];
  if (m <= 0) return;
  const u8 *A = (const u8 *)d[0];
  const float *AS = (const float *)d[1];
  const u8 *W = (const u8 *)d[2];
  const u8 *WS = (const u8 *)d[3];
  u16 *Cout = (u16 *)d[4];
  const int n_rows = gridDim.x * NB * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gid = lane >> 2, tid = lane & 3;
  const int nb0 = blockIdx.x * NB;
  const int wr = warp % WR, wt = warp / WR;
  auto issue = [&](int kb) {
    u8 *st = St + (kb % S) * SS;
    for (int i = threadIdx.x; i < NB * 32; i += NTH) {
      const int j = i >> 5, c = i & 31;
      w4_cp16(st + j * BB + c * 16,
              W + ((size_t)(nb0 + j) * KB + kb) * BB + c * 16);
    }
    for (int i = threadIdx.x; i < MT * 4; i += NTH) {
      const int t = i >> 2, c = i & 3;
      if (t < m)
        w4_cp16(st + SC + t * AST + ((c ^ (t & 2)) * 16),
                A + (size_t)t * K + kb * 64 + c * 16);
    }
    for (int t = threadIdx.x; t < MT; t += NTH)
      if (t < m) w4_cp8(st + SC + SA + t * 8, AS + (size_t)t * G + kb * 2);
    for (int i = threadIdx.x; i < NB * 2; i += NTH) {
      const int j = i >> 1, c = i & 1;
      w4_cp16(st + SC + SA + SAS + j * 32 + c * 16,
              WS + ((size_t)(nb0 + j) * G + kb * 2 + c) * 16);
    }
  };
  auto decode = [&](int kb) {
    const u8 *st = St + (kb % S) * SS;
    const int buf = kb & 1;
#pragma unroll
    for (int j = warp; j < NB; j += NW) {
      const uint4 w = *(const uint4 *)(st + j * BB + lane * 16);
      const u32 ww[4] = {w.x, w.y, w.z, w.w};
      u32 a[2][2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            const u32 v = (ww[t * 2 + h] >> (16 * f)) & 0xffffu;
            a[h][f][t] = dec4n_s8(v);
          }
      Wd[((buf * NB + j) * 2 + 0) * 32 + lane] =
          make_uint4(a[0][0][0], a[0][0][1], a[0][1][0], a[0][1][1]);
      Wd[((buf * NB + j) * 2 + 1) * 32 + lane] =
          make_uint4(a[1][0][0], a[1][0][1], a[1][1][0], a[1][1][1]);
      if (lane < 16) {
        const u8 *s = st + SC + SA + SAS + j * 32;
        Rs[((buf * NB + j) * 2 + 0) * 16 + lane] = 0.5f * ue8m0((u32)s[lane]);
        Rs[((buf * NB + j) * 2 + 1) * 16 + lane] = 0.5f * ue8m0((u32)s[16 + lane]);
      }
    }
  };
  const int live = min(NTW, max(0, (m - 8 * wt * NTW + 7) / 8));
  float acc[NTW][JB][4];
#pragma unroll
  for (int q = 0; q < NTW; ++q)
#pragma unroll
    for (int j = 0; j < JB; ++j)
      acc[q][j][0] = acc[q][j][1] = acc[q][j][2] = acc[q][j][3] = 0.f;
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < KB) issue(s);
    w4_cp_commit();
  }
  w4_cp_wait<S - 2>();
  __syncthreads();
  decode(0);
  for (int kb = 0; kb < KB; ++kb) {
    w4_cp_wait<S - 3>();
    __syncthreads();
    if (kb + S - 1 < KB) issue(kb + S - 1);
    w4_cp_commit();
    if (live > 0) {
      const int buf = kb & 1;
      const u8 *st = St + (kb % S) * SS;
      uint4 f[JB][2];
      float r[JB][2][2];
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        const int j = wr * JB + jj;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          f[jj][h] = Wd[((buf * NB + j) * 2 + h) * 32 + lane];
          r[jj][h][0] = Rs[((buf * NB + j) * 2 + h) * 16 + gid];
          r[jj][h][1] = Rs[((buf * NB + j) * 2 + h) * 16 + gid + 8];
        }
      }
#pragma unroll
      for (int q = 0; q < NTW; ++q) {
        if (q >= live) break;
        const int n = wt * NTW + q;
        const int row = 8 * n + gid;
        const u8 *a_row = st + SC + row * AST;
        const float *sp = (const float *)(st + SC + SA) + (8 * n + tid * 2) * 2;
        u32 b[4];
        float sa[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          b[2 * h + 0] = *(const u32 *)(a_row + (((2 * h + 0) ^ (row & 2)) * 16) + tid * 4);
          b[2 * h + 1] = *(const u32 *)(a_row + (((2 * h + 1) ^ (row & 2)) * 16) + tid * 4);
          sa[h][0] = sp[h];
          sa[h][1] = sp[2 + h];
        }
#pragma unroll
        for (int jj = 0; jj < JB; ++jj) {
          if (SA64) {
            int p0[4], p1[4];
            w4_mma_i8(p0, f[jj][0].x, f[jj][0].y, f[jj][0].z, f[jj][0].w, b[0], b[1]);
            w4_mma_i8(p1, f[jj][1].x, f[jj][1].y, f[jj][1].z, f[jj][1].w, b[2], b[3]);
            acc[q][jj][0] = fmaf(fmaf((float)p1[0], r[jj][1][0], (float)p0[0] * r[jj][0][0]), sa[0][0], acc[q][jj][0]);
            acc[q][jj][1] = fmaf(fmaf((float)p1[1], r[jj][1][0], (float)p0[1] * r[jj][0][0]), sa[0][1], acc[q][jj][1]);
            acc[q][jj][2] = fmaf(fmaf((float)p1[2], r[jj][1][1], (float)p0[2] * r[jj][0][1]), sa[0][0], acc[q][jj][2]);
            acc[q][jj][3] = fmaf(fmaf((float)p1[3], r[jj][1][1], (float)p0[3] * r[jj][0][1]), sa[0][1], acc[q][jj][3]);
          } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              int p[4];
              w4_mma_i8(p, f[jj][h].x, f[jj][h].y, f[jj][h].z, f[jj][h].w, b[2 * h], b[2 * h + 1]);
              acc[q][jj][0] = fmaf((float)p[0], sa[h][0] * r[jj][h][0], acc[q][jj][0]);
              acc[q][jj][1] = fmaf((float)p[1], sa[h][1] * r[jj][h][0], acc[q][jj][1]);
              acc[q][jj][2] = fmaf((float)p[2], sa[h][0] * r[jj][h][1], acc[q][jj][2]);
              acc[q][jj][3] = fmaf((float)p[3], sa[h][1] * r[jj][h][1], acc[q][jj][3]);
            }
          }
        }
      }
    }
    if (kb + 1 < KB) decode(kb + 1);
  }
#pragma unroll
  for (int q = 0; q < NTW; ++q) {
    const int n = wt * NTW + q;
    const int t0 = 8 * n + tid * 2, t1 = t0 + 1;
#pragma unroll
    for (int jj = 0; jj < JB; ++jj) {
      const int row = (nb0 + wr * JB + jj) * 16 + gid;
      if (t0 < m) {
        Cout[(size_t)t0 * n_rows + row] = bf16(acc[q][jj][0]);
        Cout[(size_t)t0 * n_rows + row + 8] = bf16(acc[q][jj][2]);
      }
      if (t1 < m) {
        Cout[(size_t)t1 * n_rows + row] = bf16(acc[q][jj][1]);
        Cout[(size_t)t1 * n_rows + row + 8] = bf16(acc[q][jj][3]);
      }
    }
  }
}
"""

_ENTRY_W4_SMEM_I8 = r"""
extern "C" __global__ void __launch_bounds__({threads}, 1)
{name}(const u64 *descs) {{ w4s_i8<{K}, {NB}, {MT}, {WR}, {WT}, {S}, {SA64}>(descs); }}
"""

# (NB, MT, WR, WT, S): 256 rows x 128 tokens, 8 warps (4 x 2), 3 stages
# -> 90,624 B smem (< 99 KiB SM86 limit), 0 register spills
_W4_SMEM_CFG_ENV = os.getenv("VLLM_MOE_W2_W4_SMEM_CFG")
W4_SMEM_CFG = tuple(
    int(x) for x in (_W4_SMEM_CFG_ENV or "16,128,4,2,3").split(",")
)


def w4_smem_bytes(nb: int, mt: int, s: int) -> int:
    return (2 * nb * 64 * 16
            + 2 * nb * 32 * 4
            + s * (nb * 512 + mt * 64 + mt * 8 + nb * 32))


def make_launchers_w4_smem_i8(ks, cfg=None, sa64: bool = False) -> dict:
    """{("w4s", K): fn(desc, n_rows, pairs, stream=None)}: shared-memory
    decode-once W4A8-INT8 prefill kernel (exact 2*e2m1 s8 x a32_i8 s8 -> s32
    via mma.sync.m16n8k32). Descriptors carry m <= MT rows; n_rows a multiple
    of 16 * NB."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    torch.zeros(1, device="cuda")
    cap = torch.cuda.get_device_capability()
    nb, mt, wr, wt, st = cfg or W4_SMEM_CFG
    assert nb % wr == 0 and mt % (8 * wt) == 0 and st >= 3
    arch = os.getenv("VLLM_MOE_W2_MMA_ARCH") or f"sm_{cap[0]}{cap[1]}"
    src = _SRC + _SRC_W4_SMEM
    names = {}
    for k in ks:
        if k % 64:
            continue
        name = (f"moe_w4si8_k{k}_nb{nb}_mt{mt}_wr{wr}_wt{wt}_s{st}"
                f"_a{int(sa64)}")
        names[("w4s", k)] = name
        src += _ENTRY_W4_SMEM_I8.format(
            threads=32 * wr * wt, name=name, K=k, NB=nb, MT=mt, WR=wr, WT=wt,
            S=st, SA64=int(sa64))
    img = _compile(src, arch)
    cu = moe_w2_cubit._driver()
    mod = ctypes.c_void_p()
    moe_w2_cubit._ck(cu.cuModuleLoadData(ctypes.byref(mod), img),
                     "cuModuleLoadData moe_w2_mma w4s_i8")
    _modules.append((mod, img))
    sb = w4_smem_bytes(nb, mt, st)
    fns = {}
    for key, name in names.items():
        fn = ctypes.c_void_p()
        moe_w2_cubit._ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod,
                                                name.encode()),
                         f"cuModuleGetFunction {name}")
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        moe_w2_cubit._ck(cu.cuFuncSetAttribute(fn, 8, sb), f"smem {name}")
        fns[key] = _launcher_w4_smem_i8(fn, key[1], nb, 32 * wr * wt, sb)
        fns[key].dot, fns[key].i8 = "s8", True
        fns[key].mt, fns[key].sa64 = mt, sa64
    return fns


def _launcher_w4_smem_i8(fn, K, nb, threads, sb):
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    cu = moe_w2_cubit._driver()
    rows = 16 * nb

    def launch(desc, n_rows, pairs, stream=None):
        if n_rows % rows:
            raise ValueError(
                f"moe_w2_mma w4s_i8: n_rows={n_rows} not a multiple of {rows}")
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        elif not isinstance(stream, int):
            stream = stream.value or 0
        arg = ctypes.c_uint64(desc.data_ptr())
        argv = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(arg),
                                                 ctypes.c_void_p))
        moe_w2_cubit._ck(cu.cuLaunchKernel(fn, n_rows // rows, pairs, 1,
                                           threads, 1, 1, sb, stream, argv,
                                           None), "launch moe_w2_mma w4s_i8")

    launch.tier, launch.K, launch.rows = "w4s", K, rows
    launch.fp8, launch.native = False, True
    return launch


def op_case_w4_i8(k: int, n_rows: int, m_rows: int, seed: int = 7,
                  ag: int = 32, dev: str = "cuda"):
    """One W4A8-INT8 pair: fragment-major e2m1 nibbles + packed UE8M0 scales +
    per-ag int8 activations -> (desc, bufs, f32 ref [m_rows, n_rows])."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_planes as P
    with torch.device("cpu"):
        g = torch.Generator().manual_seed(seed)
        sexp = torch.randint(120, 132, (n_rows, k // 32), dtype=torch.uint8,
                             generator=g)
        nib = torch.randint(0, 16, (n_rows, k), dtype=torch.uint8, generator=g)
        a_i8 = torch.randint(-127, 128, (m_rows, k), generator=g).to(torch.int8)
        a_s = (torch.exp2(torch.randint(-4, 4, (m_rows, k // ag),
                                        generator=g).float()) / 127.0)
        a_s = a_s.repeat_interleave(ag // 32, 1).contiguous()
        scale = torch.exp2(sexp.float() - 127.0).repeat_interleave(32, 1)
        w = P._E2M1_VALS.float().cpu()[nib.long()] * scale
        ref = (a_i8.float() * a_s.repeat_interleave(32, 1)) @ w.T
        plane = P.pack_fp4_fragment_major(nib)
        sc = P.pack_scales(sexp)
        target = torch.device(dev)
        a_d, as_d = a_i8.to(target), a_s.to(target)
        p_d, sc_d = plane.to(target), sc.to(target)
        out = torch.zeros(m_rows, n_rows, dtype=torch.bfloat16, device=target)
        desc = torch.tensor(
            [a_d.data_ptr(), as_d.data_ptr(), p_d.data_ptr(), sc_d.data_ptr(),
             out.data_ptr(), m_rows],
            dtype=torch.int64, device=target,
        )
        return desc, (a_d, as_d, p_d, sc_d, out), ref


def self_test(fns: dict, ks, n_rows: int = 256) -> dict:
    """Boot parity gate for the native launchers (each tier at its m range),
    same reference and threshold as moe_w2_triton.self_test."""
    from vllm.model_executor.layers.quantization.utils import moe_w2_triton
    ms = {"w2": (1, 4, 8), "w2mc4": (9, 16), "w4": (1, 4),
          "w4s": (5, 77, 128)}
    out = {}
    for (tier, k), fn in fns.items():
        if k not in ks:
            continue
        rows = max(n_rows, getattr(fn, "rows", 0))
        tier_ms = ((5, 77, getattr(fn, "mt", 128))
                   if tier == "w4s" else ms[tier])
        for m in tier_ms:
            if tier == "w4s":
                ag = 64 if getattr(fn, "sa64", False) else 32
                desc, bufs, ref = op_case_w4_i8(k, rows, m, ag=ag)
            else:
                desc, bufs, ref = moe_w2_triton.op_case(
                    "w4" if tier == "w4" else "w2", k, rows, m)
            fn(desc, rows, 1)
            torch.cuda.synchronize()
            w = moe_w2_triton.worst_rel(bufs[4], ref)
            out[(tier, k, m)] = w
            if not w < moe_w2_triton._GATE:
                raise RuntimeError(
                    f"moe_w2_mma parity FAILED: {tier} K={k} m={m} worst_rel="
                    f"{w:.3e} (gate {moe_w2_triton._GATE}), dot {fn.dot}")
    return out
