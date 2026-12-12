# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    dequant_mxfp8_to_bf16,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

_W8A16_MAX_GEMV_TOKENS = 32
_W8A8_MIN_PREFILL_TOKENS = 64
_MXFP8_PREFILL_INT8_ENV = os.getenv("VLLM_MXFP8_PREFILL_INT8", "auto").lower()


def _mxfp8_prefill_int8_enabled(device: torch.device) -> bool:
    """True when MXFP8 dense/shared prefill should use the W8A8-INT8 Triton
    kernel (default 'auto': enabled on SM80/SM86 emulation GPUs where INT8 TC
    is 4x BF16 TC and eliminates temporary [N, K] BF16 dequant buffers)."""
    env = os.getenv("VLLM_MXFP8_PREFILL_INT8", _MXFP8_PREFILL_INT8_ENV).lower()
    if env == "0":
        return False
    if env == "1":
        return device.type == "cuda"
    if device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap in ((8, 0), (8, 6))


@triton.jit
def _quant_act_k32_i8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    K,
    sxm,
    sqm,
    ssm,
    eps,
    GROUPS: tl.constexpr,
):
    """Per-32 symmetric INT8 activation quantizer for MXFP8 W8A8-INT8 prefill."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    c0 = blk * (GROUPS * 32)
    h = c0 + tl.arange(0, GROUPS * 32)
    mk = h < K
    v = tl.load(x_ptr + row * sxm + h, mask=mk, other=0.0).to(tl.float32)
    v2 = tl.reshape(v, (GROUPS, 32))
    amax = tl.maximum(tl.max(tl.abs(v2), axis=1), eps)
    xs = amax * (1.0 / 127.0)
    q = tl.minimum(tl.maximum(v2 / xs[:, None], -127.0), 127.0)
    q_i8 = tl.extra.cuda.libdevice.float2int_rn(
        tl.reshape(q, (GROUPS * 32,))
    ).to(tl.int8)
    tl.store(q_ptr + row * sqm + h, q_i8, mask=mk)
    g = blk * GROUPS + tl.arange(0, GROUPS)
    tl.store(s_ptr + row * ssm + g, xs, mask=g < K // 32)


@triton.jit
def _w8a8_i8_linear_prefill_kernel(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    M,
    N,
    K,
    sxqm,
    sxsm,
    swn,
    swsn,
    sym,
    HW_FP8: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """W8A8-INT8 prefill GEMM over native MXFP8 (e4m3fn + per-32 UE8M0) weights.

    Decodes each [BLOCK_N, 32] e4m3fn weight block on the fly to symmetric
    per-32 INT8 in registers (zero extra VRAM, zero temporary BF16 [N, K]
    buffer) and runs INT8 Tensor Core MMA (tl.dot(s8, s8, out_dtype=s32)).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m < M
    n_mask = n < N
    k_offs = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_k = K // BLOCK_K
    for kb in range(0, num_k):
        k = kb * BLOCK_K + k_offs
        xq = tl.load(
            xq_ptr + m[:, None] * sxqm + k[None, :],
            mask=m_mask[:, None],
            other=0,
        )
        xsc = tl.load(
            xs_ptr + m * sxsm + kb,
            mask=m_mask,
            other=0.0,
        )
        b = tl.load(
            w_ptr + n[:, None] * swn + k[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        sc = tl.load(
            ws_ptr + n * swsn + kb,
            mask=n_mask,
            other=127,
        ).to(tl.int32)
        if HW_FP8:
            wq = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            exp_scale = tl.exp2((sc - 127).to(tl.float32))
        else:
            bi = b.to(tl.int32)
            h = (((bi & 0x80) << 8) | ((bi & 0x7F) << 7)).to(tl.int16)
            wq = h.to(tl.float16, bitcast=True).to(tl.float32)
            exp_scale = tl.exp2((sc - 119).to(tl.float32))
        amax_w = tl.maximum(tl.max(tl.abs(wq), axis=1), 1e-12)
        sw_dyn = amax_w * (1.0 / 127.0)
        w_q = tl.minimum(tl.maximum(wq / sw_dyn[:, None], -127.0), 127.0)
        w_i8 = tl.extra.cuda.libdevice.float2int_rn(w_q).to(tl.int8)
        wsc = sw_dyn * exp_scale
        dot = tl.dot(xq, tl.trans(w_i8), out_dtype=tl.int32).to(tl.float32)
        acc += dot * (xsc[:, None] * wsc[None, :])
    tl.store(
        y_ptr + m[:, None] * sym + n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _w8a8_i8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = weight.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return y.view(*orig_shape, N)
    x_i8 = torch.empty((M, K), dtype=torch.int8, device=x.device)
    x_s = torch.empty((M, K // 32), dtype=torch.float32, device=x.device)
    groups = 8
    _quant_act_k32_i8_kernel[(M, triton.cdiv(K, groups * 32))](
        x2,
        x_i8,
        x_s,
        K,
        x2.stride(0),
        x_i8.stride(0),
        x_s.stride(0),
        1e-10,
        GROUPS=groups,
        num_warps=4,
    )
    block_m = 64 if M < 128 else 128
    block_n = 64
    num_warps = 4 if block_m == 64 else 8
    _w8a8_i8_linear_prefill_kernel[
        (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    ](
        x_i8,
        x_s,
        weight.view(torch.uint8),
        scale,
        y,
        M,
        N,
        K,
        x_i8.stride(0),
        x_s.stride(0),
        weight.stride(0),
        scale.stride(0),
        y.stride(0),
        HW_FP8=current_platform.has_device_capability(89),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=32,
        num_warps=num_warps,
        num_stages=3,
    )
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.view(*orig_shape, N)


@triton.jit
def _w8a16_linear_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    sxm,
    swn,
    ssn,
    sym,
    HW_FP8: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.arange(0, BLOCK_M)
    m_mask = m < M
    n_mask = n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(
            x_ptr + m[:, None] * sxm + k[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        b = tl.load(
            w_ptr + n[:, None] * swn + k[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        sc = tl.load(
            s_ptr
            + n[:, None] * ssn
            + (k0 // 32)
            + tl.arange(0, BLOCK_K // 32)[None, :],
            mask=n_mask[:, None],
            other=127,
        ).to(tl.int32)
        if HW_FP8:
            wq = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.exp2((sc - 127).to(tl.float32))
        else:
            bi = b.to(tl.int32)
            h = (((bi & 0x80) << 8) | ((bi & 0x7F) << 7)).to(tl.int16)
            wq = h.to(tl.float16, bitcast=True).to(tl.float32)
            scale = tl.exp2((sc - 119).to(tl.float32))
        wd = tl.reshape(wq, (BLOCK_N, BLOCK_K // 32, 32)) * scale[:, :, None]
        wd = tl.reshape(wd.to(tl.bfloat16), (BLOCK_N, BLOCK_K))
        acc = tl.dot(xt.to(tl.bfloat16), tl.trans(wd), acc)
    tl.store(
        y_ptr + m[:, None] * sym + n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = weight.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return y.view(*orig_shape, N)
    block_m = 16 if M <= 16 else 32
    block_n = 32
    _w8a16_linear_gemv_kernel[(triton.cdiv(N, block_n),)](
        x2,
        weight.view(torch.uint8),
        scale,
        y,
        M,
        N,
        K,
        x2.stride(0),
        weight.stride(0),
        scale.stride(0),
        y.stride(0),
        HW_FP8=current_platform.has_device_capability(89),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=256,
        num_warps=4,
        num_stages=3,
    )
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.view(*orig_shape, N)


class EmulationMxfp8LinearKernel(Mxfp8LinearKernel):
    """Software emulation fallback for MXFP8 (W8A16 decode GEMV + BF16 prefill)."""

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape
        scale_k = K // MXFP8_BLOCK_SIZE

        weight_scale = layer.weight_scale.data[:N, :scale_k].contiguous()

        import vllm.envs as envs

        # Grouped BMM layers (DeepSeek-V4.1 WO-A) keep the MXFP8 weight: the
        # model's o_proj runs them as a W8A16 grouped GEMM (half the weight
        # bytes of the bf16 copy, same math). Opt out: VLLM_WOA_W8A16=0.
        layer._w8a16_bmm = (
            getattr(layer, "is_bmm", False)
            and os.getenv("VLLM_WOA_W8A16", "1") == "1"
            and weight.dtype == torch.float8_e4m3fn
            and weight_scale.dtype == MXFP8_SCALE_DTYPE
            and K % 256 == 0
        )
        # Dense MXFP8 linear layers on emulation hosts (SM86/SM90): keep 1-byte
        # e4m3 weights + e8m0 scales instead of load-time BF16 expansion,
        # halving decode HBM traffic and saving 5-7 GiB VRAM/GPU on SM90.
        # Opt out: VLLM_MXFP8_W8A16_LINEAR=0.
        layer._w8a16_linear = (
            not layer._w8a16_bmm
            and os.getenv("VLLM_MXFP8_W8A16_LINEAR", "1") == "1"
            and weight.is_cuda
            and weight.dtype == torch.float8_e4m3fn
            and weight_scale.dtype == MXFP8_SCALE_DTYPE
            and N % 32 == 0
            and K % 256 == 0
        )
        if layer._w8a16_bmm and not getattr(EmulationMxfp8LinearKernel, "_w8a16_logged", False):
            EmulationMxfp8LinearKernel._w8a16_logged = True
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "MXFP8 grouped BMM %s kept as e4m3 for the W8A16 kernel", tuple(weight.shape)
            )
        if layer._w8a16_linear and not getattr(EmulationMxfp8LinearKernel, "_w8a16_lin_logged", False):
            EmulationMxfp8LinearKernel._w8a16_lin_logged = True
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "MXFP8 dense linear %s kept as e4m3 for the W8A16 Triton kernel", tuple(weight.shape)
            )
        if (
            envs.VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD
            and not layer._w8a16_bmm
            and not layer._w8a16_linear
        ):
            weight = dequant_mxfp8_to_bf16(weight.contiguous(), weight_scale)
        layer.weight = Parameter(weight.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(weight_scale, requires_grad=False)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        # Load-time dequant path: weights are already BF16/FP16 (>= 2-byte), so
        # run a plain linear -- no per-step dequant. (MXFP8 weights are 1-byte.)
        if weight.element_size() >= 2:
            output = torch.nn.functional.linear(x, weight.to(x.dtype), bias)
            return output.to(x.dtype)

        weight_scale = layer.weight_scale
        if weight_scale.dtype != MXFP8_SCALE_DTYPE:
            raise ValueError(
                f"Emulation backend requires {MXFP8_SCALE_DTYPE} "
                f"weight_scale dtype, got {weight_scale.dtype}."
            )
        if weight_scale.ndim != 2:
            raise ValueError(
                f"Emulation backend requires 2D weight_scale, "
                f"got {weight_scale.ndim}D. "
                f"Ensure process_weights_after_loading was called."
            )

        M = x.numel() // max(x.shape[-1], 1)
        if getattr(layer, "_w8a16_linear", False) and M <= _W8A16_MAX_GEMV_TOKENS:
            return _w8a16_linear(x, weight, weight_scale, bias)
        if (
            M >= _W8A8_MIN_PREFILL_TOKENS
            and _mxfp8_prefill_int8_enabled(x.device)
            and weight.dtype == torch.float8_e4m3fn
            and weight.shape[1] % MXFP8_BLOCK_SIZE == 0
        ):
            return _w8a8_i8_linear(x, weight, weight_scale, bias)

        # Prefill / large batch: dequant once per call and run cuBLAS linear.
        weight_bf16 = dequant_mxfp8_to_bf16(weight, weight_scale).to(x.dtype)
        output = torch.nn.functional.linear(x, weight_bf16, bias)
        return output.to(x.dtype)
