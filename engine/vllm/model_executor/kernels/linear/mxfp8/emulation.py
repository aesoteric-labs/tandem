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

        if (
            getattr(layer, "_w8a16_linear", False)
            and x.numel() // max(x.shape[-1], 1) <= _W8A16_MAX_GEMV_TOKENS
        ):
            return _w8a16_linear(x, weight, weight_scale, bias)

        # Prefill / large batch: dequant once per call and run cuBLAS linear.
        weight_bf16 = dequant_mxfp8_to_bf16(weight, weight_scale).to(x.dtype)
        output = torch.nn.functional.linear(x, weight_bf16, bias)
        return output.to(x.dtype)
