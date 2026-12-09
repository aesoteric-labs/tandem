"""Bit-exact parity and CUDA-graph capture tests for SM80/SM86 software E4M3FN
fused quantization kernels (_f32_to_e4m3fn_u8, _quant_gather, _silu_clamp_quant)."""

import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.quantization.utils import moe_w2_cubit as cb


@triton.jit
def _cvt_probe_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    x = tl.load(x_ptr + off, mask=m, other=0.0)
    tl.store(out_ptr + off, cb._f32_to_e4m3fn_u8(x), mask=m)


def test_f32_to_e4m3fn_u8_exhaustive():
    u16 = torch.arange(65536, dtype=torch.int32, device="cuda")
    f_bf16 = (u16 << 16).view(torch.float32)
    f_fp16 = u16.to(torch.uint16).view(torch.float16).float()
    exps = torch.arange(115, 138, dtype=torch.int32, device="cuda")
    mhi = torch.arange(0, 256, dtype=torch.int32, device="cuda")
    mlo = torch.tensor([0, 1, 0x3FFF, 0x4000, 0x4001, 0x7FFF],
                       dtype=torch.int32, device="cuda")
    vals = [f_bf16, f_fp16]
    for sgn in (0, -2147483648):
        grid = (exps[:, None, None] << 23) | (mhi[None, :, None] << 15) | mlo[None, None, :]
        vals.append((grid.reshape(-1) | sgn).view(torch.float32))
    special = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), float("nan"),
         448.0, -448.0, 448.0001, 464.0, 480.0,
         2.0**-10, 2.0**-9, 3.0 * 2.0**-10, 5.0 * 2.0**-10,
         15.0 * 2.0**-10, 2.0**-6],
        dtype=torch.float32, device="cuda",
    )
    vals.append(special)
    x_all = torch.cat(vals)
    out_sw = torch.empty(x_all.numel(), dtype=torch.uint8, device="cuda")
    _cvt_probe_kernel[(triton.cdiv(x_all.numel(), 1024),)](
        x_all, out_sw, x_all.numel(), BLOCK=1024)
    out_pt = x_all.to(torch.float8_e4m3fn).view(torch.uint8)
    mism = int((out_sw != out_pt).sum().item())
    assert mism == 0, f"_f32_to_e4m3fn_u8 had {mism} mismatches out of {x_all.numel()}"


def test_quant_gather_and_silu_clamp_quant_parity():
    torch.manual_seed(0)
    H, I, top_k, limit = 512, 256, 8, 7.0
    for T, slots in [(1, 16), (4, 40), (8, 80)]:
        x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 3.0
        x[0, :32] = 0.0
        x[0, 32:64] = -0.0
        x[0, 64:96] = 1e-12
        n_routes = T * top_k
        sorted_ids = torch.full((slots,), n_routes, dtype=torch.int32, device="cuda")
        sorted_ids[:n_routes] = torch.randperm(n_routes, dtype=torch.int32, device="cuda")

        # Reference: unfused _quant_a32 + _gather_a_kernel
        xq = torch.zeros((T + 1, H), dtype=torch.float8_e4m3fn, device="cuda")
        xs = torch.zeros((T + 1, H // 32), dtype=torch.float32, device="cuda")
        cb._quant_a32(x, xq[:T], xs[:T], 32)
        a1_ref = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device="cuda")
        as1_ref = torch.empty((slots, H // 32), dtype=torch.float32, device="cuda")
        cb._gather_a_kernel[(slots,)](
            sorted_ids, xq.view(torch.int32), xs,
            a1_ref.view(torch.int32), as1_ref, n_routes, top_k, T,
            H // 4, H // 32, BLOCK_W=1024, BLOCK_S=triton.next_power_of_2(H // 32),
            num_warps=4)

        # Fused _quant_gather (uses SW_E4M3=True on SM80/SM86, native on SM89+)
        a1_fus = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device="cuda")
        as1_fus = torch.empty((slots, H // 32), dtype=torch.float32, device="cuda")
        cb._quant_gather(sorted_ids, x, a1_fus, as1_fus, n_routes, top_k, H)

        # Also force SW_E4M3=True explicitly so SM89+ CI still tests the software path
        a1_sw = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device="cuda")
        as1_sw = torch.empty((slots, H // 32), dtype=torch.float32, device="cuda")
        cb._quant_gather_kernel[(slots,)](
            sorted_ids, x, a1_sw.view(torch.uint8), as1_sw, n_routes, top_k, H,
            x.stride(0), 1e-10, 448.0, GROUPS=32, UE8M0=False, SW_E4M3=True,
            num_warps=4)

        assert torch.equal(a1_ref.view(torch.uint8), a1_fus.view(torch.uint8))
        assert torch.equal(as1_ref.view(torch.uint32), as1_fus.view(torch.uint32))
        assert torch.equal(a1_ref.view(torch.uint8), a1_sw.view(torch.uint8))
        assert torch.equal(as1_ref.view(torch.uint32), as1_sw.view(torch.uint32))

        # SiLU + clamp + quant parity
        c13 = torch.randn(slots, 2 * I, dtype=torch.bfloat16, device="cuda") * 4.0
        c13[0, :32] = 0.0
        c13[0, 32:64] = 20.0
        c13[0, 64:96] = -20.0
        act = torch.empty((slots, I), dtype=torch.bfloat16, device="cuda")
        a2_ref = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device="cuda")
        as2_ref = torch.empty((slots, I // 32), dtype=torch.float32, device="cuda")
        cb._silu_and_mul_clamp_fp32(act, c13, limit)
        cb._quant_a32(act, a2_ref, as2_ref, 32)

        a2_fus = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device="cuda")
        as2_fus = torch.empty((slots, I // 32), dtype=torch.float32, device="cuda")
        cb._silu_clamp_quant(c13, a2_fus, as2_fus, limit)

        a2_sw = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device="cuda")
        as2_sw = torch.empty((slots, I // 32), dtype=torch.float32, device="cuda")
        cb._silu_clamp_quant_kernel[(slots, triton.cdiv(I, 256))](
            c13, a2_sw.view(torch.uint8), as2_sw, I, c13.stride(0),
            a2_sw.stride(0), as2_sw.stride(0), limit, 1e-10, 448.0,
            GROUPS=8, UE8M0=False, SW_E4M3=True, num_warps=4)

        assert torch.equal(a2_ref.view(torch.uint8), a2_fus.view(torch.uint8))
        assert torch.equal(as2_ref.view(torch.uint32), as2_fus.view(torch.uint32))
        assert torch.equal(a2_ref.view(torch.uint8), a2_sw.view(torch.uint8))
        assert torch.equal(as2_ref.view(torch.uint32), as2_sw.view(torch.uint32))


def test_cuda_graph_capture():
    """Verify both fused kernels capture and replay cleanly in a CUDA graph."""
    torch.manual_seed(1)
    T, slots, H, I, top_k, limit = 2, 24, 512, 256, 8, 7.0
    x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
    sorted_ids = torch.full((slots,), T * top_k, dtype=torch.int32, device="cuda")
    sorted_ids[:T * top_k] = torch.arange(T * top_k, dtype=torch.int32, device="cuda")
    a1 = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device="cuda")
    as1 = torch.empty((slots, H // 32), dtype=torch.float32, device="cuda")
    c13 = torch.randn(slots, 2 * I, dtype=torch.bfloat16, device="cuda")
    a2 = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device="cuda")
    as2 = torch.empty((slots, I // 32), dtype=torch.float32, device="cuda")

    # Eager reference
    cb._quant_gather(sorted_ids, x, a1, as1, T * top_k, top_k, H)
    cb._silu_clamp_quant(c13, a2, as2, limit)
    a1_ref, as1_ref = a1.clone(), as1.clone()
    a2_ref, as2_ref = a2.clone(), as2.clone()

    a1.zero_()
    as1.zero_()
    a2.zero_()
    as2.zero_()

    s = torch.cuda.Stream()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        cb._quant_gather(sorted_ids, x, a1, as1, T * top_k, top_k, H)
        cb._silu_clamp_quant(c13, a2, as2, limit)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(a1.view(torch.uint8), a1_ref.view(torch.uint8))
    assert torch.equal(as1.view(torch.uint32), as1_ref.view(torch.uint32))
    assert torch.equal(a2.view(torch.uint8), a2_ref.view(torch.uint8))
    assert torch.equal(as2.view(torch.uint32), as2_ref.view(torch.uint32))


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    test_f32_to_e4m3fn_u8_exhaustive()
    test_quant_gather_and_silu_clamp_quant_parity()
    test_cuda_graph_capture()
    print(f"PASS: SM{torch.cuda.get_device_capability()} fused quant parity + CUDA graph capture")


if __name__ == "__main__":
    main()
