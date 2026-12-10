# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek-V4.1 DFly2 config, overlays, and Triton kernels."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms.interface import DeviceCapability


def _make_target_and_draft_dicts():
    text = dict(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=40,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=128,
        o_lora_rank=32,
        o_groups=1,
        moe_intermediate_size=256,
        n_routed_experts=384,
        num_experts_per_tok=6,
        n_shared_experts=1,
        hidden_act="silu",
        swiglu_limit=10.0,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        topk_method="noaux_tc",
        routed_scaling_factor=1.5,
        rms_norm_eps=1e-20,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        sliding_window=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        max_position_embeddings=1048576,
        rope_theta=10000,
        compress_rope_theta=160000,
        rope_parameters=dict(
            rope_type="yarn",
            rope_theta=10000,
            factor=16,
            beta_fast=32,
            beta_slow=1,
            original_max_position_embeddings=65536,
        ),
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    )
    target = dict(
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        dtype="bfloat16",
        text_config=text,
    )
    draft = deepcopy(target)
    draft["architectures"] = ["DFlyDeepseekV41DraftModel"]
    draft["dfly_config"] = dict(
        block_size=6,
        causal_block=False,
        target_kv_layers=[28, 32, 36],
        target_index_layers=[28, 32, 36],
        index_topk=512,
        mask_token_id=255,
        mtp_fusion="slot0",
        dense_dtype="bfloat16",
        rope=dict(
            theta=160000, original_seq_len=65536, factor=16, beta_fast=32, beta_slow=1
        ),
        hidden_correction=dict(intermediate_size=128),
        attentive_correction=dict(
            source_layer=-1,
            block_keys=True,
            block_mode="gated",
            block_kv_in="hidden_embed",
            max_block_slots=16,
        ),
    )
    return target, draft


@pytest.fixture
def checkpoint_configs(tmp_path):
    target, draft = _make_target_and_draft_dicts()
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    target_path.mkdir()
    draft_path.mkdir()
    (target_path / "config.json").write_text(json.dumps(target))
    (draft_path / "config.json").write_text(json.dumps(draft))
    return target_path, draft_path


def _patch_cuda_arch(monkeypatch, major: int, minor: int):
    from vllm.models.deepseek_v41 import dfly_config

    fake_platform = SimpleNamespace(
        is_cuda=lambda: True,
        get_device_capability=lambda device_id=0: DeviceCapability(major, minor),
    )
    monkeypatch.setattr(dfly_config, "current_platform", fake_platform)


def _build_vllm_config(paths, *, method="dfly2", parallel_options=None, **spec_options):
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
        VllmConfig,
    )

    target, draft = paths
    model_config = ModelConfig(
        model=str(target),
        dtype="bfloat16",
        max_model_len=1024,
        skip_tokenizer_init=True,
        enforce_eager=True,
    )
    parallel_config = ParallelConfig(**(parallel_options or {}))
    spec_kwargs = dict(
        model=str(draft),
        target_model_config=model_config,
        target_parallel_config=parallel_config,
        **spec_options,
    )
    if method is not None:
        spec_kwargs["method"] = method
    spec_config = SpeculativeConfig(**spec_kwargs)
    return VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype="fp8"),
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=128,
            max_model_len=1024,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=spec_config,
    )


# ---------------------------------------------------------------------------
# CPU / config / overlay / Triton AOT tests (zero GPU memory)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["dfly", "dfly2", None])
def test_speculative_config_dfly_and_autodetect(checkpoint_configs, monkeypatch, method):
    from vllm.v1.core.kv_cache_utils import _uses_trailing_mtp_layers
    from vllm.v1.worker.gpu.spec_decode.speculator import _target_feeds_hc_residual

    _patch_cuda_arch(monkeypatch, 8, 6)
    config = _build_vllm_config(checkpoint_configs, method=method)
    spec = config.speculative_config
    assert spec is not None
    assert spec.use_dfly()
    assert spec.use_eagle()
    assert not spec.uses_draft_kv_cache()
    assert spec.parallel_drafting
    assert spec.num_speculative_tokens == 5
    assert spec.max_num_new_slots_for_drafting == 5
    assert not _target_feeds_hc_residual(config)
    assert not _uses_trailing_mtp_layers(config)

    draft_hf = spec.draft_model_config.hf_config
    assert draft_hf.architectures == ["DFlyDeepseekV41DraftModel"]
    assert (
        draft_hf.num_hidden_layers,
        draft_hf.n_routed_experts,
        draft_hf.num_experts_per_tok,
    ) == (3, 128, 3)
    assert draft_hf.num_nextn_predict_layers == 0
    assert draft_hf.engram_layer_ids == []
    assert spec.draft_model_config.get_num_experts() == 128
    assert spec.draft_model_config.get_num_experts_per_tok() == 3
    assert spec.draft_model_config.get_num_layers(spec.draft_parallel_config) == 3
    assert config.model_config.hf_config.n_routed_experts == 384


@pytest.mark.parametrize(
    "change,match",
    [
        ({"block_size": 17}, "block_size"),
        ({"target_index_layers": [28, 32, 35]}, "index-source"),
        ({"target_kv_layers": [14, 32, 36]}, "ratio-1"),
        ({"causal_block": True}, "noncausal"),
        ({"dense_dtype": "float8"}, "BF16 dense"),
    ],
)
def test_derive_dfly_config_rejects_incompatible(
    checkpoint_configs, monkeypatch, change, match
):
    _patch_cuda_arch(monkeypatch, 9, 0)
    path = checkpoint_configs[1] / "config.json"
    data = json.loads(path.read_text())
    data["dfly_config"].update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        _build_vllm_config(checkpoint_configs)


def test_b6_requires_five_proposals(checkpoint_configs, monkeypatch):
    _patch_cuda_arch(monkeypatch, 12, 0)
    with pytest.raises(ValueError, match="block_size - 1"):
        _build_vllm_config(checkpoint_configs, num_speculative_tokens=6)


def test_dfly_requires_separate_draft_model(checkpoint_configs, monkeypatch):
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

    _patch_cuda_arch(monkeypatch, 8, 6)
    target, _ = checkpoint_configs
    model_config = ModelConfig(
        model=str(target),
        dtype="bfloat16",
        max_model_len=1024,
        skip_tokenizer_init=True,
        enforce_eager=True,
    )
    with pytest.raises(ValueError, match="separate draft model"):
        SpeculativeConfig(
            method="dfly2",
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.parametrize(
    "cap,supported",
    [
        ((8, 6), True),
        ((8, 9), True),
        ((9, 0), True),
        ((10, 0), True),
        ((12, 0), True),
        ((8, 0), False),
        ((7, 5), False),
    ],
)
def test_supported_cuda_arches(checkpoint_configs, monkeypatch, cap, supported):
    _patch_cuda_arch(monkeypatch, *cap)
    if supported:
        cfg = _build_vllm_config(checkpoint_configs)
        assert cfg.speculative_config.use_dfly()
    else:
        with pytest.raises(NotImplementedError, match="SM86"):
            _build_vllm_config(checkpoint_configs)


@pytest.mark.parametrize(
    "kv_dtype,valid",
    [
        (None, True),
        ("auto", True),
        ("fp8", True),
        ("fp8_e4m3", True),
        ("fp8_ds_mla", True),
        ("nvfp4_ds_mla", True),
        ("bfloat16", False),
    ],
)
def test_dfly_kv_cache_dtype_validation(
    checkpoint_configs, monkeypatch, kv_dtype, valid
):
    _patch_cuda_arch(monkeypatch, 8, 6)
    extra = {} if kv_dtype is None else {"kv_cache_dtype": kv_dtype}
    if valid:
        cfg = _build_vllm_config(checkpoint_configs, **extra)
        assert cfg.speculative_config.use_dfly()
    else:
        with pytest.raises(ValueError, match="packed KV layout"):
            _build_vllm_config(checkpoint_configs, **extra)


def test_speculator_init_dispatches_dfly2(checkpoint_configs, monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import init_speculator

    _patch_cuda_arch(monkeypatch, 8, 6)
    cfg = _build_vllm_config(
        checkpoint_configs,
        parallel_options={"data_parallel_size": 8, "enable_expert_parallel": True},
    )
    speculator = init_speculator(cfg, torch.device("cpu"))
    assert type(speculator).__name__ == "DeepseekV41DFlySpeculator"
    parallel = speculator.attn_vllm_config.parallel_config
    assert parallel.data_parallel_size == 8
    assert parallel.tensor_parallel_size == 1
    assert parallel.enable_expert_parallel
    assert parallel.is_moe_model
    assert not parallel.enable_eplb
    assert speculator.num_query_per_req == 6
    assert speculator.hidden_size == 128  # collapsed target hidden, not 4x HC residual


def test_registry_resolves_dfly_draft_model():
    from vllm.model_executor.models.registry import ModelRegistry

    assert "DFlyDeepseekV41DraftModel" in ModelRegistry.get_supported_archs()


def test_moe_w2_cubit_excludes_dfly_layers(monkeypatch):
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit as cb

    monkeypatch.setenv("VLLM_MOE_W2", "1")
    monkeypatch.setenv("VLLM_MOE_W2_NUM_LAYERS", "40")
    monkeypatch.setattr(cb, "_cutoff_cache", 40)

    # Backbone layer 0 is admitted; dfly layers are always excluded even under backbone tag.
    assert cb.is_w2_layer("model.layers.0.ffn.experts")
    assert not cb.is_w2_layer("dfly.model.layers.0.ffn.experts")
    assert not cb.is_w2_layer("spec.dfly.model.layers.2.ffn.experts")

    # Under dfly_head tag, even an unprefixed layer is excluded regardless of VLLM_MOE_W2_DRAFT.
    monkeypatch.setenv("VLLM_MOE_W2_DRAFT", "1")
    with set_model_tag("dfly_head"):
        assert not cb.is_w2_layer("model.layers.0.ffn.experts")
        assert not cb.is_w2_layer("dfly.model.layers.0.ffn.experts")


def test_tandem_files_and_serve_script(tmp_path):
    repo = Path(__file__).resolve().parent.parent
    engine_dir = repo / "engine"
    entries = [
        line.strip()
        for line in (engine_dir / "TANDEM_FILES").read_text().splitlines()
        if line.strip()
    ]
    assert len(entries) == len(set(entries)), "Duplicate entries in TANDEM_FILES"
    missing = [p for p in entries if not (engine_dir / p).is_file()]
    assert not missing, f"Missing files listed in TANDEM_FILES: {missing}"

    serve = repo / "tools" / "tandem_serve.sh"
    res = subprocess.run(["bash", "-n", str(serve)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Dry-run tandem_serve.sh with stubbed binaries to check DFly2 CLI arguments.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_venv_bin = tmp_path / "venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    vllm_stub = fake_venv_bin / "vllm"
    vllm_stub.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
    vllm_stub.chmod(0o755)
    nvsmi_stub = fake_bin / "nvidia-smi"
    nvsmi_stub.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$*\" in\n"
        "  *memory.total*) echo 49140 ;;\n"
        "  *compute_cap*) echo 8.6 ;;\n"
        "esac\n"
    )
    nvsmi_stub.chmod(0o755)
    fake_model = tmp_path / "model"
    fake_model.mkdir()
    (fake_model / "config.json").write_text('{"tandem": {}}\n')

    env = dict(
        os.environ,
        PATH=f"{fake_bin}:{os.environ['PATH']}",
        VENV=str(tmp_path / "venv"),
        MODEL=str(fake_model),
        BASE_GB="28",
        STEP_T="36",
        SPEC_METHOD="dfly2",
        SPEC_MODEL="/models/DS-V4.1-Flash-DFly2-B6",
    )
    res = subprocess.run(["bash", str(serve)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    args = res.stdout.splitlines()
    spec_idx = args.index("--speculative-config")
    spec_json = json.loads(args[spec_idx + 1])
    assert spec_json == {
        "method": "dfly2",
        "model": "/models/DS-V4.1-Flash-DFly2-B6",
        "num_speculative_tokens": 5,
    }
    comp_idx = args.index("--compilation-config")
    comp_json = json.loads(args[comp_idx + 1])
    for sz in (18, 30, 36):
        assert sz in comp_json["cudagraph_capture_sizes"]


@pytest.mark.parametrize("arch", [86, 90, 120])
def test_triton_aot_compile_dfly_kernels(arch):
    """Compile all DFly2 Triton kernels offline to PTX/CUBIN on CPU (zero VRAM)."""
    import triton
    import triton.language as real_tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.language.extra import libdevice as real_tldevice

    from vllm.models.deepseek_v4.common.ops import fp8_compat
    from vllm.models.deepseek_v41.nvidia.ops import dfly as dfly_ops

    def _as_jit(fn):
        if hasattr(fn, "arg_names"):
            return fn
        return triton.jit(fn)

    target = GPUTarget("cuda", arch, 32)
    orig_sw = dfly_ops.SW_FP8
    orig_tl = dfly_ops.tl
    orig_tldevice = dfly_ops.tldevice
    orig_triton = dfly_ops.triton
    orig_e4m3 = dfly_ops.e4m3_u8_to_f32
    orig_fp8_tl = fp8_compat.tl
    try:
        # In CPU-only containers, vllm.triton_utils uses stub placeholders.
        # Bind real Triton compiler primitives so AOT compilation verifies
        # every kernel all the way through PTX/CUBIN generation.
        dfly_ops.tl = real_tl
        dfly_ops.tldevice = real_tldevice
        dfly_ops.triton = triton
        fp8_compat.tl = real_tl
        dfly_ops.e4m3_u8_to_f32 = _as_jit(fp8_compat.e4m3_u8_to_f32)
        # SM86 must compile with USE_SW_FP8=True and emit no float8e4nv instructions.
        for record in (288, 528, 584):
            src = ASTSource(
                fn=_as_jit(dfly_ops._gather_context),
                signature={
                    "cache": "*u8",
                    "block_table": "*i32",
                    "topk": "*i32",
                    "source_rows": "*i64",
                    "anchors": "*i64",
                    "active": "*i1",
                    "output": "*bf16",
                    "indices": "*i32",
                },
                constexprs={
                    "CACHE_STRIDE": 32 * record,
                    "CACHE_BLOCK": 32,
                    "NUM_BLOCKS": 16,
                    "RECORD": record,
                    "TABLE_STRIDE": 8,
                    "TABLE_ROWS": 4,
                    "TABLE_COLS": 8,
                    "TOPK_STRIDE": 512,
                    "TOPK_ROWS": 16,
                    "OUTPUT_STRIDE": 646,
                    "INDEX_STRIDE": 768,
                    "WIDTH": 128,
                    "QUERY_WIDTH": 6,
                    "TAIL": 128,
                    "TAIL_BLOCK": 128,
                    "OFFSET": 512,
                    "WINDOW": True,
                    "USE_SW_FP8": arch < 89,
                },
            )
            compiled = triton.compile(src, target=target)
            assert compiled.asm["ptx"]
            if arch < 89:
                assert "e4m3" not in compiled.asm["ptx"]

        # Block context attention (Q_ROWS = 6 * 64 = 384, BF16 tl.dot) + reduce.
        partial_src = ASTSource(
            fn=_as_jit(dfly_ops._context_attention_partial),
            signature={
                "query": "*bf16",
                "keys": "*bf16",
                "indices": "*i32",
                "partial": "*fp32",
            },
            constexprs={
                "Q_ROWS": 6 * 64,
                "WIDTH": 646,
                "KEY_ROWS": 4 * 646,
                "INDEX_STRIDE": 768,
                "PARTS": 11,
                "BLOCK_H": 16,
                "BLOCK_K": 64,
            },
        )
        assert triton.compile(partial_src, target=target).asm["ptx"]

        reduce_src = ASTSource(
            fn=_as_jit(dfly_ops._context_attention_reduce),
            signature={"partial": "*fp32", "sink": "*fp32", "output": "*bf16"},
            constexprs={"HEADS": 64, "PARTS": 11, "BLOCK_P": 16},
        )
        assert triton.compile(reduce_src, target=target).asm["ptx"]

        # Causal block attention, norm_concat, map_replay_rows, vocab_argmax, prepare_inputs.
        block_src = ASTSource(
            fn=_as_jit(dfly_ops._block_attention),
            signature={
                "query": "*bf16",
                "keys": "*bf16",
                "context": "*bf16",
                "gate": "*bf16",
                "gate_bias": "*fp32",
                "rel_bias": "*fp32",
                "sink": "*fp32",
                "output": "*bf16",
            },
            constexprs={
                "KEY_STRIDE": 6 * 512,
                "HEADS": 64,
                "DIM": 512,
                "SLOT": 5,
                "BIAS_STRIDE": 16,
                "BLOCK": 8,
            },
        )
        assert triton.compile(block_src, target=target).asm["ptx"]

        norm_src = ASTSource(
            fn=_as_jit(dfly_ops._norm_concat),
            signature={
                "hidden": "*bf16",
                "embedding": "*bf16",
                "hidden_weight": "*bf16",
                "embed_weight": "*bf16",
                "output": "*bf16",
            },
            constexprs={
                "HIDDEN_STRIDE": 5120,
                "EMBED_STRIDE": 5120,
                "DIM": 5120,
                "EPS": 1e-20,
                "BLOCK": 8192,
            },
        )
        assert triton.compile(norm_src, target=target).asm["ptx"]

        map_src = ASTSource(
            fn=_as_jit(dfly_ops._map_replay_rows),
            signature={
                "source": "*i64",
                "replay": "*i64",
                "output": "*i64",
                "R": "i32",
            },
            constexprs={"N": 16, "BLOCK": 16},
        )
        assert triton.compile(map_src, target=target).asm["ptx"]

        vocab_p_src = ASTSource(
            fn=_as_jit(dfly_ops._vocab_argmax_partial),
            signature={"logits": "*bf16", "candidates": "*fp32"},
            constexprs={
                "VOCAB": 129280,
                "STRIDE": 129280,
                "START": 0,
                "SPLITS": 32,
                "BLOCK": 4096,
            },
        )
        assert triton.compile(vocab_p_src, target=target).asm["ptx"]

        vocab_f_src = ASTSource(
            fn=_as_jit(dfly_ops._vocab_argmax_finish),
            signature={"candidates": "*fp32", "output": "*i64"},
            constexprs={"BATCH": 4, "RANK": 0, "WORLD": 8, "SPLITS": 4, "BLOCK": 32},
        )
        assert triton.compile(vocab_f_src, target=target).asm["ptx"]

        prep_src = ASTSource(
            fn=_as_jit(dfly_ops._prepare_dfly_inputs_kernel),
            signature={
                "input_ids_ptr": "*i32",
                "positions_ptr": "*i64",
                "is_padding_ptr": "*i1",
                "query_start_loc_ptr": "*i32",
                "seq_lens_ptr": "*i32",
                "active_ptr": "*i1",
                "source_rows_ptr": "*i64",
                "anchors_ptr": "*i64",
                "hidden_out_ptr": "*bf16",
                "hidden_out_stride": "i64",
                "mrope_ptr": "*i64",
                "mrope_stride": "i64",
                "draft_idx_mapping_ptr": "*i32",
                "out_temperature_ptr": "*fp32",
                "out_seeds_ptr": "*i64",
                "target_query_start_loc_ptr": "*i32",
                "target_positions_ptr": "*i64",
                "idx_mapping_ptr": "*i32",
                "num_sampled_ptr": "*i32",
                "num_rejected_ptr": "*i32",
                "last_sampled_ptr": "*i64",
                "last_sampled_stride": "i64",
                "hidden_in_ptr": "*bf16",
                "hidden_in_stride": "i64",
                "mrope_delta_ptr": "*i32",
                "temperature_ptr": "*fp32",
                "seeds_ptr": "*i64",
                "max_model_len_ptr": "*i32",
                "mask_token_id": "i32",
                "hidden_size": "i32",
                "num_reqs": "i32",
                "padded_batch": "i32",
            },
            constexprs={
                "QUERY_WIDTH": 6,
                "QUERY_BLOCK": 8,
                "MROPE_DIMS": 0,
                "HAS_MROPE_DELTA": False,
                "HIDDEN_BLOCK": 1024,
            },
        )
        assert triton.compile(prep_src, target=target).asm["ptx"]
    finally:
        dfly_ops.SW_FP8 = orig_sw
        dfly_ops.tl = orig_tl
        dfly_ops.tldevice = orig_tldevice
        dfly_ops.triton = orig_triton
        dfly_ops.e4m3_u8_to_f32 = orig_e4m3
        fp8_compat.tl = orig_fp8_tl


# ---------------------------------------------------------------------------
# Live CUDA numerical parity tests (run on SM86/SM89/SM90/SM100/SM120 GPUs)
# ---------------------------------------------------------------------------

_NEED_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for DFly2 Triton kernels"
)


def _dense_sparse_attn_ref(
    query: torch.Tensor,
    keys: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor,
    query_width: int,
) -> torch.Tensor:
    """Reference BF16 sparse attention in FP64 matching flash_mla_sparse_fwd."""
    num_tokens, heads, dim = query.shape
    batch = num_tokens // query_width
    q = query.view(batch, query_width, heads, dim).double()
    flat_keys = keys.view(-1, dim).double()
    out = torch.zeros_like(q)
    for b in range(batch):
        idx = indices[b]
        valid_mask = (idx >= 0) & (idx < flat_keys.shape[0])
        if not valid_mask.any():
            continue
        k = flat_keys[idx[valid_mask].long()]
        scores = torch.einsum("whd,kd->whk", q[b], k) * (dim**-0.5)
        s = sink[:heads].double()[None, :, None].expand(query_width, -1, 1)
        probs = torch.softmax(torch.cat((scores, s), dim=-1), dim=-1)[..., :-1]
        out[b] = torch.einsum("whk,kd->whd", probs, k)
    return out.view(num_tokens, heads, dim).bfloat16()


@_NEED_CUDA
@pytest.mark.parametrize(
    "batch,heads,query_width",
    [(1, 8, 1), (2, 16, 1), (1, 8, 6), (2, 16, 6), (2, 64, 6)],
)
@torch.inference_mode()
def test_dfly_block_context_attention_matches_reference(batch, heads, query_width):
    from vllm.models.deepseek_v41.nvidia.ops.dfly import dfly_block_context_attention

    torch.manual_seed(34)
    context_width = 640
    kv_stride = context_width + query_width
    query = torch.randn(
        batch * query_width, heads, 512, device="cuda", dtype=torch.bfloat16
    )
    keys = torch.randn(batch, kv_stride, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(batch * kv_stride, device="cuda", dtype=torch.int32).view(
        batch, kv_stride
    )
    if query_width == 1:
        indices = indices[:, :context_width].contiguous()
    indices[:, ::7] = -1
    sink = torch.linspace(-12, 12, max(8, heads), device="cuda", dtype=torch.float32)

    expected = _dense_sparse_attn_ref(query, keys, indices, sink, query_width)
    actual = dfly_block_context_attention(query, keys, indices, sink, query_width)
    torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.02)

    indices[-1].fill_(-1)
    keys[-1].fill_(float("nan"))
    actual = dfly_block_context_attention(query, keys, indices, sink, query_width)
    assert torch.count_nonzero(actual[-query_width:]) == 0
    if batch > 1:
        torch.testing.assert_close(
            actual[:-query_width], expected[:-query_width], atol=0.015, rtol=0.02
        )

    query.fill_(-20)
    keys.fill_(5)
    indices.fill_(-1)
    indices[:, 0] = torch.arange(batch, device="cuda", dtype=torch.int32) * kv_stride
    sink.fill_(float("-inf"))
    actual = dfly_block_context_attention(query, keys, indices, sink, query_width)
    torch.testing.assert_close(actual, torch.full_like(query, 5), atol=0, rtol=0)


@_NEED_CUDA
@pytest.mark.parametrize("record", [288, 528, 584])
@pytest.mark.parametrize("replay", [False, True])
@torch.inference_mode()
def test_gather_dfly_context_all_records(record, replay):
    from vllm.models.deepseek_v41.common.ops.cache_utils import (
        quantize_and_insert_k_cache,
    )
    from vllm.models.deepseek_v41.nvidia.ops.dfly import gather_dfly_context

    device = "cuda"
    block_size = 16
    stride = block_size * record + 128
    storage = torch.empty(
        stride + block_size * record, device=device, dtype=torch.uint8
    )
    cache = storage.as_strided((2, block_size, record), (stride, record, 1))
    torch.manual_seed(42)
    if record == 288:
        cache.copy_(torch.randint(256, cache.shape, device=device, dtype=torch.uint8))
        cache[..., 256:] = torch.randint_like(cache[..., 256:], 0x20, 0x50)
    else:
        latent = torch.randn(32, 512, device=device, dtype=torch.bfloat16)
        quantize_and_insert_k_cache(
            latent,
            cache,
            torch.arange(32, device=device),
            block_size=block_size,
            bytes_per_token=record,
        )
    before = cache.clone()
    if record == 288:
        e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
        packed = before[:, :, :256].long()
        nibbles = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        values = e2m1[nibbles & 7] * (1 - 2 * (nibbles >> 3))
        scales = before[:, :, 256:].contiguous().view(torch.float8_e4m3fn).float()
        expected = (values * scales.repeat_interleave(16, -1)).to(torch.bfloat16)
        expected = expected.reshape(32, 512)
    elif record == 528:
        fp8 = before[:, :, :512].contiguous().view(torch.float8_e4m3fn).float()
        scales = torch.exp2(before[:, :, 512:].float() - 127).repeat_interleave(32, -1)
        expected = (fp8 * scales).to(torch.bfloat16).reshape(32, 512)
    else:
        pages = before.reshape(2, -1)
        data = pages[:, : block_size * 576].reshape(2, block_size, 576)
        fp8 = data[:, :, :448].contiguous().view(torch.float8_e4m3fn).float()
        scales = pages[:, block_size * 576 :].reshape(2, block_size, 8)[:, :, :7]
        scales = torch.exp2(scales.float() - 127).repeat_interleave(64, -1)
        tail = data[:, :, 448:].contiguous().view(torch.bfloat16)
        expected = torch.cat(((fp8 * scales).to(torch.bfloat16), tail), -1).reshape(
            32, 512
        )

    tables = torch.tensor(
        [[9, 9, 9], [1, 0, 9], [0, 1, 9], [0, 1, 9]], device=device, dtype=torch.int32
    )[1:, :2]
    topk = torch.tensor(
        [[9, 9, 9, 9], [0, 15, 16, 18], [2, -1, 32, 3]],
        device=device,
        dtype=torch.int32,
    )
    rows = torch.tensor([99, 1, 2, 100], device=device)[1:]
    replay_rows = None
    if replay:
        rows = torch.tensor([37, 108, 100], device=device)
        replay_rows = torch.tensor([30, 37, 108], device=device)
    anchors = torch.tensor([18, 3, 16], device=device)
    active = torch.tensor([True, True, False], device=device)
    output = torch.full((3, 14, 512), 17, device=device, dtype=torch.bfloat16)
    indices = torch.full((3, 128), 17, device=device, dtype=torch.int32)
    for offset, window, qw in ((0, False, 0), (4, True, 6)):
        gather_dfly_context(
            cache,
            tables,
            block_size,
            topk,
            rows,
            anchors,
            active,
            output,
            indices,
            offset=offset,
            width=4,
            window=window,
            replay_rows=replay_rows,
            query_width=qw,
        )
    expected_positions = [
        [16, 31, 0, -1, 30, 31, 0, 1],
        [2, -1, -1, -1, -1, 0, 1, 2],
        [-1] * 8,
    ]
    expected_output = torch.zeros_like(output[:, :8])
    expected_indices = torch.full_like(indices, -1)
    for req, positions in enumerate(expected_positions):
        for col, physical in enumerate(positions):
            if physical >= 0:
                expected_output[req, col] = expected[physical]
                expected_indices[req, col] = req * 14 + col
        if active[req]:
            expected_indices[req, 8:14] = req * 14 + torch.arange(
                8, 14, device=device, dtype=torch.int32
            )
    torch.testing.assert_close(output[:, :8], expected_output, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(cache, before, rtol=0, atol=0)
    assert (output[:, 8:] == 17).all()


@_NEED_CUDA
@pytest.mark.parametrize(
    "batch,heads,width,slot", [(1, 8, 6, 1), (4, 16, 6, 5), (2, 8, 16, 15)]
)
@torch.inference_mode()
def test_dfly_block_attention_parity(batch, heads, width, slot):
    from vllm.models.deepseek_v41.nvidia.ops.dfly import dfly_block_attention

    torch.manual_seed(17)
    q = torch.randn(batch, heads, 512, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(batch, width, 512, device="cuda", dtype=torch.bfloat16)
    keys[:, slot + 1 :] = float("nan")
    context = torch.randn_like(q)
    gate = torch.randn(batch, heads, device="cuda", dtype=torch.bfloat16)
    gate_bias = torch.randn(heads, 16, device="cuda", dtype=torch.float32)
    rel_bias = torch.randn_like(gate_bias)
    sink = torch.linspace(-20, 20, heads, device="cuda", dtype=torch.float32)

    actual = dfly_block_attention(
        q, keys, context, gate, gate_bias, rel_bias, sink, slot
    )
    kv = keys[:, : slot + 1].double()
    scores = torch.einsum("bhd,bkd->bhk", q.double(), kv) / 512**0.5
    scores += rel_bias[:, : slot + 1].flip(-1).double()
    scores = torch.cat((scores, sink[None, :, None].expand(batch, -1, -1)), -1)
    probs = scores.softmax(-1)[..., :-1]
    block_read = torch.einsum("bhk,bkd->bhd", probs, kv)
    g = (gate.double() + gate_bias[:, slot].double()).tanh()
    expected = (context.double() + g[..., None] * block_read).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.008)


@_NEED_CUDA
@torch.inference_mode()
def test_dfly_norm_concat_prepare_inputs_and_vocab_argmax():
    from vllm.models.deepseek_v41.nvidia.ops.dfly import (
        dfly_norm_concat,
        dfly_vocab_argmax_finish,
        dfly_vocab_argmax_partial,
        map_dfly_replay_rows,
        prepare_dfly_inputs,
    )

    device = torch.device("cuda")
    torch.manual_seed(17)

    hidden = torch.randn(4, 6, 128, device=device, dtype=torch.bfloat16)[:, 1]
    embedding = torch.randn(4, 129, device=device, dtype=torch.bfloat16)[:, 1:]
    w_h = torch.randn(128, device=device, dtype=torch.bfloat16)
    w_e = torch.randn(128, device=device, dtype=torch.bfloat16)

    def _norm(x, w, eps):
        xf = x.float()
        return (
            xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w
        ).bfloat16()

    expected_nc = torch.cat(
        (_norm(hidden, w_h, 1e-20), _norm(embedding, w_e, 1e-20)), -1
    )
    actual_nc = dfly_norm_concat(hidden, embedding, w_h, w_e, 1e-20)
    torch.testing.assert_close(actual_nc, expected_nc, atol=0, rtol=0)

    max_reqs, max_tokens, hidden_size, padded_batch, qw = 8, 64, 16, 5, 6
    target_qsl = torch.tensor([0, 4, 8, 9], dtype=torch.int32, device=device)
    target_positions = torch.tensor(
        [10, 11, 12, 13, 100, 101, 102, 103, 50], dtype=torch.int64, device=device
    )
    num_rejected = torch.tensor([1, 0, 0], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([2, 4, 0], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([5, 1, 6], dtype=torch.int32, device=device)
    last_sampled = (
        torch.arange(max_reqs, device=device, dtype=torch.int64).view(max_reqs, 1)
        + 1000
    )
    last_hidden = torch.randn(9, hidden_size, dtype=torch.bfloat16, device=device)
    temperature = torch.rand(max_reqs, device=device) + 0.5
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device) + 17
    out = dict(
        input_ids=torch.full((max_tokens,), -7, dtype=torch.int32, device=device),
        positions=torch.full((max_tokens,), -7, dtype=torch.int64, device=device),
        is_padding=torch.full((max_tokens,), False, dtype=torch.bool, device=device),
        query_start_loc=torch.full(
            (max_reqs + 1,), -7, dtype=torch.int32, device=device
        ),
        seq_lens=torch.full((max_reqs,), -7, dtype=torch.int32, device=device),
        active=torch.full((max_reqs,), True, dtype=torch.bool, device=device),
        source_rows=torch.full((max_reqs,), -7, dtype=torch.int64, device=device),
        anchors=torch.full((max_reqs,), -7, dtype=torch.int64, device=device),
        target_hidden_out=torch.randn(
            max_reqs, hidden_size, dtype=torch.bfloat16, device=device
        ),
        mrope_positions=None,
        draft_idx_mapping=torch.full((max_reqs,), -7, dtype=torch.int32, device=device),
        out_temperature=torch.zeros(max_reqs, dtype=torch.float32, device=device),
        out_seeds=torch.zeros(max_reqs, dtype=torch.int64, device=device),
    )
    prepare_dfly_inputs(
        **out,
        target_query_start_loc=target_qsl,
        target_positions=target_positions,
        idx_mapping=idx_mapping,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        last_sampled=last_sampled,
        target_hidden=last_hidden,
        mrope_delta=None,
        temperature=temperature,
        seeds=seeds,
        max_model_len=torch.tensor(106, dtype=torch.int32, device=device),
        mask_token_id=255,
        query_width=qw,
        num_reqs=3,
        padded_batch=padded_batch,
    )
    assert out["active"][:padded_batch].tolist() == [True, False, False, False, False]
    assert out["draft_idx_mapping"][:padded_batch].tolist() == [5, -1, -1, -1, -1]
    assert out["input_ids"][:qw].tolist() == [1005, 255, 255, 255, 255, 255]
    assert out["positions"][:qw].tolist() == [13, 14, 15, 16, 17, 18]
    assert out["query_start_loc"][: padded_batch + 1].tolist() == [
        i * qw for i in range(padded_batch + 1)
    ]

    replay = torch.tensor([0, 3, 6, 9], device=device, dtype=torch.int64)
    src = torch.tensor([-1, 0, 2, 3, 9, 10], device=device, dtype=torch.int64)
    mapped = map_dfly_replay_rows(src, replay)
    assert mapped.tolist() == [-1, 0, -1, 1, 3, -1]

    world, batch, vocab = 2, 4, 8199
    logits = torch.randn(world * batch, vocab, device=device, dtype=torch.bfloat16)
    logits[0].fill_(float("nan"))
    logits[1].fill_(float("-inf"))
    logits[2, 7] = logits[2, -1] = float("inf")
    shard_size = (vocab + world - 1) // world
    candidates = torch.cat(
        [
            dfly_vocab_argmax_partial(
                logits[:, r * shard_size : min((r + 1) * shard_size, vocab)],
                r * shard_size,
                shard_size,
            )
            for r in range(world)
        ],
        dim=0,
    )
    actual_top = torch.cat(
        [dfly_vocab_argmax_finish(candidates, batch, r, world) for r in range(world)]
    )
    expected_top = torch.where(
        torch.isnan(logits).all(-1),
        torch.zeros(world * batch, device=device, dtype=torch.int64),
        torch.nan_to_num(logits.float(), nan=float("-inf")).argmax(dim=-1),
    )
    torch.testing.assert_close(actual_top, expected_top, atol=0, rtol=0)
