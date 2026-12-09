"""Unit tests for DeepSeek-V4.1 Layer-20 CED prompt skip guards and early-exit."""

import os
from types import SimpleNamespace

import numpy as np
import torch

from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState


def _make_state(*, swa_bounded_replay=True, pp=1, dcp=1, sp=False, aux=(), env="1"):
    os.environ["VLLM_TANDEM_CED_PROMPT_SKIP"] = env
    text_cfg = SimpleNamespace(
        kv_source_layer_ids=[2, 8, 14, 20],
        num_hidden_layers=40,
        sliding_window=128,
        hidden_size=5120,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=16384),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(text_config=text_cfg),
            dtype=torch.bfloat16,
            is_multimodal_model=False,
            enable_prompt_embeds=False,
            max_model_len=262144,
            uses_mrope=False,
            uses_xdrope_dim=0,
            multimodal_config=None,
            get_inputs_embeds_size=lambda: 5120,
        ),
        cache_config=SimpleNamespace(swa_bounded_replay=swa_bounded_replay),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
        ),
        speculative_config=None,
    )
    text_model = SimpleNamespace(
        use_sequence_parallel=sp,
        aux_hidden_state_layers=aux,
        _ced_skip_after_layer=None,
    )
    vl_model = SimpleNamespace(
        token_lookback_depth=0,
        language_model=SimpleNamespace(model=text_model),
    )
    state = DeepseekV41ModelState(
        vllm_config=vllm_config,
        model=vl_model,
        encoder_cache=None,
        device=torch.device("cpu"),
    )
    return state, text_model


def _make_batch(
    *,
    idx,
    prefill_len,
    computed,
    scheduled,
    is_prefilling,
    num_draft_tokens=0,
    decode_graph_eligible=False,
):
    n = len(idx)
    return SimpleNamespace(
        num_reqs=n,
        idx_mapping_np=np.array(idx, dtype=np.intp),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_computed_prefill_tokens_np=np.array(computed, dtype=np.int32),
        num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
        is_prefilling_np=np.array(is_prefilling, dtype=bool),
        num_draft_tokens=num_draft_tokens,
        decode_graph_eligible=decode_graph_eligible,
    )


def main() -> None:
    # 1) Enabled by default with exact margin = (40 - 1 - 20) * 128 = 2432
    state, text_model = _make_state()
    assert state._ced_skip_enabled is True
    assert state._ced_last_kv_layer == 20
    assert state._ced_skip_margin == 2432

    # Register two requests: req 0 normal, req 1 asks for prompt_logprobs
    state._needs_prompt_logprobs_np[0] = False
    state._needs_prompt_logprobs_np[1] = True

    # 2) Pure non-final prefill chunk with remaining >= 2432 -> SKIP!
    b_skip = _make_batch(
        idx=[0],
        prefill_len=[44000],
        computed=[0],
        scheduled=[16384],
        is_prefilling=[True],
    )
    assert state._should_ced_skip(b_skip) is True

    # Exact boundary remaining == 2432 -> SKIP
    b_exact = _make_batch(
        idx=[0],
        prefill_len=[18816],  # 16384 + 2432
        computed=[0],
        scheduled=[16384],
        is_prefilling=[True],
    )
    assert state._should_ced_skip(b_exact) is True

    # Remaining == 2431 (< margin) -> DO NOT SKIP
    b_under = _make_batch(
        idx=[0],
        prefill_len=[18815],
        computed=[0],
        scheduled=[16384],
        is_prefilling=[True],
    )
    assert state._should_ced_skip(b_under) is False

    # Final chunk (remaining == 0) -> DO NOT SKIP
    b_final = _make_batch(
        idx=[0],
        prefill_len=[44000],
        computed=[32768],
        scheduled=[11232],
        is_prefilling=[True],
    )
    assert state._should_ced_skip(b_final) is False

    # Mixed prefill + decode -> DO NOT SKIP
    b_mixed = _make_batch(
        idx=[0, 2],
        prefill_len=[44000, 100],
        computed=[0, 100],
        scheduled=[16384, 1],
        is_prefilling=[True, False],
    )
    assert state._should_ced_skip(b_mixed) is False

    # Request needing prompt_logprobs -> DO NOT SKIP
    b_logprobs = _make_batch(
        idx=[1],
        prefill_len=[44000],
        computed=[0],
        scheduled=[16384],
        is_prefilling=[True],
    )
    assert state._should_ced_skip(b_logprobs) is False

    # Draft tokens present or decode_graph_eligible -> DO NOT SKIP
    b_draft = _make_batch(
        idx=[0],
        prefill_len=[44000],
        computed=[0],
        scheduled=[16384],
        is_prefilling=[True],
        num_draft_tokens=3,
    )
    assert state._should_ced_skip(b_draft) is False
    b_dg = _make_batch(
        idx=[0],
        prefill_len=[44000],
        computed=[0],
        scheduled=[1],
        is_prefilling=[True],
        decode_graph_eligible=True,
    )
    assert state._should_ced_skip(b_dg) is False

    # prepare_dummy_inputs always clears _ced_skip_after_layer
    text_model._ced_skip_after_layer = 20
    state.prepare_dummy_inputs(1, 32)
    assert text_model._ced_skip_after_layer is None

    # 3) Config disable guards
    assert _make_state(env="0")[0]._ced_skip_enabled is False
    assert _make_state(swa_bounded_replay=False)[0]._ced_skip_enabled is False
    assert _make_state(pp=2)[0]._ced_skip_enabled is False
    assert _make_state(dcp=2)[0]._ced_skip_enabled is False
    assert _make_state(sp=True)[0]._ced_skip_enabled is False
    assert _make_state(aux=(38,))[0]._ced_skip_enabled is False

    # 4) Verify DeepseekV4Model.forward skips layer 20 FFN + layers 21..39 when armed
    from unittest.mock import patch
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model

    calls: list[tuple[int, bool]] = []

    class _FakeLayer:
        def __init__(self, idx: int):
            self.idx = idx

        def __call__(
            self,
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            engram_hashes,
            engram_mask,
            *,
            capture_previous_aux=False,
            mega_gate_metadata=None,
            skip_ffn=False,
        ):
            calls.append((self.idx, skip_ffn))
            return hidden_states, hidden_states, None, None, None, None

    dummy_model = object.__new__(DeepseekV4Model)
    dummy_model.config = SimpleNamespace(hidden_size=16)
    dummy_model.engram_hash = None
    dummy_model.use_mega_moe = False
    dummy_model.use_sequence_parallel = False
    dummy_model.start_layer = 0
    dummy_model.end_layer = 40
    dummy_model.layers = [_FakeLayer(i) for i in range(40)]
    dummy_model.aux_hidden_state_layers = ()
    dummy_model._ced_skip_after_layer = 20
    dummy_model.embed_input_ids = lambda ids: torch.ones(
        (ids.shape[0], 16), dtype=torch.bfloat16
    )

    fake_pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    with (
        patch(
            "vllm.models.deepseek_v41.nvidia.model.get_pp_group",
            return_value=fake_pp,
        ),
        patch(
            "vllm.models.deepseek_v41.nvidia.model.is_forward_context_available",
            return_value=True,
        ),
    ):
        out = dummy_model.forward(
            input_ids=torch.zeros(8, dtype=torch.long),
            positions=torch.arange(8, dtype=torch.long),
            intermediate_tensors=None,
        )

    assert dummy_model._ced_skip_after_layer is None
    assert out.shape == (8, 16)
    assert out.dtype == torch.bfloat16
    assert torch.count_nonzero(out) == 0
    assert calls == [(i, i == 20) for i in range(21)]

    print("PASS: DeepSeek-V4.1 Layer-20 CED prompt skip guards, margins, and forward early-exit")


if __name__ == "__main__":
    main()
