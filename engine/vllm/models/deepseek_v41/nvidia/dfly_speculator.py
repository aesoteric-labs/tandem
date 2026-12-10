# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 proposal over read-only DeepSeek-V4.1 target caches."""

from collections.abc import Callable
from copy import copy
from typing import Any, NamedTuple

import torch
from torch import nn

from vllm import envs
from vllm.compilation.backends import set_model_tag
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.kernel import MEGA_MOE_BACKENDS
from vllm.distributed import get_dp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.dfly_config import DFLY_SUPPORTED_KV_CACHE_DTYPES
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

from .dfly import DFlyDeepseekV41DraftModel, DFlyQuantConfig, dfly_dp_top_tokens
from .ops.dfly import (
    DFLY_KV_RECORDS,
    gather_dfly_context,
    map_dfly_replay_rows,
    prepare_dfly_inputs,
)

logger = init_logger(__name__)


class DFlyProposeInputs(NamedTuple):
    """The `propose` inputs a DFly query block is built from: the target step's
    results and per-request sampling state."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor
    # Copied to the speculator's fixed buffers, which graphs read.
    temperature: torch.Tensor
    seeds: torch.Tensor


class DFlyTargetContext:
    def __init__(self, target, draft, config):
        self.draft = draft
        self.target_metadata = None
        self.tables = None
        self.replay_layers = getattr(target.model, "decoder_replay_layers", None)
        self.sources = []
        self.indexers = []
        for kv_layer, index_layer in zip(
            draft.config.target_kv_layers, draft.config.target_index_layer
        ):
            source = target.model.layers[kv_layer].attn
            indexer = target.model.layers[index_layer].attn
            if not isinstance(source, DeepseekV4Attention) or not isinstance(
                indexer, DeepseekV4Attention
            ):
                raise ValueError("DFly2 requires native DeepSeek-V4.1 MLA")
            if indexer.indexer is None or indexer.topk_indices_buffer is None:
                raise ValueError("DFly2 index sources must run a target indexer")
            if source.compress_ratio != 1:
                raise ValueError("DFly2 requires ratio-1 target caches")
            if indexer.topk_snapshot is None:
                indexer.topk_snapshot = torch.full_like(indexer.topk_indices_buffer, -1)
            self.sources.append(source)
            self.indexers.append(indexer)
        context = draft.model.layers[0].attn.context
        self.source_rows = torch.full(
            (context.kv.shape[0],), -1, device=context.kv.device, dtype=torch.int64
        )

    def bind_tables(self, config, block_tables, block_sizes):
        groups = {
            name: gid
            for gid, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        self.tables = [
            [
                (
                    block_tables.input_block_tables[groups[name]],
                    block_sizes[groups[name]],
                )
                for name in (
                    source.compressed_cache_prefix,
                    source.swa_cache_layer.prefix,
                )
            ]
            for source in self.sources
        ]
        if self.source_rows.is_cuda:
            map_dfly_replay_rows(
                self.source_rows, self.source_rows[:0], out=self.source_rows
            )

    def validate_groups(self, config):
        names = {name for group in config.kv_cache_groups for name in group.layer_names}
        for source in self.sources:
            if (
                not {source.compressed_cache_prefix, source.swa_cache_layer.prefix}
                <= names
            ):
                raise ValueError(
                    "DFly2 target KV layers must have allocated cache groups"
                )

    def validate_storage(self):
        for source in self.sources:
            for cache in (
                source._compressed_kv_cache(),
                source.swa_cache_layer.kv_cache,
            ):
                if cache.dtype != torch.uint8 or cache.shape[-1] not in DFLY_KV_RECORDS:
                    raise ValueError(
                        "DFly2 requires DeepSeek-V4/V4.1 FP8 or NVFP4 target KV"
                    )

    def update_indices(self, active, source_rows, anchors, padded_batch):
        # Replay compacts target rows by a variable amount. Only this mapping
        # stays eager; the fixed-shape gathers run inside the draft graph.
        output = self.source_rows[:padded_batch]
        if self.target_metadata is None:
            output.fill_(-1)
            return
        replay = self.replay_layers
        replay_rows = (
            replay.replay_batch.rows
            if replay is not None and replay.replay_batch is not None
            else None
        )
        if replay_rows is not None:
            map_dfly_replay_rows(
                source_rows[: self.source_rows.numel()],
                replay_rows,
                out=self.source_rows,
            )
        else:
            output.copy_(source_rows[:padded_batch])

    def gather(self, active, anchors, batch):
        for i, (layer, source, indexer) in enumerate(
            zip(self.draft.model.layers, self.sources, self.indexers)
        ):
            context = layer.attn.context
            kv = context.kv[:batch]
            indices = context.indices[:batch]
            # Memory profiling precedes allocation of the target KV caches.
            if self.tables is None:
                indices.fill_(-1)
                kv.zero_()
                continue
            (compressed_table, compressed_block), (swa_table, swa_block) = self.tables[
                i
            ]
            topk = self.draft.config.index_topk
            for cache, table, block_size, offset, width, window in (
                (
                    source._compressed_kv_cache(),
                    compressed_table,
                    compressed_block,
                    0,
                    topk,
                    False,
                ),
                (
                    source.swa_cache_layer.kv_cache,
                    swa_table,
                    swa_block,
                    topk,
                    self.draft.config.sliding_window,
                    True,
                ),
            ):
                gather_dfly_context(
                    cache,
                    table,
                    block_size,
                    indexer.topk_snapshot,
                    self.source_rows,
                    anchors,
                    active,
                    kv,
                    indices,
                    offset=offset,
                    width=width,
                    window=window,
                    query_width=context.query_width if window else 0,
                )


class DFlyQueryModel(nn.Module):
    def __init__(self, model, draft_tokens, sample_fn, context, anchors):
        super().__init__()
        self.model = model
        self.sample_fn = sample_fn
        self.context = context
        self.register_buffer("anchors", anchors, persistent=False)
        self.register_buffer("draft_tokens", draft_tokens, persistent=False)
        self.query_width = model.model.query_width

    def forward(self, input_ids, positions, target_hidden, active):
        batch = active.shape[0]
        width = self.query_width
        self.context.gather(active, self.anchors, batch)
        embeddings = self.model.embed_input_ids(input_ids)
        previous_embedding = embeddings[::width].clone()
        embeddings[::width] = self.model.model.mtp_fusion(
            previous_embedding, target_hidden
        )
        hidden = self.model(input_ids, positions, embeddings).view(batch, width, -1)
        position = positions.view(batch, width)
        correction = self.model.model.hidden_correction
        block = hidden.new_empty((batch, width, correction.attention.head_dim))
        # Slot zero is part of the correction history even though it is not sampled.
        combined = correction.combine(hidden[:, 0], previous_embedding)
        block[:, 0] = correction.attention.block_kv(combined, position[:, 0])
        for slot in range(1, width):
            corrected = correction(
                hidden[:, slot],
                previous_embedding,
                position[:, slot],
                block,
                slot,
            )
            previous = self.sample_fn(slot - 1, corrected)
            self.draft_tokens[:batch, slot - 1] = torch.where(active, previous, -1)
            if slot + 1 < width:
                previous_embedding = self.model.embed_input_ids(previous)
        return self.draft_tokens[:batch]


class DeepseekV41DFlySpeculator(DraftModelSpeculator):
    """Self-contained DeepSeek-V4.1 DFly2 speculator for vLLM v0.31.0."""

    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in DFLY_SUPPORTED_KV_CACHE_DTYPES:
            raise ValueError(
                "DFly2 requires a DeepSeek-V4.1 packed FP8 or NVFP4 KV cache, "
                f"got {cache_dtype!r}"
            )
        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.kv_cache_dtype not in DFLY_SUPPORTED_KV_CACHE_DTYPES:
            raise ValueError(
                "DFly2 draft kv_cache_dtype must match the target's packed KV "
                f"layout, got {spec.kv_cache_dtype!r}"
            )
        kv_transfer = vllm_config.kv_transfer_config
        if kv_transfer is not None and kv_transfer.kv_connector not in (
            "DecodeBenchConnector",
            "NixlConnector",
            "MooncakeConnector",
        ):
            raise ValueError(
                "DFly2 supports PD disaggregation only with NixlConnector or "
                "MooncakeConnector"
            )
        if (
            vllm_config.lora_config is not None
            or vllm_config.parallel_config.use_ubatching
        ):
            raise ValueError("DFly2 does not support LoRA or microbatching")
        super().__init__(vllm_config, device)

        config = copy(super().attn_vllm_config)
        config.model_config = copy(self.draft_model_config)
        config.parallel_config = copy(vllm_config.parallel_config)
        config.parallel_config.enable_expert_parallel = (
            vllm_config.parallel_config.enable_expert_parallel
        )
        config.parallel_config.is_moe_model = True
        config.parallel_config.enable_eplb = False
        config.parallel_config.eplb_config = copy(config.parallel_config.eplb_config)
        config.parallel_config.eplb_config.num_redundant_experts = 0
        config.kernel_config = copy(config.kernel_config)
        if config.kernel_config.moe_backend in MEGA_MOE_BACKENDS:
            config.kernel_config.moe_backend = "auto"
        config.attention_config = copy(config.attention_config)
        config.attention_config.sparse_mla_force_mqa = True
        config.attention_config.use_non_causal = False
        if current_platform.is_device_capability_family(100):
            # DFlyAttention replaces the parent attention, but SM100's default
            # mega attention cannot be built over the BF16 draft wq_b.
            config.attention_config.backend = AttentionBackendEnum.FLASHMLA_SPARSE_DSV41
        config.compilation_config = copy(config.compilation_config)
        config.cache_config = vllm_config.cache_config
        config.quant_config = None
        self._draft_vllm_config = config

        self.num_query_per_req = self.num_speculative_steps + 1
        self.uses_mrope = getattr(self.draft_model_config, "uses_mrope", False)
        self.max_model_len_gpu = torch.tensor(
            self.max_model_len, dtype=torch.int32, device=device
        )
        self.target_hidden_states = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active_requests = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self.source_rows = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.mrope_positions = (
            torch.zeros(
                self.draft_model_config.mrope_num_dims,
                self.max_num_tokens,
                dtype=torch.int64,
                device=device,
            )
            if self.uses_mrope
            else None
        )
        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.query_model: DFlyQueryModel | None = None
        self.cudagraph_manager: CudaGraphManager | None = None
        self.reuse: DFlyTargetContext | None = None
        self._storage_validated = False

        parallel = config.parallel_config
        head_dtype = getattr(vllm_config.model_config, "head_dtype", None) or self.dtype
        self._use_dp_head = (
            parallel.enable_expert_parallel
            and parallel.tensor_parallel_size == 1
            and parallel.data_parallel_size > 1
            and parallel.data_parallel_size == parallel.data_parallel_size_local
            and not envs.VLLM_BATCH_INVARIANT
            and head_dtype in (torch.bfloat16, torch.float32)
        )

    @property
    def attn_vllm_config(self) -> VllmConfig:
        return self._draft_vllm_config

    def _sample_step(self, step: int, hidden: torch.Tensor) -> torch.Tensor:
        """The draft tokens at query offset `step + 1` of every row."""
        # The MoE draft synchronizes padded batch sizes, including idle ranks.
        # Large batches amortize the replicated head's bandwidth already.
        if (
            self._use_dp_head
            and self.draft_logits is None
            and hidden.shape[0] <= 16
            and hidden.shape[0] * self.dp_size <= 128
        ):
            return dfly_dp_top_tokens(
                hidden,
                self.model.lm_head.weight,
                self.model.logits_processor.org_vocab_size,
                self.model.logits_processor.head_dtype,
                get_dp_group(),
            )
        logits = self.model.compute_logits(hidden)
        if self.draft_logits is None:
            return logits.argmax(dim=-1)
        batch = hidden.shape[0]
        # Draws are keyed by the position before the predicted token.
        pos = self.anchors[:batch] + step
        sampled = gumbel_sample(
            logits,
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
        )
        if self.draft_watermarker is not None:
            sampled = self.draft_watermarker.sample(
                logits, sampled, self.idx_mapping[:batch], self.temperature
            )
        return sampled

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        config = self._draft_vllm_config
        hf_quant = getattr(
            self.draft_model_config.hf_config, "quantization_config", None
        )
        config.quant_config = (
            DFlyQuantConfig.from_config(hf_quant) if hf_quant else None
        )
        spec = self.vllm_config.speculative_config
        assert spec is not None
        if spec.quantization == "mxfp8":
            if not isinstance(config.quant_config, DFlyQuantConfig):
                raise ValueError("DFly2 correction MXFP8 requires native MXFP4 experts")
            config.quant_config.correction_fp8 = True
        with set_model_tag("dfly_head"):
            draft = get_model(
                vllm_config=config,
                model_config=self.draft_model_config,
                load_config=get_draft_load_config(config),
                prefix="dfly",
            )
        if not isinstance(draft, DFlyDeepseekV41DraftModel):
            raise TypeError("DFly2 requires DFlyDeepseekV41DraftModel")
        target = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        maybe_share_target_embed(draft, draft.model, target.model)
        head = get_target_lm_head(target_model, target)
        if head is not None:
            draft.lm_head = head
        if head is None or draft.model.embed_tokens is None:
            raise ValueError("DFly2 requires the target embedding and LM head")
        if (
            head.weight.dtype != torch.bfloat16
            or draft.model.embed_tokens.weight.dtype != torch.bfloat16
        ):
            raise ValueError("DFly2 shared embedding and LM head must be BF16")
        draft.logits_processor.head_dtype = self.vllm_config.model_config.head_dtype
        self.reuse = DFlyTargetContext(target, draft, config)
        self.query_model = DFlyQueryModel(
            draft, self.draft_tokens, self._sample_step, self.reuse, self.anchors
        )
        logger.info(
            "DeepSeek-V4.1 DFly2: %d layers, %d draft tokens, target KV/index %s/%s",
            len(draft.model.layers),
            self.num_speculative_steps,
            draft.config.target_kv_layers,
            draft.config.target_index_layer,
        )
        return draft

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        assert isinstance(self.reuse, DFlyTargetContext)
        self.reuse.validate_groups(kv_cache_config)
        block_sizes = getattr(
            block_tables, "kernel_block_sizes", block_tables.block_sizes
        )
        self.reuse.bind_tables(kv_cache_config, block_tables, block_sizes)
        self._storage_validated = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        width = self.num_query_per_req
        max_reqs = min(self.max_num_reqs, self.max_num_tokens // width)
        mode = (
            CUDAGraphMode.NONE
            if cudagraph_mode == CUDAGraphMode.NONE
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
        # Clamp scheduler_config.max_num_seqs so CudaGraphManager never captures
        # a batch larger than DFlyContext.kv's capacity.
        cg_config = copy(self._draft_vllm_config)
        cg_config.scheduler_config = copy(cg_config.scheduler_config)
        cg_config.scheduler_config.max_num_seqs = max_reqs
        self.cudagraph_manager = CudaGraphManager(
            cg_config,
            self.device,
            mode,
            decode_query_len=width,
        )

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        assert self.reuse is not None
        self.reuse.validate_storage()

        def create_forward_fn(
            desc: BatchExecutionDescriptor, warmup: bool
        ) -> Callable[[CUDAGraphMode], None]:
            count = desc.num_tokens
            batch = count // self.num_query_per_req
            self.block_tables.get_dummy_block_tables(batch)
            # An all-padding block: no KV reads, no draft logits writes.
            self._prepare_query(self._dummy_propose_inputs(), 0, batch)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), count, dtype=torch.int32)
                if self._draft_vllm_config.parallel_config.is_moe_model
                and self.dp_size > 1
                else None
            )

            def forward(cg_mode: CUDAGraphMode) -> None:
                self._run_query_model(count, None, {}, cg_mode, num_tokens_across_dp)

            return forward

        manager.capture(
            create_forward_fn, progress_bar_desc="Capturing DFly2 CUDA graphs"
        )

    def _dummy_propose_inputs(self) -> DFlyProposeInputs:
        """Placeholder inputs for dummy runs and capture; never read with `num_reqs=0`."""
        return DFlyProposeInputs(
            query_start_loc=self.input_buffers.query_start_loc,
            positions=self.input_buffers.positions,
            idx_mapping=self.idx_mapping,
            num_sampled=self.source_rows,
            num_rejected=self.source_rows,
            last_sampled=self.draft_tokens,
            last_hidden_states=self.target_hidden_states,
            temperature=self.temperature,
            seeds=self.seeds,
        )

    def _prepare_query(
        self,
        inputs: DFlyProposeInputs,
        num_reqs: int,
        padded_batch: int,
    ) -> None:
        """Fill the query block and draft source rows for `padded_batch` requests."""
        assert self.reuse is not None
        rope_state = getattr(getattr(self, "model_state", None), "rope_state", None)
        prepare_dfly_inputs(
            input_ids=self.input_buffers.input_ids,
            positions=self.input_buffers.positions,
            is_padding=self.input_buffers.is_padding,
            query_start_loc=self.input_buffers.query_start_loc,
            seq_lens=self.input_buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            mrope_positions=self.mrope_positions,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            mrope_delta=rope_state.prefill_delta.gpu if rope_state else None,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len_gpu,
            mask_token_id=self.model.config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=padded_batch,
        )
        self.reuse.update_indices(
            self.active_requests, self.source_rows, self.anchors, padded_batch
        )

    def _run_query_model(
        self,
        count: int,
        metadata: dict[str, Any] | None,
        slots: dict[str, torch.Tensor] | None,
        cg_mode: CUDAGraphMode,
        num_tokens_across_dp: torch.Tensor | None = None,
    ) -> None:
        assert self.query_model is not None
        batch = count // self.num_query_per_req
        positions = (
            self.input_buffers.positions[:count]
            if self.mrope_positions is None
            else self.mrope_positions[:, :count]
        )
        model_inputs = dict(
            input_ids=self.input_buffers.input_ids[:count],
            positions=positions,
            target_hidden=self.target_hidden_states[:batch],
            active=self.active_requests[:batch],
        )
        with set_forward_context(
            metadata,
            self._draft_vllm_config,
            num_tokens=count,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cg_mode,
            batch_descriptor=BatchDescriptor(num_tokens=count),
            slot_mapping=slots,
            is_padding=self.input_buffers.is_padding[:count],
        ):
            if cg_mode == CUDAGraphMode.PIECEWISE:
                assert self.cudagraph_manager is not None
                self.cudagraph_manager.run_pw_graph(self.query_model, model_inputs)
            else:
                self.query_model(**model_inputs)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        assert isinstance(self.reuse, DFlyTargetContext)
        self.reuse.target_metadata = (
            None if skip_attn_for_dummy_run else attn_metadata
        )
        batch = input_batch.num_reqs
        draft_dp_size = (
            self.dp_size if self._draft_vllm_config.parallel_config.is_moe_model else 1
        )
        if draft_dp_size == 1:
            dp_sync = None
        if dummy_run and dp_sync is not None:
            batch = min(batch, dp_sync.num_reqs)
        query_width = self.num_query_per_req
        count = batch * query_width
        batch_sync = None
        if dp_sync is not None:
            batch_sync, count = self._build_uniform_batch_dp_sync(
                dp_sync, batch, query_width
            )
        if count > self.max_num_tokens:
            raise ValueError("DFly2 query block exceeds max_num_batched_tokens")
        result = self.draft_tokens[:batch]
        if count == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        descriptor, batch_sync = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            batch,
            count,
            uniform_token_count=query_width,
            dp_size=draft_dp_size,
            dp_rank=self.dp_rank,
            need_eager=(
                is_profile
                or self.cudagraph_manager is None
                or (dummy_run and dp_sync is None)
            ),
            dp_sync=batch_sync,
        )
        padded_count = descriptor.num_tokens
        assert padded_count % query_width == 0
        padded_batch = padded_count // query_width
        if not dummy_run and not self._storage_validated:
            self.reuse.validate_storage()
            self._storage_validated = True

        if dummy_run:
            inputs, num_reqs = self._dummy_propose_inputs(), 0
        else:
            inputs = DFlyProposeInputs(
                query_start_loc=input_batch.query_start_loc,
                positions=input_batch.positions,
                idx_mapping=input_batch.idx_mapping,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                last_hidden_states=last_hidden_states,
                temperature=temperature,
                seeds=seeds,
            )
            num_reqs = batch
        self._prepare_query(inputs, num_reqs, padded_batch)

        if descriptor.cg_mode == CUDAGraphMode.FULL:
            # The inputs, anchors, and source rows above fill the persistent
            # buffers the graph reads.
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(descriptor)
        else:
            self._run_query_model(
                padded_count,
                None,
                {},
                descriptor.cg_mode,
                batch_sync.num_tokens_across_dp if batch_sync is not None else None,
            )
        return result
