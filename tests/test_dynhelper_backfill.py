"""Unit tests for _DynHelper transient-yield protection, empty-slot backfill,
and batched publish_batch/unpublish_batch synchronization (CPU-only)."""

import contextlib
import os
import threading
import types

import numpy as np
import torch

from vllm.model_executor.layers.quantization.utils import moe_w2_cpu
from vllm.model_executor.layers.quantization.utils.moe_w2_helper import Helper


class _FakeEvent:
    def __init__(self):
        self.records = 0
        self.syncs = 0

    def record(self, stream=None):
        self.records += 1

    def synchronize(self):
        self.syncs += 1


class _FakeStream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class _FakeStore:
    def __init__(self, slot_bytes=16, rowmaps=None):
        self.slot_bytes = slot_bytes
        self._rowmaps = rowmaps
        self.requested = []

    def rows_for(self, pairs):
        self.requested.append(list(pairs))
        return [
            torch.full((self.slot_bytes,), (li * 13 + ei) & 0xFF, dtype=torch.uint8)
            for li, ei in pairs
        ]


class _FakeBTier:
    def __init__(self, n_layers, n_experts, n_slots, rowmaps=None):
        self.dev = torch.device("cpu")
        self._lock = threading.Lock()
        self._mirror = torch.full((n_layers, n_experts), -1, dtype=torch.int32)
        self._transient = torch.zeros(n_slots, dtype=torch.bool)
        self._store = _FakeStore(rowmaps=rowmaps)


class _FakeHelper:
    """Exercises real Helper.publish_batch / unpublish_batch logic on CPU."""

    def __init__(self, n_layers, n_experts, pool_rows, initial_map):
        self.dev = torch.device("cpu")
        self.pool_rows = pool_rows
        self.pool = torch.zeros((pool_rows, 16), dtype=torch.uint8)
        self.row_of = dict(initial_map)
        used = set(self.row_of.values())
        self.free_rows = [r for r in range(pool_rows - 1, -1, -1) if r not in used]
        self.hmap = [
            torch.full((n_experts + 1,), pool_rows, dtype=torch.int32)
            for _ in range(n_layers)
        ]
        for (i, e), r in self.row_of.items():
            self.hmap[i][e] = r
        self.fill_stream = _FakeStream()
        self.load_calls = 0
        self.sync_load_calls = 0

    def load_row(self, row, src):
        self.pool[row].copy_(src)
        self.load_calls += 1

    def sync_loads(self):
        self.sync_load_calls += 1

    publish = Helper.publish
    publish_batch = Helper.publish_batch
    unpublish = Helper.unpublish
    unpublish_batch = Helper.unpublish_batch


@contextlib.contextmanager
def _patch_cuda_for_cpu():
    orig_device = torch.cuda.device
    orig_stream = torch.cuda.stream
    orig_stream_cls = torch.cuda.Stream
    orig_event_cls = torch.cuda.Event
    orig_zeros = torch.zeros

    @contextlib.contextmanager
    def _noop_ctx(*args, **kwargs):
        yield

    def _cpu_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_zeros(*args, **kwargs)

    torch.cuda.device = _noop_ctx
    torch.cuda.stream = _noop_ctx
    torch.cuda.Stream = lambda *a, **kw: _FakeStream()
    torch.cuda.Event = lambda *a, **kw: _FakeEvent()
    torch.zeros = _cpu_zeros
    try:
        yield
    finally:
        torch.cuda.device = orig_device
        torch.cuda.stream = orig_stream
        torch.cuda.Stream = orig_stream_cls
        torch.cuda.Event = orig_event_cls
        torch.zeros = orig_zeros


def _make_dyn(
    n_layers=2,
    n_experts=8,
    n_slots=16,
    pool_rows=6,
    initial_map=None,
    fb=None,
    rank_entries=None,
    rowmaps=None,
    env=None,
):
    if initial_map is None:
        initial_map = {(0, 1): 0, (0, 2): 1, (1, 1): 2, (1, 2): 3}
    if fb is None:
        fb = [0] * n_layers
    keys = list(range(n_layers))
    bt = _FakeBTier(n_layers, n_experts, n_slots, rowmaps=rowmaps)
    hlp = _FakeHelper(n_layers, n_experts, pool_rows, initial_map)

    own = torch.zeros((n_layers, n_experts), dtype=torch.int32)
    for (i, e) in initial_map:
        own[i, e] = 1
    moe_w2_cpu._S.g_own = own
    moe_w2_cpu._S.g_cnt = torch.zeros((n_layers, n_experts), dtype=torch.int32)
    moe_w2_cpu._S.glob = torch.zeros(8, dtype=torch.int64)

    saved_env = {}
    if env:
        for k, v in env.items():
            saved_env[k] = os.environ.get(k)
            os.environ[k] = str(v)
    try:
        dyn = moe_w2_cpu._DynHelper(
            bt, keys, hlp, fb, rank_entries=rank_entries, start_thread=False
        )
        # Replace pinned cnt_h with plain CPU tensor for non-CUDA environments
        dyn.cnt_h = torch.zeros((n_layers, n_experts), dtype=torch.int32)
    finally:
        for k, old in saved_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    return dyn, bt, hlp


def test_transient_staging_does_not_evict_helper():
    """(i) Transient main-GPU prefill staging slots must NOT yield helper experts."""
    with _patch_cuda_for_cpu():
        dyn, bt, hlp = _make_dyn(
            pool_rows=4,
            initial_map={(0, 1): 0, (0, 2): 1, (1, 1): 2, (1, 2): 3},
        )
        # Simulate prefill staging ALL four helper experts into transient main slots
        with bt._lock:
            for slot, (li, ei) in enumerate([(0, 1), (0, 2), (1, 1), (1, 2)]):
                bt._mirror[li, ei] = slot
                bt._transient[slot] = True

        dyn._pass(1.0)
        assert dyn.yields == 0, f"expected 0 yields for transient slots, got {dyn.yields}"
        assert dyn.evicts == 0
        assert len(hlp.row_of) == 4
        assert len(hlp.free_rows) == 0
        assert (dyn.own[0, 1], dyn.own[0, 2], dyn.own[1, 1], dyn.own[1, 2]) == (1, 1, 1, 1)


def test_permanent_promotion_does_yield_from_helper():
    """(ii) Permanent non-transient promotion on main GPU MUST yield from helper."""
    with _patch_cuda_for_cpu():
        dyn, bt, hlp = _make_dyn(
            pool_rows=4,
            initial_map={(0, 1): 0, (0, 2): 1, (1, 1): 2, (1, 2): 3},
            env={"VLLM_MOE_W2_HELPER_BACKFILL": "0"},
        )
        with bt._lock:
            # (0, 1) promoted permanently (transient=False), (0, 2) staged transiently (transient=True)
            bt._mirror[0, 1] = 5
            bt._transient[5] = False
            bt._mirror[0, 2] = 6
            bt._transient[6] = True

        dyn._pass(1.0)
        assert dyn.yields == 1
        assert dyn.evicts == 1
        assert dyn.own[0, 1] == 0 and dyn.busy[0, 1]
        assert dyn.own[0, 2] == 1 and not dyn.busy[0, 2]
        assert len(dyn.pending) == 1

        # Advance step sequence by 2 so pending eviction retires cleanly
        moe_w2_cpu._S.glob[0] = 2 << 7
        syncs_before = hlp.fill_stream.syncs
        dyn._pass(1.0)
        assert not dyn.pending
        assert not dyn.busy[0, 1]
        assert (0, 1) not in hlp.row_of
        assert int(hlp.hmap[0][1]) == hlp.pool_rows
        assert len(hlp.free_rows) == 1
        assert hlp.fill_stream.syncs == syncs_before + 1


def test_empty_slot_backfill_without_thrashing():
    """(iii) Empty helper slots backfill even when delta == 0, honoring rank,
    rowmaps, non-transient main residency, and stopping cleanly at capacity."""
    with _patch_cuda_for_cpu():
        # 2 layers x 6 experts, fb = [0, 0] (never), pool_rows = 6, starts with 1 held
        # Global static ranking favors (1, 5), (0, 4), (1, 3), (0, 3), (1, 2), (0, 2)
        rank_entries = [
            (-100, 1, 5),
            (-90, 0, 4),
            (-80, 1, 3),
            (-70, 0, 3),
            (-60, 1, 2),
            (-50, 0, 2),
            (-40, 1, 4),
            (-30, 0, 5),
        ]
        # Expert (1, 3) is unpinned (rmap = -1) so backfill must skip it cleanly
        rowmaps = {
            0: np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
            1: np.array([0, 1, 2, -1, 4, 5], dtype=np.int32),
        }
        dyn, bt, hlp = _make_dyn(
            n_layers=2,
            n_experts=6,
            n_slots=12,
            pool_rows=6,
            initial_map={(0, 1): 0},
            fb=[0, 0],
            rank_entries=rank_entries,
            rowmaps=rowmaps,
            env={"VLLM_MOE_W2_HELPER_FILL": "2", "VLLM_MOE_W2_HELPER_BACKFILL": "3"},
        )
        # Put (0, 4) permanently on main GPU (must NOT be backfilled)
        # Put (1, 5) transiently on main GPU (allowed on helper!)
        with bt._lock:
            bt._mirror[0, 4] = 2
            bt._transient[2] = False
            bt._mirror[1, 5] = 3
            bt._transient[3] = True
        # Give (0, 5) a higher live score than static rank so score beats rank
        dyn.score[0, 5] = 10.0

        # Tick 1 (delta == 0): backfill budget = 3 -> picks (0, 5) [score 10],
        # then static-rank order skipping (0, 4) [main non-transient] and (1, 3) [unpinned]:
        # (1, 5), (0, 3).
        dyn._pass(1.0)
        assert dyn.evicts == 0
        assert dyn.backfills == 3
        assert dyn.loads == 3
        assert len(hlp.row_of) == 4
        assert len(hlp.free_rows) == 2
        assert {(0, 1), (0, 5), (1, 5), (0, 3)} == set(hlp.row_of.keys())
        assert (0, 4) not in hlp.row_of
        assert (1, 3) not in hlp.row_of
        assert dyn.cold_skips == 0  # backfill pre-filters unpinned experts

        # Tick 2 (delta == 0): fills remaining 2 free rows with (1, 2) and (0, 2)
        dyn._pass(1.0)
        assert dyn.evicts == 0
        assert dyn.backfills == 5
        assert len(hlp.row_of) == 6
        assert len(hlp.free_rows) == 0
        assert {(0, 1), (0, 5), (1, 5), (0, 3), (1, 2), (0, 2)} == set(hlp.row_of.keys())

        # Tick 3 (delta == 0, full): no-op, zero loads, zero evictions, no thrashing
        loads_before = dyn.loads
        syncs_before = hlp.fill_stream.syncs
        dyn._pass(1.0)
        assert dyn.loads == loads_before
        assert dyn.evicts == 0
        assert hlp.fill_stream.syncs == syncs_before


def test_backfill_stops_cleanly_when_no_eligible_experts_remain():
    """Backfill must not spin or fail when free_rows > eligible experts."""
    with _patch_cuda_for_cpu():
        # 1 layer x 3 experts: e=0 is fb (never), e=1 is permanent on main, e=2 is eligible
        dyn, bt, hlp = _make_dyn(
            n_layers=1,
            n_experts=3,
            n_slots=4,
            pool_rows=4,
            initial_map={},
            fb=[0],
            env={"VLLM_MOE_W2_HELPER_BACKFILL": "4"},
        )
        with bt._lock:
            bt._mirror[0, 1] = 0
            bt._transient[0] = False

        dyn._pass(1.0)
        assert set(hlp.row_of.keys()) == {(0, 2)}
        assert len(hlp.free_rows) == 3

        # Next tick: 3 free rows remain, 0 eligible experts -> clean no-op
        loads_before = dyn.loads
        syncs_before = hlp.fill_stream.syncs
        dyn._pass(1.0)
        assert dyn.loads == loads_before
        assert hlp.fill_stream.syncs == syncs_before


def test_batched_publish_and_unpublish_sync_once():
    """(iv) publish_batch and unpublish_batch each perform exactly ONE
    fill_stream.synchronize() per _pass() tick regardless of batch size."""
    with _patch_cuda_for_cpu():
        dyn, bt, hlp = _make_dyn(
            n_layers=2,
            n_experts=8,
            n_slots=16,
            pool_rows=10,
            initial_map={(0, 1): 0, (0, 2): 1, (1, 1): 2, (1, 2): 3},
            fb=[0, 0],
            env={"VLLM_MOE_W2_HELPER_BACKFILL": "6"},
        )
        # Backfill 6 empty rows in ONE tick -> expect exactly 1 fill_stream.synchronize()
        syncs0 = hlp.fill_stream.syncs
        dyn._pass(1.0)
        assert dyn.loads == 6
        assert len(hlp.row_of) == 10
        assert hlp.fill_stream.syncs == syncs0 + 1

        # Permanently promote 4 held experts on main GPU -> yields 4 experts
        with bt._lock:
            for s, (li, ei) in enumerate([(0, 1), (0, 2), (1, 1), (1, 2)]):
                bt._mirror[li, ei] = s
                bt._transient[s] = False
        dyn.backfill = 0  # isolate unpublish_batch sync count
        dyn._pass(1.0)
        assert len(dyn.pending) == 4

        # Advance seq so all 4 pending evictions retire in ONE tick -> 1 sync!
        moe_w2_cpu._S.glob[0] = 2 << 7
        syncs1 = hlp.fill_stream.syncs
        dyn._pass(1.0)
        assert not dyn.pending
        assert len(hlp.free_rows) == 4
        assert hlp.fill_stream.syncs == syncs1 + 1
        for li, ei in [(0, 1), (0, 2), (1, 1), (1, 2)]:
            assert (li, ei) not in hlp.row_of
            assert int(hlp.hmap[li][ei]) == hlp.pool_rows


def main() -> None:
    test_transient_staging_does_not_evict_helper()
    test_permanent_promotion_does_yield_from_helper()
    test_empty_slot_backfill_without_thrashing()
    test_backfill_stops_cleanly_when_no_eligible_experts_remain()
    test_batched_publish_and_unpublish_sync_once()
    print("PASS: DynHelper transient-yield guard, empty-slot backfill, and batched publish/unpublish")


if __name__ == "__main__":
    main()
