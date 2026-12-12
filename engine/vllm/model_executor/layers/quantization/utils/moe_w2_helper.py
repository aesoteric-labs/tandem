# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2 helper GPU: the CPU engine's missed routes computed on a second GPU.

VLLM_MOE_W2_CPU_HELPER=<device index> (with VLLM_MOE_W2_CPU=1) keeps the
CPU engine's protocol (moe_w2_cpu: pinned request block, doorbell, ack) and
replaces its compute. Every base layer's 2-bit slot rows are copied to the
helper GPU at arm time (the same pinned rows the CPU engine reads; ~73 GiB
for DS4-Flash). Per (layer, token bucket) one CUDA graph on the helper
reads the pinned block, computes the masked routes (non-masked routes get
weight 0 and a dummy expert), and writes y back to the pinned block. The
engine's master thread launches the graph when the doorbell rings and
queues the ack as a stream write after it, so no host thread waits.

Warm-set mode (VLLM_MOE_W2_HELPER_GB=<GiB>): the helper holds a FIXED slice
of the package ranking (VLLM_MOE_W2_BASE_RAM_RANK, global greedy order) and
runs next to the CPU engine instead of replacing it. The slice skips the
first VLLM_MOE_W2_HELPER_SKIP experts (default: the main GPU pool's slot
count, the main cache's likely working set) and takes as many as fit in
HELPER_GB. Per decode layer the main GPU's misses split three ways: helper
experts to the helper (own pinned mask, y and doorbell), the rest to the
CPU engine (and its DIRECT link share). Vector-code planes (VLLM_MOE_W2_VQ)
decode on the helper with moe_w2_vq.
"""

import contextlib
import ctypes
import os
import threading

import torch
import triton

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEV = os.getenv("VLLM_MOE_W2_CPU_HELPER", "").strip()
BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 18, 24, 30, 32, 36, 48, 64)


def enabled() -> bool:
    return _DEV != ""


def warm_gb() -> float:
    return float(os.getenv("VLLM_MOE_W2_HELPER_GB", "0") or 0)


def split_mode() -> bool:
    """VLLM_MOE_W2_HELPER_SPLIT=alt: the helper OWNS every other expert of
    the ranking's top 2n (ranks 2, 4, ...; n = what fits in HELPER_GB) and
    computes all decode routes to them, resident or not; the main GPU drops
    those routes (moe_w2_ep-style remap) and caches only the others, so the
    two GPUs split the hot set evenly and never hold the same expert.
    Default (unset): the helper takes only the main GPU's misses on a
    fixed slice after the main cache's share."""
    return os.getenv("VLLM_MOE_W2_HELPER_SPLIT", "") in ("alt", "dyn")


def dynamic() -> bool:
    """VLLM_MOE_W2_HELPER_SPLIT=dyn: alt split as the start layout, then
    the helper is a cache of the experts the main GPU does not serve,
    exclusive with it (moe_w2_cpu._DynHelper swaps by decayed counts of the
    routes the main GPU missed)."""
    return os.getenv("VLLM_MOE_W2_HELPER_SPLIT", "") == "dyn"


def prefill_enabled() -> bool:
    """VLLM_MOE_W2_HELPER_PREFILL: offload helper-resident experts during
    prefill onto the helper GPU (GPU 0) in parallel with main GPU H2D + MoE
    GEMMs. Default 'auto' enables when helper GPU is armed; '0' disables."""
    v = os.getenv("VLLM_MOE_W2_HELPER_PREFILL", "auto").strip().lower()
    return v not in ("0", "")


def partition_prefill_routes(
    h_own: torch.Tensor,
    h_fb: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    n_experts: int,
    ep_map: torch.Tensor | None = None,
    fslot_row: torch.Tensor | None = None,
):
    """Partition one rank's prefill routes into exact disjoint complements:
    main GPU routes vs helper GPU routes.

    Under EP (`ep_map` provided), only local experts (`ep_map[e] >= 0`) belong
    to this rank; foreign experts get weight 0 on BOTH main and helper.
    When opportunistic FP4 (`fslot_row` provided) is active, FP4-resident
    experts (`fslot_row[e] >= 0`) stay on the main GPU so FP4 precision is
    preserved.

    Returns (main_w, main_ids, main_emap, helper_w, helper_ids, helper_mask_e):
      - `main_w`, `main_ids`, `main_emap`: main GPU routing (helper & foreign
        experts mapped to -1 in `main_emap` and zeroed in `main_w`).
      - `helper_w`, `helper_ids`: helper GPU routing (non-helper routes zeroed
        and pointed at sentinel `n_experts`).
      - `helper_mask_e`: `[n_experts]` bool mask of experts handled by helper
        (used to skip them in `btier.ensure_resident`).
    """
    dev = topk_ids.device
    ar = torch.arange(n_experts, dtype=torch.int32, device=dev)
    helper_e = h_own != 0
    if ep_map is not None:
        local_e = ep_map >= 0
        helper_e = helper_e & local_e
        base_emap = ep_map
    else:
        local_e = torch.ones(n_experts, dtype=torch.bool, device=dev)
        base_emap = ar
    if fslot_row is not None:
        helper_e = helper_e & (fslot_row < 0)
    main_emap = torch.where(helper_e, torch.full_like(base_emap, -1), base_emap)
    in_range = (topk_ids >= 0) & (topk_ids < n_experts)
    safe_ids = topk_ids.clamp(0, n_experts - 1).long()
    is_local = in_range & local_e[safe_ids]
    is_helper = is_local & helper_e[safe_ids]
    is_main = is_local & ~is_helper
    zeros_w = torch.zeros_like(topk_weights)
    main_w = torch.where(is_main, topk_weights, zeros_w)
    main_ids = torch.where(is_main, topk_ids, h_fb.to(topk_ids.dtype))
    helper_w = torch.where(is_helper, topk_weights, zeros_w)
    sentinel = torch.full_like(topk_ids, n_experts)
    helper_ids = torch.where(is_helper, topk_ids, sentinel)
    return main_w, main_ids, main_emap, helper_w, helper_ids, helper_e


def remap(own: torch.Tensor, fb: torch.Tensor, topk_weights: torch.Tensor,
          topk_ids: torch.Tensor):
    """Split mode, main GPU side, from this call's ownership snapshot `own`
    ([E] i32, nonzero = helper's): -> (weights with the helper's routes
    zeroed, ids with them pointed at the layer's fallback main expert `fb`,
    expert_map with the helper's experts -1). Same contract as
    moe_w2_ep.remap."""
    E = own.shape[0]
    ar = torch.arange(E, dtype=torch.int32, device=own.device)
    emap = torch.where(own == 0, ar, torch.full_like(ar, -1))
    mine = own[topk_ids.long()] == 0
    w = torch.where(mine, topk_weights, torch.zeros_like(topk_weights))
    i = torch.where(mine, topk_ids, fb.to(topk_ids.dtype))
    return w, i, emap


def _rank_entries(keys, n_experts: int) -> list:
    path = os.getenv("VLLM_MOE_W2_BASE_RAM_RANK", "")
    if not path or not os.path.exists(path):
        raise RuntimeError("VLLM_MOE_W2_HELPER_GB needs the package ranking "
                           "(VLLM_MOE_W2_BASE_RAM_RANK)")
    ks = set(keys)
    ent = []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            li, _rk, ei, c = ln.split()[:4]
            li, ei = int(li), int(ei)
            if li in ks and 0 <= ei < n_experts:
                ent.append((-int(c), li, ei))
    ent.sort()
    return ent


def ranking(keys, n_experts: int) -> dict:
    """Layer key -> its experts, most-routed first (package ranking)."""
    out = {k: [] for k in keys}
    for _c, li, ei in _rank_entries(keys, n_experts):
        out[li].append(ei)
    return out


def warm_sets(keys, n_experts: int, slot_bytes: int, skip: int,
              allow=None) -> list:
    """Per layer key (in `keys` order) the helper's expert ids: the global
    ranking (tsv `layer rank expert count`, count desc) minus its first
    `skip` entries, as many as fit in VLLM_MOE_W2_HELPER_GB. allow(li, ei)
    (tensor parallel, moe_w2_ep): only this rank's experts are candidates."""
    ent = _rank_entries(keys, n_experts)
    if allow is not None:
        ent = [t for t in ent if allow(t[1], t[2])]
    n = int(warm_gb() * 2**30 // slot_bytes)
    take = ent[1:2 * n:2] if split_mode() else ent[skip:skip + n]
    sets = {k: [] for k in keys}
    for _c, li, ei in take:
        sets[li].append(ei)
    return [sorted(sets[k]) for k in keys]


class Helper:
    """GPU-resident experts + one captured graph per (layer, bucket)."""

    def __init__(self, S, host, slot_bytes: int, off_s13: int, off_c2: int,
                 off_s2: int, H: int, I: int, E: int, kcap: int, tcap: int,
                 limit, sets=None, fetch=None, msk=None, y=None, vq=None,
                 pool_rows=0):
        """sets (warm-set mode): per layer the expert ids held here, filled
        through fetch(i, ids) -> host row tensors; msk / y: the helper's own
        pinned mask and output blocks (default S.msk / S.y). vq: the raw
        e4m3 pattern table (numpy u8) for vector-code planes. pool_rows > 0
        (dynamic mode): one row pool shared by all layers, hmap[i] maps a
        route id to its pool row (pool_rows = not held); rows change at run
        time through load_row / publish / unpublish."""
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit, moe_w2_triton)
        # vLLM tracks the current stream itself (patched set_stream); the
        # helper's capture context would leave it on the helper's stream
        from vllm.utils import torch_utils
        tls = torch_utils._current_stream_tls
        prev_stream = getattr(tls, "value", None)
        self.S, self.H, self.I, self.E = S, H, I, E
        self.msk_h = S.msk if msk is None else msk
        self.y_h = S.y if y is None else y
        self.sets = sets
        self.kcap, self.limit = kcap, limit
        self.slot_bytes = slot_bytes
        self.offs = (0, off_s13, off_c2, off_s2)
        self.dev = torch.device(f"cuda:{int(_DEV)}")
        self.buckets = [b for b in BUCKETS if b <= tcap]
        if self.buckets[-1] != tcap:
            self.buckets.append(tcap)
        with torch.cuda.device(self.dev):
            self.planes = []
            # per layer: route id -> row here (n_l = dummy), desc-build
            # residency (dummy reads as FP4-resident: its pairs get m=0)
            self.hmap, self.noslots, self.nrows = [], [], []
            self.pool_rows = pool_rows
            if pool_rows:
                N = pool_rows
                pl = torch.empty((N, slot_bytes), dtype=torch.uint8,
                                 device=self.dev)
                self.row_of = {}          # (layer idx, expert) -> pool row
                r = 0
                for i, ids in enumerate(sets):
                    for j in range(0, len(ids), 32):
                        rows = fetch(i, ids[j:j + 32])
                        for k, row in enumerate(rows):
                            pl[r].copy_(row)
                            self.row_of[(i, ids[j + k])] = r
                            r += 1
                self.free_rows = list(range(N - 1, r - 1, -1))
                self.pool = pl
                for i in range(len(sets)):
                    self.planes.append(pl.view(-1))
                    self.nrows.append(N)
            elif sets is None:
                for p in host:
                    buf = (ctypes.c_uint8 * (E * slot_bytes)).from_address(p)
                    self.planes.append(torch.frombuffer(buf, dtype=torch.uint8)
                                       .to(self.dev))
                    self.nrows.append(E)
            else:
                for i, ids in enumerate(sets):
                    n = len(ids)
                    pl = torch.empty((max(n, 1), slot_bytes), dtype=torch.uint8,
                                     device=self.dev)
                    for j in range(0, n, 32):
                        rows = fetch(i, ids[j:j + 32])
                        for r, row in enumerate(rows):
                            pl[j + r].copy_(row)
                    self.planes.append(pl.view(-1))
                    self.nrows.append(n)
            for n in self.nrows:
                hm = torch.full((E + 1,), n, dtype=torch.int32)
                if pool_rows:
                    li = len(self.hmap)
                    for e in sets[li]:
                        hm[e] = self.row_of[(li, e)]
                elif sets is None:
                    hm[:E] = torch.arange(E, dtype=torch.int32)
                else:
                    ids = sets[len(self.hmap)]
                    if ids:
                        hm[torch.tensor(ids)] = torch.arange(
                            n, dtype=torch.int32)
                self.hmap.append(hm.to(self.dev))
                if pool_rows and self.noslots:
                    self.noslots.append(self.noslots[0])
                    continue
                ns = torch.full((n + 1,), -1, dtype=torch.int32)
                ns[n] = 0
                self.noslots.append(ns.to(self.dev))
            self.fill_stream = torch.cuda.Stream(device=self.dev)
            self.prefill_stream = torch.cuda.Stream(device=self.dev)
            self._dyn_lock = threading.Lock()
            self._prefill_inflight = 0
            self._pf_last_ev = None
            self._pf_emaps: dict[int, torch.Tensor] = {}
            self.pf_fns = {}
            self.pf_vqs_meta = {}
            self.vq_tab_i8 = None
            self.vq_i8_cs = 1.0
            self._prefill_ok = False
            self.native = False
            if vq is not None:
                from vllm.model_executor.layers.quantization.utils import (
                    moe_w2_vq)
                P = vq.size // 8
                self.vq_tab = torch.from_numpy(vq.copy()).view(P, 8).to(self.dev)
                cap = torch.cuda.get_device_capability(self.dev)
                dot = os.getenv("VLLM_MOE_W2_MMA_DOT", "auto").lower()
                if dot not in ("e4m3", "f16"):
                    dot = "e4m3" if cap == (8, 9) or cap[0] == 12 else "f16"
                vfns = moe_w2_vq.make_launchers((H, I), P, tiers=("vq",),
                                                dot=dot)
                worst = moe_w2_vq.self_test(vfns, P)
                self.vq_tab_launch = (moe_w2_vq.table_f16(self.vq_tab)
                                      if dot == "f16" else self.vq_tab)
                self.fns = {}
                for (_t, K), fn in vfns.items():
                    self.fns[("w2", K)] = (
                        lambda d, n_rows, pairs, stream, f=fn:
                        f(d, self.vq_tab_launch, n_rows, pairs, stream))
                self.native = True
                self.kind = f"VQ {dot}, parity {max(worst.values()):.1e}"
                if prefill_enabled():
                    self._arm_prefill_vq(H, I, P, dot, moe_w2_cubit, moe_w2_vq)
            else:
                self.fns = moe_w2_triton.make_launchers(
                    (H, I), fp8=(moe_w2_triton.dot_mode() == "fp8"))
                self.kind = "Triton"
            if vq is None and os.getenv("VLLM_MOE_W2_MMA", "1") == "1":
                from vllm.model_executor.layers.quantization.utils import (
                    moe_w2_mma)
                if moe_w2_mma.supported():
                    # NVRTC decode kernel loaded into this device's context
                    self.fns.update(moe_w2_mma.make_launchers(
                        (H, I), fallback=self.fns))
                    self.native = True
                    self.kind = "mma.sync"
            if vq is None and prefill_enabled():
                for K in (H, I):
                    if ("w2mc4", K) in self.fns:
                        self.pf_fns[("w2mc4", K)] = self.fns[("w2mc4", K)]
                self._prefill_ok = (("w2mc4", H) in self.pf_fns
                                    and ("w2mc4", I) in self.pf_fns)
            self.xd = torch.zeros((tcap, H), dtype=torch.bfloat16,
                                  device=self.dev)
            self.ids = torch.zeros(tcap * kcap, dtype=torch.int32,
                                   device=self.dev)
            self.w = torch.zeros(tcap * kcap, dtype=torch.float32,
                                 device=self.dev)
            self.msk = torch.zeros(tcap * kcap, dtype=torch.int32,
                                   device=self.dev)
            self.stream = torch.cuda.Stream(device=self.dev)
            self.cubit = moe_w2_cubit
            # eager warmup (Triton JIT) on every bucket, then capture
            for b in self.buckets:
                self._body(0, b)
            torch.cuda.synchronize(self.dev)
            pool = torch.cuda.graph_pool_handle()
            self.graphs = []
            for i in range(len(self.planes)):
                for b in self.buckets:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=self.stream):
                        self._body(i, b)
                    self.graphs.append(g)
            torch.cuda.synchronize(self.dev)
            cu = ctypes.CDLL("libcuda.so.1")
            ctx = ctypes.c_void_p()
            cu.cuCtxGetCurrent(ctypes.byref(ctx))
            self.ctx = ctx.value
        tls.value = prev_stream
        self.execs = [g.raw_cuda_graph_exec() for g in self.graphs]
        # token count -> bucket index
        self.bucket_of = [0] * (tcap + 1)
        j = 0
        for t in range(1, tcap + 1):
            while self.buckets[j] < t:
                j += 1
            self.bucket_of[t] = j
        logger.info("moe_w2 helper GPU %s armed (%s decode%s): %d layers, "
                    "%d experts (%.1f GiB of rows%s), %d graphs (buckets %s)",
                    self.dev, self.kind,
                    (", prefill "
                     + ("wvqs_i8" if self.pf_vqs_meta.get("i8")
                        else "wvqs" if self.pf_vqs_meta else "w2mc4"))
                    if self._prefill_ok else "",
                    len(self.planes), self._held(),
                    self._held() * slot_bytes / 2**30,
                    "" if sets is None else (
                        f", dynamic pool of {pool_rows}" if pool_rows
                        else ", fixed warm set"),
                    len(self.graphs), self.buckets)

    def _arm_prefill_vq(self, H: int, I: int, P: int, dot: str, cb,
                        moe_w2_vq) -> None:
        """Compile VQ prefill kernels (wvqs_i8 on f16-dot GPUs, wvqs on e4m3
        GPUs, plus vqmc8 fallback) in the helper GPU's CUDA context."""
        try:
            vks = [k for k in (H, I) if k % 256 == 0]
            if len(vks) < 2:
                return
            sa64 = cb._G1 % 64 == 0 and cb._G2 % 64 == 0
            vq_i8_env = os.getenv("VLLM_MOE_W2_VQ_INT8", "auto").lower()
            force_smem_f16 = os.getenv("VLLM_MOE_W2_VQ_SMEM_F16", "0") == "1"
            use_i8 = (vq_i8_env == "1") or (
                vq_i8_env == "auto" and dot == "f16" and not force_smem_f16)
            pf_vfns = {}
            pcfg = tuple(int(x) for x in os.getenv(
                "VLLM_MOE_W2_VQ_PREFILL_CFG", "4,2,1,4").split(","))
            pf_vfns.update(moe_w2_vq.make_launchers(
                vks, P, cfg=pcfg, tiers=("vqmc8",), dot=dot))
            if cb._VQ_PREFILL_MB == 32 and cb._VQ_SMEM:
                if use_i8:
                    self.vq_tab_i8, self.vq_i8_cs = moe_w2_vq.table_i8(
                        self.vq_tab)
                    sfns = moe_w2_vq.make_launchers_smem_i8(
                        vks, P, sa64=sa64)
                else:
                    sfns = moe_w2_vq.make_launchers_smem(
                        vks, P, sa64=sa64, f16=(dot == "f16"))
                pf_vfns.update(sfns)
                f0 = next(iter(sfns.values()), None)
                if f0 is not None:
                    self.pf_vqs_meta.update(
                        rows=f0.rows, mt=f0.mt, i8=getattr(f0, "i8", False))
            moe_w2_vq.self_test(pf_vfns, P)
            for (tier, K), fn in pf_vfns.items():
                key = "w2vqs" if tier == "vqs" else "w2mc4"
                if getattr(fn, "i8", False):
                    self.pf_fns[(key, K)] = (
                        lambda d, n_rows, pairs, stream, f=fn:
                        f(d, self.vq_tab_i8, n_rows, pairs, stream,
                          cs=self.vq_i8_cs))
                elif getattr(fn, "f16_tab", False):
                    self.pf_fns[(key, K)] = (
                        lambda d, n_rows, pairs, stream, f=fn:
                        f(d, self.vq_tab_launch, n_rows, pairs, stream))
                else:
                    self.pf_fns[(key, K)] = (
                        lambda d, n_rows, pairs, stream, f=fn:
                        f(d, self.vq_tab, n_rows, pairs, stream))
            self._prefill_ok = (("w2mc4", H) in self.pf_fns
                                and ("w2mc4", I) in self.pf_fns)
        except Exception as e:  # noqa: BLE001 - decode helper stays armed
            logger.warning("moe_w2 helper GPU prefill kernels disabled: %s", e)
            self._prefill_ok = False

    def prefill_ready(self) -> bool:
        return bool(self._prefill_ok)

    def prefill_in_flight(self) -> bool:
        with self._dyn_lock:
            return self._prefill_inflight > 0

    @contextlib.contextmanager
    def prefill_scope(self):
        """Hold a prefill scope so _DynHelper does not mutate pool rows or
        g_own across slices of a prefill layer."""
        with self._dyn_lock:
            self._prefill_inflight += 1
        try:
            yield
        finally:
            with self._dyn_lock:
                self._prefill_inflight -= 1

    def _held(self) -> int:
        return len(self.row_of) if self.pool_rows else sum(self.nrows)

    def load_row(self, row: int, src: torch.Tensor) -> None:
        """Copy one host row into a pool row nothing maps (dynamic mode)."""
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            ev = getattr(self, "_pf_last_ev", None)
            if ev is not None:
                self.fill_stream.wait_event(ev)
            self.pool[row].copy_(src, non_blocking=True)

    def sync_loads(self) -> None:
        self.fill_stream.synchronize()

    def publish(self, i: int, e: int, row: int) -> None:
        """Map route (layer i, expert e) to its loaded pool row; call after
        sync_loads and before the main side marks e as the helper's."""
        self.publish_batch([(i, e, row)])

    def publish_batch(self, items) -> None:
        """Map a batch of (layer i, expert e, row) entries to their loaded
        pool rows with a single fill_stream synchronization."""
        if not items:
            return
        for i, e, row in items:
            self.row_of[(i, e)] = row
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            ev = getattr(self, "_pf_last_ev", None)
            if ev is not None:
                self.fill_stream.wait_event(ev)
            for i, e, row in items:
                self.hmap[i][e:e + 1].fill_(row)
        self.fill_stream.synchronize()

    def unpublish(self, i: int, e: int) -> int:
        """Unmap (layer i, expert e) -> its row, now free. Only once no
        in-flight step can still route e here."""
        return self.unpublish_batch([(i, e)])[0]

    def unpublish_batch(self, items) -> list[int]:
        """Unmap a batch of (layer i, expert e) entries with a single
        fill_stream synchronization and return their freed pool rows."""
        if not items:
            return []
        rows = [self.row_of.pop((i, e)) for i, e in items]
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            ev = getattr(self, "_pf_last_ev", None)
            if ev is not None:
                self.fill_stream.wait_event(ev)
            for i, e in items:
                self.hmap[i][e:e + 1].fill_(self.pool_rows)
        self.fill_stream.synchronize()
        return rows

    def prefill_launch(self, layer_idx: int, x: torch.Tensor,
                       topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                       mblock: int):
        """Asynchronously compute helper-resident prefill routes on `self.dev`
        using the dedicated `self.prefill_stream` (overlapped with main GPU
        H2D + MoE GEMMs). Caller must pair with `prefill_join(handle)`."""
        from vllm.utils import torch_utils
        src_dev = x.device
        src_stream = torch.cuda.current_stream(src_dev)
        src_ev = torch.cuda.Event()
        src_ev.record(src_stream)
        tls = torch_utils._current_stream_tls
        prev_stream = getattr(tls, "value", None)
        with self._dyn_lock:
            self._prefill_inflight += 1
        try:
            with torch.cuda.device(self.dev), torch.cuda.stream(
                    self.prefill_stream):
                self.prefill_stream.wait_event(src_ev)
                x_d = x.to(self.dev, non_blocking=True)
                w_d = topk_weights.to(self.dev, non_blocking=True)
                ids_d = topk_ids.to(self.dev, non_blocking=True)
                E = self.E
                nl = self.nrows[layer_idx]
                hm = self.hmap[layer_idx]
                in_range = (ids_d >= 0) & (ids_d < E)
                safe_ids = torch.where(in_range, ids_d, E)
                loc = hm[safe_ids.long()]
                on = in_range & (loc < nl) & (w_d != 0)
                w_use = torch.where(on, w_d, torch.zeros_like(w_d))
                if self.pool_rows:
                    ids_use = torch.where(on, safe_ids, E)
                    y_d = self._forward_prefill(
                        x_d, w_use, ids_use, self.planes[layer_idx], E,
                        self.noslots[layer_idx], mblock, rowmap=hm, nrow=nl)
                else:
                    ids_use = torch.where(on, loc, nl)
                    y_d = self._forward_prefill(
                        x_d, w_use, ids_use, self.planes[layer_idx], nl,
                        self.noslots[layer_idx], mblock)
                done_ev = torch.cuda.Event()
                done_ev.record(self.prefill_stream)
                with self._dyn_lock:
                    self._pf_last_ev = done_ev
        except Exception:
            with self._dyn_lock:
                self._prefill_inflight -= 1
            raise
        finally:
            tls.value = prev_stream
        return {
            "y_d": y_d,
            "done_ev": done_ev,
            "src_dev": src_dev,
            "keep": (x, topk_weights, topk_ids),
        }

    def prefill_join(self, handle: dict,
                     out: torch.Tensor | None = None) -> torch.Tensor:
        """Wait (GPU-side) for `prefill_launch` to finish, copy its partial
        output back to the caller's device, and optionally accumulate in-place
        into `out`."""
        try:
            src_dev = handle["src_dev"]
            src_stream = torch.cuda.current_stream(src_dev)
            src_stream.wait_event(handle["done_ev"])
            y_src = handle["y_d"].to(src_dev, non_blocking=True)
            if out is not None:
                out.add_(y_src)
                return out
            return y_src
        finally:
            with self._dyn_lock:
                self._prefill_inflight -= 1

    def _pf_emap(self, n_valid: int) -> torch.Tensor:
        emap = self._pf_emaps.get(n_valid)
        if emap is None:
            emap = torch.arange(n_valid + 1, dtype=torch.int32,
                                device=self.dev)
            emap[n_valid] = -1
            self._pf_emaps[n_valid] = emap
        return emap

    def _forward_prefill(self, x, w, ids, rows, E, noslot, mblock: int,
                         rowmap=None, nrow=None):
        """Prefill moe_w2 on the helper GPU over slot-layout rows; routes with
        ids == E (non-helper routes) are dropped via expert_map so only
        helper-owned pairs are aligned, quantized, and computed."""
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size)
        cb, H, I = self.cubit, self.H, self.I
        T = x.shape[0]
        top_k = ids.shape[1]
        dev = x.device
        emap = self._pf_emap(E)
        sorted_ids, expert_blocks, num_post = moe_align_block_size(
            ids, mblock, E + 1, expert_map=emap, ignore_invalid_experts=True)
        slots = sorted_ids.numel()
        pairs = slots // mblock
        can_vqs = (
            bool(self.pf_vqs_meta)
            and mblock == cb._VQ_PREFILL_MB
            and ("w2vqs", H) in self.pf_fns and ("w2vqs", I) in self.pf_fns
            and (2 * I) % self.pf_vqs_meta["rows"] == 0
            and H % self.pf_vqs_meta["rows"] == 0
            and self.pf_vqs_meta["mt"] % mblock == 0
        )
        use_i8 = can_vqs and self.pf_vqs_meta.get("i8", False)
        xq = torch.zeros((T + 1, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.zeros((T + 1, H // 32), dtype=torch.float32, device=dev)
        if use_i8:
            cb._quant_a32_i8(x, xq[:T], xs[:T], cb._G1)
        else:
            cb._quant_a32(x, xq[:T], xs[:T], cb._G1)
        valid = sorted_ids < T * top_k
        r = torch.where(valid, sorted_ids // top_k,
                        torch.full_like(sorted_ids, T))
        a1 = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device=dev)
        as1 = torch.empty((slots, H // 32), dtype=torch.float32, device=dev)
        torch.index_select(xq.view(torch.uint8), 0, r,
                           out=a1.view(torch.uint8))
        torch.index_select(xs, 0, r, out=as1)
        c13 = torch.empty((slots, 2 * I), dtype=torch.bfloat16, device=dev)
        a2 = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device=dev)
        as2 = torch.empty((slots, I // 32), dtype=torch.float32, device=dev)
        c2 = torch.empty((slots, H), dtype=torch.bfloat16, device=dev)
        d = torch.empty((4, max(pairs, 1), 6), dtype=torch.int64, device=dev)
        b = rows.data_ptr()
        sb = self.slot_bytes
        o = self.offs
        n_rows = E + 1
        eb_desc = expert_blocks
        if rowmap is not None:
            eb_desc = rowmap[expert_blocks.clamp(0, E).long()]
            n_rows = nrow + 1
        if pairs > 0:
            cb._desc_build_kernel[(triton.cdiv(pairs, 256),)](
                eb_desc, num_post, noslot, d,
                a1.data_ptr(), as1.data_ptr(), c13.data_ptr(),
                a2.data_ptr(), as2.data_ptr(), c2.data_ptr(),
                b + o[0], b + o[1], b + o[2], b + o[3], a1.data_ptr(),
                sb, sb, sb, sb, 0, 0,
                H, (H // 32) * 4, 4 * I, I, (I // 32) * 4, 2 * H,
                n_rows, pairs, d.shape[1] * 6, mblock, BLOCK=256)
            tier = "w2mc4"
            if can_vqs:
                cb._vqs_merge(d[0:2], expert_blocks, valid, pairs, mblock,
                              self.pf_vqs_meta["mt"] // mblock)
                tier = "w2vqs"
            self.pf_fns[(tier, H)](d[0], 2 * I, pairs, None)
            if (cb._SILU_QUANT
                    and (use_i8 or cb._triton_e4m3(dev.index)
                         or a2.dtype == torch.float8_e4m3fn)
                    and self.limit is not None
                    and cb._SWIGLU_CLAMP_FP32 and cb._G2 == 32
                    and I % 32 == 0):
                cb._silu_clamp_quant(c13, a2, as2, self.limit,
                                     num_post=num_post, int8=use_i8)
            else:
                act = torch.empty((slots, I), dtype=torch.bfloat16, device=dev)
                if self.limit is None:
                    torch.ops._C.silu_and_mul(act, c13)
                elif cb._SWIGLU_CLAMP_FP32:
                    cb._silu_and_mul_clamp_fp32(act, c13, self.limit)
                else:
                    torch.ops._C.silu_and_mul_with_clamp(act, c13, self.limit,
                                                         1.0, 0.0)
                if use_i8:
                    cb._quant_a32_i8(act, a2, as2, cb._G2)
                else:
                    cb._quant_a32(act, a2, as2, cb._G2)
            self.pf_fns[(tier, I)](d[1], H, pairs, None)
        w_live = torch.where(ids != E, w, torch.zeros_like(w))
        n_routes = T * top_k
        inv = torch.empty(n_routes, dtype=torch.int32, device=dev)
        if slots > 0:
            cb._invert_sorted_ids_kernel[(triton.cdiv(slots, 256),)](
                sorted_ids, inv, slots, n_routes, BLOCK=256)
        out = torch.empty((T, H), dtype=x.dtype, device=dev)
        cb._deterministic_unpermute_kernel[(T, triton.cdiv(H, 256))](
            c2, w_live, inv, inv, out, H, c2.stride(0),
            w_live.stride(0), w_live.stride(1), out.stride(0),
            TOP_K=top_k, HAS_ROW_MASK=False, BLOCK_H=256)
        return out

    def _body(self, i: int, T: int) -> None:
        S, kc, E = self.S, self.kcap, self.E
        n = T * kc
        self.xd[:T].copy_(S.x[i, :T], non_blocking=True)
        self.ids[:n].copy_(S.ids[i, :n], non_blocking=True)
        self.w[:n].copy_(S.w[i, :n], non_blocking=True)
        self.msk[:n].copy_(self.msk_h[i, :n], non_blocking=True)
        on = self.msk[:n] != 0
        nl = self.nrows[i]
        w = torch.where(on, self.w[:n], 0.0).view(T, kc)
        if self.pool_rows:
            # align on expert ids (moe_align takes < 1024 experts), then
            # point each block at its pool row
            ids = torch.where(on, self.ids[:n].clamp(0, E), E).view(T, kc)
            y = self._forward(self.xd[:T], w, ids, self.planes[i], E,
                              self.noslots[i], rowmap=self.hmap[i], nrow=nl)
        else:
            loc = self.hmap[i][self.ids[:n].clamp(0, E).long()]
            ids = torch.where(on, loc, nl).view(T, kc)
            y = self._forward(self.xd[:T], w, ids, self.planes[i], nl,
                              self.noslots[i])
        self.y_h[i, :T].copy_(y, non_blocking=True)

    def _forward(self, x, w, ids, rows, E, noslot, rowmap=None, nrow=None):
        """Decode moe_w2 over slot-layout rows [E * slot_bytes]; routes with
        ids == E (not this engine's) are skipped. rowmap ([E + 1] i32, E ->
        nrow): rows are pool rows [nrow * slot_bytes], looked up per block."""
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size)
        cb, H, I, kc = self.cubit, self.H, self.I, self.kcap
        T = x.shape[0]
        sorted_ids, expert_blocks, num_post = moe_align_block_size(
            ids, 4, E + 1)
        slots = sorted_ids.numel()
        pairs = slots // 4
        dev = x.device
        a1 = torch.empty((slots, H), dtype=torch.float8_e4m3fn, device=dev)
        as1 = torch.empty((slots, H // 32), dtype=torch.float32, device=dev)
        qgather = (cb._QUANT_GATHER
                   and (cb._triton_e4m3(dev.index)
                        or a1.dtype == torch.float8_e4m3fn)
                   and cb._G1 == 32 and cb._A32_DIRECT
                   and H % 32 == 0 and x.stride(1) == 1)
        if qgather:
            cb._quant_gather(sorted_ids, x, a1, as1, T * kc, kc, H,
                             num_post=num_post)
        else:
            xq = torch.zeros((T + 1, H), dtype=torch.float8_e4m3fn, device=dev)
            xs = torch.zeros((T + 1, H // 32), dtype=torch.float32, device=dev)
            cb._quant_a32(x, xq[:T], xs[:T], cb._G1)
            valid_q = sorted_ids < T * kc
            r = torch.where(valid_q, sorted_ids // kc,
                            torch.full_like(sorted_ids, T))
            torch.index_select(xq.view(torch.uint8), 0, r,
                               out=a1.view(torch.uint8))
            torch.index_select(xs, 0, r, out=as1)
        c13 = torch.empty((slots, 2 * I), dtype=torch.bfloat16, device=dev)
        a2 = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device=dev)
        as2 = torch.empty((slots, I // 32), dtype=torch.float32, device=dev)
        c2 = torch.empty((slots, H), dtype=torch.bfloat16, device=dev)
        d = torch.empty((4, pairs, 6), dtype=torch.int64, device=dev)
        b = rows.data_ptr()
        sb = self.slot_bytes
        o = self.offs
        n_rows = E + 1
        if rowmap is not None:
            expert_blocks = rowmap[expert_blocks.clamp(0, E).long()]
            n_rows = nrow + 1
        cb._desc_build_kernel[(triton.cdiv(pairs, 256),)](
            expert_blocks, num_post, noslot, d,
            a1.data_ptr(), as1.data_ptr(), c13.data_ptr(),
            a2.data_ptr(), as2.data_ptr(), c2.data_ptr(),
            b + o[0], b + o[1], b + o[2], b + o[3], a1.data_ptr(),
            sb, sb, sb, sb, 0, 0,
            H, (H // 32) * 4, 4 * I, I, (I // 32) * 4, 2 * H,
            n_rows, pairs, pairs * 6, 4, BLOCK=256)
        self.fns[("w2", H)](d[0], 2 * I, pairs, None)
        if (cb._SILU_QUANT
                and (cb._triton_e4m3(dev.index)
                     or a2.dtype == torch.float8_e4m3fn)
                and self.limit is not None
                and cb._SWIGLU_CLAMP_FP32 and cb._G2 == 32 and I % 32 == 0):
            cb._silu_clamp_quant(c13, a2, as2, self.limit, num_post=num_post)
        else:
            act = torch.empty((slots, I), dtype=torch.bfloat16, device=dev)
            if self.limit is None:
                torch.ops._C.silu_and_mul(act, c13)
            elif cb._SWIGLU_CLAMP_FP32:
                cb._silu_and_mul_clamp_fp32(act, c13, self.limit)
            else:
                torch.ops._C.silu_and_mul_with_clamp(act, c13, self.limit,
                                                     1.0, 0.0)
            cb._quant_a32(act, a2, as2, cb._G2)
        self.fns[("w2", I)](d[1], H, pairs, None)
        # dummy-expert routes (ids == E) were never computed (garbage in c2):
        # zero their weight so _deterministic_unpermute_kernel skips them
        # (live = weight != 0.0 never reads c2, preventing 0.0 * NaN).
        w_live = torch.where(ids != E, w, torch.zeros_like(w))
        if cb._FUSED_UNPERMUTE:
            n_routes = T * kc
            inv = torch.empty(n_routes, dtype=torch.int32, device=dev)
            cb._invert_sorted_ids_kernel[(triton.cdiv(slots, 256),)](
                sorted_ids, inv, slots, n_routes, BLOCK=256)
            out = torch.empty((T, H), dtype=torch.float32, device=dev)
            cb._deterministic_unpermute_kernel[(T, triton.cdiv(H, 256))](
                c2, w_live, inv, inv, out, H, c2.stride(0),
                w_live.stride(0), w_live.stride(1), out.stride(0),
                TOP_K=kc, HAS_ROW_MASK=False, BLOCK_H=256)
            return out
        valid = sorted_ids < T * kc
        route = sorted_ids.clamp(max=T * kc - 1)
        ws = w_live.reshape(-1)[route]
        valid = valid & (ids.reshape(-1)[route] != E)
        ws = torch.where(valid, ws, torch.zeros_like(ws))
        dst = torch.where(valid, sorted_ids,
                          torch.full_like(sorted_ids, T * kc)).long()
        gath = torch.zeros((T * kc + 1, H), dtype=torch.float32, device=dev)
        gath.index_copy_(0, dst, c2.float() * ws.unsqueeze(1))
        return gath[:T * kc].view(T, kc, H).sum(dim=1)
