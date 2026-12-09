"""Verify PinnedHostStore.add_layer_from_files matches PinnedHostStore.add_layer bit-for-bit."""

import os
import tempfile

import numpy as np
import torch

from vllm.model_executor.layers.quantization.utils import moe_w2_store


def _make_part_files(tmpdir: str, E: int, part_bytes: tuple[int, ...], seed: int):
    rng = np.random.default_rng(seed)
    parts = []
    paths = []
    for idx, pbytes in enumerate(part_bytes):
        arr = rng.integers(0, 256, size=(E, pbytes), dtype=np.uint8)
        p = os.path.join(tmpdir, f"layer0.part{idx}.bin")
        arr.tofile(p)
        parts.append(torch.from_numpy(arr))
        paths.append(p)
    return parts, paths


def test_full_and_ep_compact_parity() -> None:
    E = 16
    part_bytes = (4096, 128, 2048, 64)
    slot_bytes = sum(part_bytes)

    with tempfile.TemporaryDirectory() as tmpdir:
        parts, paths = _make_part_files(tmpdir, E, part_bytes, seed=42)

        # 1) Full TP=1 parity (owned=None), multi-threaded & single-threaded
        for threads in ("1", "4"):
            os.environ["VLLM_MOE_W2_LOAD_THREADS"] = threads
            ref = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
            ref.add_layer(0, parts)

            direct = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
            direct.add_layer_from_files(0, paths, part_bytes, n_experts=E)

            assert torch.equal(ref._layers[0], direct._layers[0]), (
                f"full parity mismatch (threads={threads})"
            )
            for ei in range(E):
                assert torch.equal(
                    ref.rows_for([(0, ei)])[0],
                    direct.rows_for([(0, ei)])[0],
                )
            ref.release()
            direct.release()

        # 2) EP compact parity (owned = even experts, unsorted input)
        owned = [14, 0, 6, 2, 10, 4, 12, 8]
        os.environ["VLLM_MOE_W2_LOAD_THREADS"] = "4"
        ref_ep = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
        ref_ep.add_layer(3, parts, owned=owned)

        direct_ep = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
        direct_ep.add_layer_from_files(
            3, paths, part_bytes, n_experts=E, owned=owned
        )

        assert direct_ep._rowmaps[3] == ref_ep._rowmaps[3]
        assert torch.equal(ref_ep._layers[3], direct_ep._layers[3])
        for ei in owned:
            assert torch.equal(
                ref_ep.rows_for([(3, ei)])[0],
                direct_ep.rows_for([(3, ei)])[0],
            )
        ref_ep.release()
        direct_ep.release()

        # 3) Truncated file raises ValueError (no partial layer registered)
        bad_path = os.path.join(tmpdir, "truncated.bin")
        with open(bad_path, "wb") as f:
            f.write(b"\x00" * 10)
        bad_store = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
        try:
            bad_store.add_layer_from_files(
                5, [bad_path, *paths[1:]], part_bytes, n_experts=E
            )
        except ValueError:
            pass
        else:
            raise AssertionError("truncated file was not rejected")
        assert 5 not in bad_store

        # 4) Empty owned list does not crash
        empty_store = moe_w2_store.PinnedHostStore(slot_bytes, pinned=False)
        empty_store.add_layer_from_files(
            7, paths, part_bytes, n_experts=E, owned=[]
        )
        assert 7 in empty_store
        assert empty_store._layers[7].shape == (0, slot_bytes)


def test_cuda_deferred_register_preserves_bytes() -> None:
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable for _RegisteredBuffer deferred-register check")
        return

    E = 8
    part_bytes = (65536, 512, 32768, 256)
    slot_bytes = sum(part_bytes)
    with tempfile.TemporaryDirectory() as tmpdir:
        parts, paths = _make_part_files(tmpdir, E, part_bytes, seed=99)
        ref = moe_w2_store.PinnedHostStore(slot_bytes, pinned=True)
        ref.add_layer(0, parts)

        direct = moe_w2_store.PinnedHostStore(slot_bytes, pinned=True)
        direct.add_layer_from_files(0, paths, part_bytes, n_experts=E)

        assert direct._bufs and direct._bufs[0]._registered
        assert torch.equal(ref._layers[0], direct._layers[0])
        # Verify H2D async copy from deferred-registered pinned buffer works cleanly
        gpu_copy = direct.rows_for([(0, 3)])[0].to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        assert torch.equal(gpu_copy.cpu(), ref.rows_for([(0, 3)])[0])
        ref.release()
        direct.release()


if __name__ == "__main__":
    test_full_and_ep_compact_parity()
    test_cuda_deferred_register_preserves_bytes()
    print("PASS: direct planes load parity (full, EP compact, validation, CUDA register)")
