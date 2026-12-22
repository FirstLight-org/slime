"""A weight-sync failure on one trainer rank is raised on every rank."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from slime.utils.weight_sync import iter_source_chunks, rank0_then_share, wait_weight_updates

NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize("sender", [False, True])
def test_wait_weight_updates_raises_a_sender_failure_on_every_rank(monkeypatch, sender):
    def get(refs):
        if sender:
            raise ValueError("engine rejected the bucket")

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=get))
    monkeypatch.setattr(dist, "get_rank", lambda: 1 if sender else 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)

    def gather(errors, error, group):
        assert (error is not None) == sender
        errors[:] = [None, "rank 1: ValueError: engine rejected the bucket"]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="weight transfer failed: rank 1: ValueError: engine rejected"):
        wait_weight_updates(["rpc"] if sender else [], "gloo")


@pytest.mark.unit
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fails", [False, True])
def test_rank0_then_share_raises_the_rank0_failure_on_every_rank(monkeypatch, rank, fails):
    calls = []

    def fn():
        calls.append(rank)
        if fails:
            raise ValueError("engine refused")

    def broadcast(status, src, group):
        assert (src, group) == (0, "gloo")
        if rank == 0:
            assert (status[0] is not None) == fails
        elif fails:
            status[0] = "ValueError: engine refused"

    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    if fails:
        with pytest.raises(RuntimeError, match="weight update failed on rank 0: ValueError: engine refused"):
            rank0_then_share(fn, "gloo")
    else:
        rank0_then_share(fn, "gloo")
    assert calls == ([0] if rank == 0 else [])


@pytest.mark.unit
def test_source_chunks_keep_order_and_respect_the_buffer_size():
    weights = [
        ("a", torch.ones(3, dtype=torch.bfloat16)),
        ("b", torch.ones(2, dtype=torch.float32)),
        ("c", torch.ones(1, dtype=torch.bfloat16)),
        ("d", torch.ones(8, dtype=torch.float32)),
    ]
    source = SimpleNamespace(iter_full=lambda: iter(weights))
    chunks = list(iter_source_chunks(source, 10))
    # A tensor larger than the buffer travels alone.
    assert [[name for name, _ in chunk] for chunk in chunks] == [["a"], ["b", "c"], ["d"]]
    assert [tensor for chunk in chunks for _, tensor in chunk] == [tensor for _, tensor in weights]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
