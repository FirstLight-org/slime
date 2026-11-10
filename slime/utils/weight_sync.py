"""Cache refresh policy and update helpers shared by the weight transports."""


def should_flush_cache(flush_cache_interval: int, weight_version: int, initial_weight_version: int = 0) -> bool:
    """Refresh at startup and every N subsequent syncs; nonpositive preserves KV.

    The first publication flushes even when resuming with a nonzero version.
    The subsequent schedule keeps its phase relative to version 1.
    A full refresh aborts requests; other updates pause them in place.
    """
    return weight_version == initial_weight_version + 1 or (
        flush_cache_interval > 0 and (weight_version - 1) % flush_cache_interval == 0
    )


def iter_source_chunks(weight_source, buffer_size: int):
    """Yield ``weight_source.iter_full()`` in buckets; a bucket closes before it would exceed ``buffer_size`` bytes.

    Every trainer rank must iterate, because a source may gather or broadcast collectively.
    """
    bucket, size = [], 0
    for name, tensor in weight_source.iter_full():
        nbytes = tensor.numel() * tensor.element_size()
        if bucket and size + nbytes > buffer_size:
            yield bucket
            bucket, size = [], 0
        bucket.append((name, tensor))
        size += nbytes
    if bucket:
        yield bucket


def rank0_then_share(fn, group):
    """Run ``fn`` on global rank 0 and raise its failure on every rank of ``group``.

    Without this, the other ranks would wait in their next collective for a rank that has raised.
    """
    import torch.distributed as dist

    status = [None]
    if dist.get_rank() == 0:
        try:
            fn()
        except Exception as error:
            status[0] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(status, src=0, group=group)
    if status[0] is not None:
        raise RuntimeError(f"weight update failed on rank 0: {status[0]}")


def wait_weight_updates(refs, group) -> None:
    """Wait for this rank's engine requests and raise any rank's failure on every rank of ``group``."""
    import ray
    import torch.distributed as dist

    error = None
    try:
        ray.get(refs)
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    failures = [item for item in errors if item is not None]
    if failures:
        raise RuntimeError(f"weight transfer failed: {'; '.join(failures)}")


def begin_weight_update_session(engines) -> None:
    """Open SGLang's weight-update session on every engine."""
    import ray

    ray.get([engine.begin_weight_update.remote() for engine in engines])


def end_weight_update_session(engines, weight_version) -> None:
    """Close the sessions, then publish ``weight_version`` on every engine."""
    import ray

    ray.get([engine.end_weight_update.remote() for engine in engines])
    ray.get([engine.update_weight_version.remote(str(weight_version)) for engine in engines])
