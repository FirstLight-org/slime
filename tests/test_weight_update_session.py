"""Engine requests of one tensor/NCCL weight sync, with and without an SGLang weight-update session."""

import importlib
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

NUM_GPUS = 0

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "slime.backends.megatron_utils"


class _Engine:
    """Records every remote call; a method named in ``fail`` returns a failing reference."""

    def __init__(self, name, log, fail=()):
        self._name, self._log, self._fail = name, log, fail

    def __getattr__(self, method):
        def remote(*args, **kwargs):
            self._log.append((self._name, method, args, kwargs))
            return RuntimeError(f"{method} refused") if method in self._fail else None

        return types.SimpleNamespace(remote=remote)


def _get(refs):
    for ref in refs if isinstance(refs, list) else [refs]:
        if isinstance(ref, Exception):
            raise ref
    return True


@pytest.fixture
def updaters(monkeypatch):
    """Both updater modules on one CPU rank, without Megatron, Ray or SGLang."""

    def module(name, **attributes):
        value = types.ModuleType(name)
        value.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    mpu = types.SimpleNamespace(
        get_data_parallel_rank=lambda with_context_parallel=False: 0,
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    module("megatron")
    module("megatron.core", mpu=mpu)
    module(PACKAGE, __path__=[str(REPO_ROOT / "slime/backends/megatron_utils")])
    module(f"{PACKAGE}.update_weight", __path__=[str(REPO_ROOT / "slime/backends/megatron_utils/update_weight")])
    module(f"{PACKAGE}.megatron_to_hf", convert_to_hf=None)
    module(
        f"{PACKAGE}.sglang",
        FlattenedTensorBucket=type("FlattenedTensorBucket", (), {}),
        MultiprocessingSerializer=None,
    )
    module(f"{PACKAGE}.update_weight.common", all_gather_param=None, named_params_and_buffers=None)
    module(f"{PACKAGE}.update_weight.expert_routing", configure_expert_routing=None)
    module(
        f"{PACKAGE}.update_weight.hf_weight_iterator_direct",
        HfWeightIteratorDirect=lambda **kwargs: types.SimpleNamespace(
            megatron_local_param_info_buckets=None,
            get_hf_weight_chunks=lambda weights, param_info_buckets: iter([[("w", torch.zeros(2))]]),
        ),
    )
    names = [
        f"{PACKAGE}.update_weight.{name}" for name in ("update_weight_from_distributed", "update_weight_from_tensor")
    ]
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    distributed, tensor = (importlib.import_module(name) for name in names)

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda objects, src, group: None)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        dist, "all_gather_object", lambda errors, error, group: errors.__setitem__(slice(None), [error])
    )
    monkeypatch.setattr(
        dist, "broadcast", lambda tensor, src, group, async_op: types.SimpleNamespace(wait=lambda: None)
    )
    for updater in (distributed, tensor):
        monkeypatch.setattr(updater.ray, "get", _get)
        monkeypatch.setattr(updater, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr("ray.get", _get)
    for name in ("ipc_collect", "empty_cache"):
        monkeypatch.setattr(tensor.accelerator, name, lambda: None)
    yield distributed, tensor
    # The modules were imported against the stand-ins above.
    for name in names:
        sys.modules.pop(name, None)


def _args(**overrides):
    values = dict(flush_cache_interval=0, update_weight_start_version=0, update_weight_buffer_size=1 << 20)
    return Namespace(**(values | overrides))


def _source():
    return types.SimpleNamespace(iter_full=lambda: iter([("a", torch.zeros(2)), ("b", torch.ones(3))]))


def _distributed_updater(module, log, *, weight_source=None, fail=(), **args):
    updater = module.UpdateWeightFromDistributed(
        _args(**args), [], lambda: {}, model_name="model", quantization_config=None, weight_source=weight_source
    )
    updater.rollout_engines = [_Engine("engine", log, fail)]
    updater.rollout_engine_lock = _Engine("lock", log)
    updater._is_pp_src_rank, updater._group_name, updater._model_update_groups = True, "slime-pp_0", "nccl"
    updater._iter_non_expert_chunks = lambda: iter([[("w", torch.zeros(2))]])
    updater._iter_expert_chunks = lambda: iter([])
    return updater


def _calls(log, name="engine"):
    """``(method, weight version)`` of every request to ``name``, in order."""
    return [
        (method, kwargs.get("weight_version", args[0] if args else None))
        for who, method, args, kwargs in log
        if who == name
    ]


@pytest.mark.unit
@pytest.mark.parametrize("use_source", [False, True])
def test_distributed_sync_sends_the_version_with_each_bucket_by_default(updaters, use_source):
    log = []
    updater = _distributed_updater(updaters[0], log, weight_source=_source() if use_source else None)
    updater.update_weights()
    assert _calls(log) == [
        ("pause_generation", None),
        ("flush_cache", None),
        ("update_weights_from_distributed", "1"),
        ("continue_generation", None),
    ]
    updater.update_weights()
    assert _calls(log)[4:] == [
        ("pause_generation", None),
        ("update_weights_from_distributed", "2"),
        ("continue_generation", None),
    ]
    # Only the first sync flushes with --flush-cache-interval 0; later ones pause requests in place.
    assert [kwargs for who, method, _, kwargs in log if method == "pause_generation"] == [
        {"mode": "abort"},
        {"mode": "in_place"},
    ]


@pytest.mark.unit
@pytest.mark.parametrize("use_source", [False, True])
def test_distributed_sync_in_a_session_publishes_the_version_after_it_closes(updaters, use_source):
    log = []
    updater = _distributed_updater(
        updaters[0], log, weight_source=_source() if use_source else None, update_weight_use_session=True
    )
    updater.update_weights()
    assert _calls(log) == [
        ("pause_generation", None),
        ("flush_cache", None),
        ("begin_weight_update", None),
        ("update_weights_from_distributed", None),
        ("end_weight_update", None),
        ("update_weight_version", "1"),
        ("continue_generation", None),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("failing", ["begin_weight_update", "update_weights_from_distributed", "end_weight_update"])
def test_failed_distributed_sync_raises_and_leaves_generation_paused(updaters, failing):
    log = []
    updater = _distributed_updater(
        updaters[0], log, weight_source=_source(), fail=(failing,), update_weight_use_session=True
    )
    with pytest.raises(RuntimeError, match=f"{failing} refused"):
        updater.update_weights()
    methods = [method for method, _ in _calls(log)]
    assert methods[-1] == failing
    assert "update_weight_version" not in methods and "continue_generation" not in methods
    # The transfer lock is released even though the engine refused the bucket.
    assert [method for method, _ in _calls(log, "lock")] == (
        ["acquire", "release"] if failing != "begin_weight_update" else []
    )


def _tensor_updater(module, monkeypatch, log, *, weight_source=None, mixed=False, **args):
    updater = module.UpdateWeightFromTensor(
        _args(**args), [], lambda: {}, model_name="model", quantization_config=None, weight_source=weight_source
    )
    updater.rollout_engines = [_Engine("colocated", log)]
    updater.distributed_rollout_engines = [_Engine("distributed", log)] if mixed else []
    updater.use_distribute, updater._is_distributed_src_rank = mixed, mixed
    updater._group_name, updater._model_update_groups = "slime", "nccl"

    def send_to_colocated_engine(named_tensors, *, ipc_engine, ipc_gather_src, ipc_gather_group, weight_version):
        log.append(("colocated", "update_weights_from_tensor", (), {"weight_version": weight_version}))
        return [None], None

    def send_to_distributed_engines(group_name, group, weight_version, engines, named_tensors):
        log.append(("distributed", "update_weights_from_distributed", (), {"weight_version": weight_version}))
        return [None]

    monkeypatch.setattr(module, "_send_to_colocated_engine", send_to_colocated_engine)
    monkeypatch.setattr(module, "update_weights_from_distributed", send_to_distributed_engines)
    return updater


@pytest.mark.unit
@pytest.mark.parametrize("use_source", [False, True])
def test_colocated_sync_sends_the_version_with_each_bucket_by_default(updaters, monkeypatch, use_source):
    log = []
    updater = _tensor_updater(updaters[1], monkeypatch, log, weight_source=_source() if use_source else None)
    updater.update_weights()
    assert _calls(log, "colocated") == [
        ("pause_generation", None),
        ("flush_cache", None),
        ("update_weights_from_tensor", 1),
        ("continue_generation", None),
    ]


@pytest.mark.unit
def test_colocated_sync_in_a_session_covers_colocated_and_distributed_engines(updaters, monkeypatch):
    log = []
    updater = _tensor_updater(
        updaters[1], monkeypatch, log, weight_source=_source(), mixed=True, update_weight_use_session=True
    )
    updater.update_weights()
    for name, load in (
        ("colocated", "update_weights_from_tensor"),
        ("distributed", "update_weights_from_distributed"),
    ):
        assert _calls(log, name) == [
            ("pause_generation", None),
            ("flush_cache", None),
            ("begin_weight_update", None),
            (load, None),
            ("end_weight_update", None),
            ("update_weight_version", "1"),
            ("continue_generation", None),
        ]


@pytest.mark.unit
def test_engine_session_requests(monkeypatch):
    from slime.backends.sglang_utils import sglang_engine

    posts, gets = [], []

    def post(url, json=None, timeout=None):
        posts.append((url, json))
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"success": True})

    def get(url, timeout=None):
        gets.append(url)
        found = url.endswith("/model_info")
        return types.SimpleNamespace(
            status_code=200 if found else 404, raise_for_status=lambda: None, json=lambda: {"weight_version": "3"}
        )

    monkeypatch.setattr(sglang_engine.requests, "post", post)
    monkeypatch.setattr(sglang_engine.requests, "get", get)
    engine = sglang_engine.SGLangEngine(Namespace(rollout_health_check_timeout=5), rank=0)
    engine.node_rank, engine.server_host, engine.server_port = 0, "engine", 30000
    engine.begin_weight_update()
    engine.end_weight_update()
    engine.update_weight_version(3)
    assert posts == [
        ("http://engine:30000/begin_weight_update", {}),
        ("http://engine:30000/end_weight_update", {}),
        # The pause mode of the sync already decided whether running requests are aborted.
        ("http://engine:30000/update_weight_version", {"new_version": "3", "abort_all_requests": False}),
    ]
    # An engine without /get_weight_version reports the version in /model_info.
    assert engine.get_weight_version() == "3"
    assert gets == ["http://engine:30000/get_weight_version", "http://engine:30000/model_info"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
