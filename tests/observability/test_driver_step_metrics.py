"""CPU test of the driver's step bracket in ``train.train``.

Fake Ray handles advance a fake monotonic clock, so the reported times are exact: the bracket covers
generation, training and the weight push with its onloads, and leaves evaluation and startup out.
"""

from argparse import Namespace

import pytest

import train as train_script
from slime.observability import driver_metrics, logging_utils
from slime.observability.train_metric_utils import count_optimizer_update

NUM_GPUS = 0


class _Handle:
    """Stands in for a Ray actor handle: ``handle.method.remote(...)`` runs ``costs[method]`` seconds inline."""

    def __init__(self, clock, costs, calls):
        self._clock, self._costs, self._calls = clock, costs, calls

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self._clock[0] += self._costs.get(name, 0.0)
            self._calls.append((name, kwargs))

        return type("Method", (), {"remote": staticmethod(call)})


class _Actor:
    def __init__(self, clock, calls):
        self._clock, self._calls = clock, calls
        self.updates = 0

    def update_weights(self):
        self._clock[0] += 5.0
        self._calls.append(("update_weights", {}))

    def async_train(self, rollout_id, rollout_data_ref):
        self._clock[0] += 20.0
        self.updates += 1
        return [{"successful_updates": self.updates}]


@pytest.mark.unit
def test_step_bracket_covers_generate_train_sync_and_excludes_eval(monkeypatch):
    clock, calls, rows = [0.0], [], []
    costs = {"generate": 10.0, "offload": 1.0, "onload_weights": 0.5, "onload_kv": 2.0, "eval": 100.0}
    actor = _Actor(clock, calls)
    monkeypatch.setattr(driver_metrics.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(train_script.ray, "get", lambda value: value)
    monkeypatch.setattr(train_script, "create_training_models", lambda *a, **k: (actor, None))
    monkeypatch.setattr(logging_utils.wandb, "log", rows.append)  # nothing is sent to W&B
    args = Namespace(
        release_train=False, offload_rollout=True, offload_train=True, check_weight_update_equal=False,
        num_rollout=2, start_rollout_id=0, eval_interval=1, skip_eval_before_train=False, save_interval=None,
        use_critic=False, use_wandb=True, use_tensorboard=False, wandb_always_use_train_step=False,
    )  # fmt: skip

    train_script.train(args, None, _Handle(clock, costs, calls), num_rollout_per_epoch=None, restore_plan=None)

    assert [row["rollout/step"] for row in rows] == [0, 1]
    for step, row in enumerate(rows):
        assert row["perf/e2e_generate_time"] == 10.0
        assert row["perf/e2e_train_time"] == 21.0  # rollout offload + trainer
        assert row["perf/e2e_sync_time"] == 7.5  # weight onload + update_weights + KV onload
        assert row["perf/e2e_step_time"] == 38.5  # no evaluation (100 s each) inside
        assert row["perf/successful_updates"] == step + 1
    evals = [kwargs["successful_updates"] for name, kwargs in calls if name == "eval"]
    assert evals == [0, 1, 2]  # before training, then after each update


@pytest.mark.unit
def test_skipped_optimizer_step_is_not_counted():
    role = "test-role"
    assert count_optimizer_update(role, 0.37) == 1
    assert count_optimizer_update(role, float("nan")) == 1  # train_one_step leaves grad_norm non-finite on a skip
    assert count_optimizer_update(role, None) == 2  # clip_grad off: optimizer.step() ran, no norm reported
