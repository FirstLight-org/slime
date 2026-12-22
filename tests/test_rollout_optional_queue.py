"""The rollout manager only needs straw when the queue transport is selected."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from slime.data.checkpoint import RestorePlan
from slime.ray.rollout import RolloutManager
from slime.ray.serving import ServingDeployment

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def _manager(transport, source, recovery=None):
    # Exercise the actual methods locally without starting Ray or any workers.
    manager_type = vars(RolloutManager)["__ray_metadata__"].modified_class
    manager = object.__new__(manager_type)
    manager.args = SimpleNamespace(rollout_data_transport=transport)
    manager.data_source = source
    manager.controller = object()
    manager._recovery_admission_was_paused = None
    manager.recovery = recovery
    manager.batch_builder = SimpleNamespace()
    return manager


def _attach(manager):
    deployment = ServingDeployment(
        placements={"rollout": None},
        servers={},
        controller=manager.controller,
        restore_plan=RestorePlan(),
        routers={},
        engine_lock=None,
    )
    manager.attach_training(manager.args, deployment)
    assert manager.batch_builder.args is manager.args


@pytest.fixture
def without_straw(monkeypatch):
    # Force a fresh import even when another test already loaded the queue module.
    monkeypatch.delitem(sys.modules, "slime.data.queue_data_source", raising=False)
    monkeypatch.setitem(sys.modules, "straw.coordinator", None)


@pytest.mark.parametrize("transport", ["object-store", "nixl"])
def test_attach_without_straw(without_straw, transport):
    manager = _manager(transport, SimpleNamespace())
    _attach(manager)
    # A driver can also recover from saved debug rollouts without a queue.
    manager.recovery = Mock(restore_plan=RestorePlan(), checkpoint=None)
    _attach(manager)
    manager.recovery.reconcile_checkpoint.assert_called_once_with()
    manager.recovery.reconcile_collection.assert_not_called()


@pytest.mark.parametrize("transport", ["object-store", "nixl"])
def test_source_state_without_straw(without_straw, transport):
    manager = _manager(transport, SimpleNamespace())
    assert manager._source_state() is None
    manager.data_source.state_dict = lambda: {"cursor": 7}
    assert manager._source_state() == {"cursor": 7}


def test_straw_reconciles_only_queue_sources(monkeypatch):
    class QueueDataSource:
        execution_id = "reader"

        def manager_state(self):
            return {"reader_generation": 3}

    monkeypatch.setitem(sys.modules, "slime.data.queue_data_source", SimpleNamespace(QueueDataSource=QueueDataSource))
    recovery = Mock(restore_plan=RestorePlan(), checkpoint=None)
    manager = _manager("straw", QueueDataSource(), recovery)
    _attach(manager)
    recovery.reconcile_collection.assert_called_once_with(manager.controller, "reader")
    assert manager._source_state() == {"reader_generation": 3}

    manager.data_source = SimpleNamespace(state_dict=lambda: {"cursor": 4})
    _attach(manager)
    recovery.reconcile_collection.assert_called_once()
    assert manager._source_state() == {"cursor": 4}
