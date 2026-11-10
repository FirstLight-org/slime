import sys
import types
from argparse import Namespace

import pytest

from slime.backends.megatron_utils.update_weight import create_weight_updater

NUM_GPUS = 0


class _FakeUpdater:
    def __init__(self, args, model, weights_getter, *, model_name, quantization_config, weight_source=None):
        self.args = args
        self.weight_source = weight_source
        self.model = model
        self.weights_getter = weights_getter
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "transport", "colocate", "module_name", "class_name"),
    [
        pytest.param("delta", "disk", False, "update_weight_from_disk_delta", "UpdateWeightFromDiskDelta", id="delta"),
        pytest.param("full", "disk", False, "update_weight_from_disk", "UpdateWeightFromDisk", id="disk"),
        pytest.param("full", "nccl", True, "update_weight_from_tensor", "UpdateWeightFromTensor", id="colocated"),
        pytest.param(
            "full",
            "nccl",
            False,
            "update_weight_from_distributed",
            "UpdateWeightFromDistributed",
            id="distributed",
        ),
    ],
)
def test_create_weight_updater_selects_implementation(monkeypatch, mode, transport, colocate, module_name, class_name):
    full_module_name = f"slime.backends.megatron_utils.update_weight.{module_name}"
    fake_module = types.ModuleType(full_module_name)
    setattr(fake_module, class_name, _FakeUpdater)
    monkeypatch.setitem(sys.modules, full_module_name, fake_module)

    args = Namespace(
        update_weight_mode=mode,
        update_weight_transport=transport,
        update_weight_start_version=7,
        colocate=colocate,
    )
    model = [object()]

    def weights_getter():
        return {"weight": object()}

    updater = create_weight_updater(
        args,
        model,
        weights_getter,
        model_name="model",
        quantization_config={"quant_method": "test"},
    )

    assert isinstance(updater, _FakeUpdater)
    assert updater.args is args
    assert updater.model is model
    assert updater.weights_getter is weights_getter
    assert updater.model_name == "model"
    assert updater.quantization_config == {"quant_method": "test"}
    assert updater.weight_version == 7


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mode", "transport", "colocate", "module_name", "class_name"),
    [
        pytest.param("full", "nccl", True, "update_weight_from_tensor", "UpdateWeightFromTensor", id="colocated"),
        pytest.param(
            "full", "nccl", False, "update_weight_from_distributed", "UpdateWeightFromDistributed", id="distributed"
        ),
        pytest.param("full", "disk", False, "update_weight_from_disk", "UpdateWeightFromDisk", id="disk"),
        pytest.param("delta", "disk", False, "update_weight_from_disk_delta", "UpdateWeightFromDiskDelta", id="delta"),
    ],
)
def test_weight_source_is_passed_to_full_nccl_sync_only(
    monkeypatch, mode, transport, colocate, module_name, class_name
):
    full_module_name = f"slime.backends.megatron_utils.update_weight.{module_name}"
    fake_module = types.ModuleType(full_module_name)
    setattr(fake_module, class_name, _FakeUpdater)
    monkeypatch.setitem(sys.modules, full_module_name, fake_module)
    args = Namespace(update_weight_mode=mode, update_weight_transport=transport, colocate=colocate)
    weight_source = object()

    def create():
        return create_weight_updater(
            args, [object()], dict, model_name="model", quantization_config=None, weight_source=weight_source
        )

    if transport == "nccl":
        assert create().weight_source is weight_source
    else:
        with pytest.raises(ValueError, match="weight_source requires"):
            create()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
