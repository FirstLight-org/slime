"""CPU test for the per-GPU trainer throughput that ``log_perf_data`` reports beside the whole-trainer rate."""

from argparse import Namespace

# Installs the megatron.core.mpu stub; must precede the slime imports (see _cp_dist_helpers).
import _cp_dist_helpers  # noqa: F401
import pytest

from slime.observability import logging_utils
from slime.observability.timer import Timer
from slime.observability.train_metric_utils import log_perf_data

NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize(("nodes", "gpus_per_node"), [(1, 8), (1, 4), (2, 8)])
def test_tokens_per_gpu_counts_every_sample_once_and_takes_the_gpu_count_from_args(monkeypatch, nodes, gpus_per_node):
    import torch.distributed as dist
    from megatron.core import mpu

    # The logging rank: TP rank 0 of the last pipeline stage, DP*CP rank 0.
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda: True, raising=False)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda with_context_parallel=False: 0, raising=False)
    monkeypatch.setattr(dist, "get_world_size", lambda: nodes * gpus_per_node)
    rows = []
    monkeypatch.setattr(logging_utils.wandb, "log", rows.append)  # nothing is sent to W&B

    timer = Timer()
    timer.reset()
    timer.add("actor_train", 4.0)
    timer.seq_lens = [100, 250, 50]  # total lengths of the whole rollout batch, as process_rollout_data sets them
    args = Namespace(
        use_wandb=True, use_tensorboard=False, wandb_always_use_train_step=False,
        actor_num_nodes=nodes, actor_num_gpus_per_node=gpus_per_node,
        hidden_size=8, ffn_hidden_size=16, num_attention_heads=2, num_query_groups=2, kv_channels=4, num_layers=2,
        vocab_size=16,
        num_experts=None, moe_ffn_hidden_size=None, moe_layer_freq=1, moe_router_topk=1,
    )  # fmt: skip
    log_perf_data(7, args)

    (row,) = rows
    assert row["perf/trainer_tokens"] == 400
    assert row["perf/trainer_gpu_count"] == nodes * gpus_per_node
    assert row["perf/trainer_tokens_per_gpu_per_sec"] == pytest.approx(400 / 4.0 / (nodes * gpus_per_node))
    assert row["perf/actor_train_tok_per_s"] == 100.0  # the whole-trainer rate is not divided by the GPU count
    assert row["rollout/step"] == 7
