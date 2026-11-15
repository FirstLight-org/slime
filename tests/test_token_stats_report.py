"""CPU tests for the per-token |trainer log-prob - rollout log-prob| statistics of a train step.

The statistics leave ``loss_function`` beside the summed "values" and are merged by
``reduce_token_stats``. They must equal torch computed directly over every valid response token of the
step, however the tokens are split over micro-batches or context-parallel ranks.
"""

from __future__ import annotations

from argparse import Namespace

import pytest
import torch

# Importing the helpers installs the megatron.core.mpu stub; it must precede the slime imports.
from _cp_dist_helpers import cp_chunk_response_tensor, stub_megatron_in_worker

from slime.backends.megatron_utils.cp_utils import get_masked_token_stats
from slime.backends.megatron_utils.loss import loss_function
from slime.observability.train_metric_utils import TOKEN_STATS_SUFFIX, reduce_token_stats

NUM_GPUS = 0
VOCAB = 12
NAME = "rollout_train_logprobs_abs_diff"


@pytest.fixture
def group(monkeypatch):
    """One rank: the DP*CP reductions have nothing to add."""
    import torch.distributed as dist
    from megatron.core import mpu

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, group=None, op=None: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    stub_megatron_in_worker(cp_size=1, cp_rank=0)
    return object()


def _args(**overrides):
    values = dict(
        loss_type="policy_loss", calculate_per_token_loss=True, recompute_loss_function=False, allgather_cp=False,
        advantage_estimator="grpo", pg_loss_type=None, use_score_centering=False, use_tis=False,
        get_mismatch_metrics=False, use_rollout_logprobs=False, use_kl_loss=False, use_opsm=False,
        use_unbiased_kl=False, entropy_coef=0.0, eps_clip=0.2, eps_clip_high=0.2, eps_clip_c=None,
        rollout_temperature=1.0, rollout_top_p=1.0, rollout_top_k=-1, log_probs_chunk_size=2,
        opd_full_vocab=False, opd_teacher_top_k=0, custom_pg_loss_reducer_function_path=None,
        custom_tis_function_path=None, rollout_data_transport="object-store",
    )  # fmt: skip
    return Namespace(**(values | overrides))


def _micro_batch(seed, response_lengths, masks):
    """Samples with 3 prompt tokens each; trainer and rollout log-probs differ by a known amount per token."""
    generator = torch.Generator().manual_seed(seed)
    totals = [3 + r for r in response_lengths]
    rollout = [-torch.rand(r, generator=generator) for r in response_lengths]
    diffs = [torch.randn(r, generator=generator) for r in response_lengths]
    batch = dict(
        total_lengths=totals,
        response_lengths=response_lengths,
        unconcat_tokens=[torch.randint(0, VOCAB, (t,), generator=generator) for t in totals],
        loss_masks=[torch.tensor(m) for m in masks],
        rollout_mask_sums=[torch.tensor(float(sum(m))) for m in masks],
        rollout_log_probs=rollout,
        log_probs=[q + d for q, d in zip(rollout, diffs, strict=True)],
        advantages=[torch.randn(r, generator=generator) for r in response_lengths],
    )
    logits = torch.randn(1, sum(totals), VOCAB, generator=generator)
    valid = torch.cat([d[torch.tensor(m, dtype=torch.bool)] for d, m in zip(diffs, masks, strict=True)])
    return batch, logits, valid.abs().double()


def _report(micro_batches, group, **arg_overrides):
    args = _args(**arg_overrides)
    logs = [loss_function(args, batch, len(micro_batches), 4, logits)[2] for batch, logits, _ in micro_batches]
    return logs, reduce_token_stats(logs, dp_with_cp_group=group)


def test_statistics_cover_every_valid_token_of_the_step(group):
    micro_batches = [
        _micro_batch(0, [4, 2], [[1, 0, 1, 1], [1, 1]]),
        _micro_batch(1, [5], [[0, 1, 1, 0, 1]]),
        _micro_batch(2, [1, 3, 2], [[1], [0, 0, 0], [1, 1]]),
    ]
    logs, report = _report(micro_batches, group)
    expected = torch.cat([valid for _, _, valid in micro_batches])

    assert report[f"{NAME}_count"] == expected.numel() == 11
    assert report[f"{NAME}_mean"] == pytest.approx(expected.mean().item(), rel=1e-6)
    assert report[f"{NAME}_max"] == pytest.approx(expected.max().item(), rel=1e-6)
    assert report[f"{NAME}_min"] == pytest.approx(expected.min().item(), rel=1e-6)
    assert report[f"{NAME}_std"] == pytest.approx(expected.std().item(), rel=1e-6)  # torch.std: correction=1
    # A mean of the per-micro-batch means is a different number; the merge must not produce it.
    mean_of_means = torch.stack([valid.mean() for _, _, valid in micro_batches]).mean().item()
    assert report[f"{NAME}_mean"] != pytest.approx(mean_of_means)
    # The existing metric keeps its place in the summed keys / values; the statistics are not among them.
    assert "train_rollout_logprob_abs_diff" in logs[0]["keys"]
    assert not any(key.endswith(TOKEN_STATS_SUFFIX) for key in logs[0]["keys"])
    assert len(logs[0]["keys"]) + 1 == logs[0]["values"].numel()


def test_score_centering_objective_compares_the_training_forward(group):
    """With score centering the compared log-probs come from the loss forward."""
    batch, logits, _ = _micro_batch(3, [3, 2], [[1, 0, 1], [1, 1]])
    # A sampler distribution per response token: its top-3 head and the sampled token's log-prob.
    sampler = [torch.randn(r, VOCAB).log_softmax(-1) for r in batch["response_lengths"]]
    heads = [q.topk(3) for q in sampler]
    batch |= dict(
        rollout_topk_token_ids=[head.indices for head in heads],
        rollout_topk_log_probs=[head.values for head in heads],
        rollout_log_probs=[
            q.gather(-1, tokens[-r:, None]).squeeze(-1)
            for q, tokens, r in zip(sampler, batch["unconcat_tokens"], batch["response_lengths"], strict=True)
        ],
    )
    _, report = _report(
        [(batch, logits, None)], group,
        use_score_centering=True, score_centering_top_k=3, use_tis=True, tis_clip_low=0.0, tis_clip=2.0,
        rollout_temperature=0.8,
    )  # fmt: skip

    expected, offset = [], 0
    for tokens, total, response, mask, rollout in zip(
        batch["unconcat_tokens"], batch["total_lengths"], batch["response_lengths"], batch["loss_masks"],
        batch["rollout_log_probs"], strict=True,
    ):  # fmt: skip
        rows = (logits[0, offset + total - response - 1 : offset + total - 1] / 0.8).log_softmax(-1)
        forward = rows.gather(-1, tokens[-response:, None]).squeeze(-1)
        expected.append((forward - rollout).abs()[mask.bool()])
        offset += total
    expected = torch.cat(expected).double()
    assert report[f"{NAME}_count"] == 4
    assert report[f"{NAME}_mean"] == pytest.approx(expected.mean().item(), rel=1e-5)
    assert report[f"{NAME}_max"] == pytest.approx(expected.max().item(), rel=1e-5)
    assert report[f"{NAME}_std"] == pytest.approx(expected.std().item(), rel=1e-5)


def test_no_valid_token_reports_only_the_count_and_one_token_has_no_std(group):
    _, empty = _report([_micro_batch(4, [3, 2], [[0, 0, 0], [0, 0]])], group)
    assert empty == {f"{NAME}_count": 0}

    micro_batch = _micro_batch(5, [3, 2], [[0, 1, 0], [0, 0]])
    _, single = _report([micro_batch], group)
    value = micro_batch[2].item()
    assert single[f"{NAME}_count"] == 1
    assert single[f"{NAME}_mean"] == single[f"{NAME}_min"] == single[f"{NAME}_max"] == pytest.approx(value, rel=1e-6)
    assert f"{NAME}_std" not in single


def test_context_parallel_ranks_split_the_tokens_without_overlap(group):
    """Each CP rank reports its own chunks; merging the ranks gives the statistics of the whole responses."""
    totals, responses = [21, 14], [16, 9]
    generator = torch.Generator().manual_seed(6)
    masks = [torch.randint(0, 2, (r,), generator=generator) for r in responses]
    values = [torch.randn(r, generator=generator).abs() for r in responses]
    per_rank = []
    for cp_rank in range(2):
        stub_megatron_in_worker(cp_size=2, cp_rank=cp_rank)
        chunks = [cp_chunk_response_tensor(v, t, r) for v, t, r in zip(values, totals, responses, strict=True)]
        stats = get_masked_token_stats(torch.cat(chunks), totals, responses, masks)
        per_rank.append({"token_stats": {NAME + TOKEN_STATS_SUFFIX: stats}})
    stub_megatron_in_worker(cp_size=1, cp_rank=0)

    report = reduce_token_stats(per_rank, dp_with_cp_group=group)  # ranks merge exactly like micro-batches
    expected = torch.cat([v[m.bool()] for v, m in zip(values, masks, strict=True)]).double()
    assert report[f"{NAME}_count"] == expected.numel()
    assert report[f"{NAME}_mean"] == pytest.approx(expected.mean().item(), rel=1e-6)
    assert report[f"{NAME}_min"] == pytest.approx(expected.min().item(), rel=1e-6)
    assert report[f"{NAME}_max"] == pytest.approx(expected.max().item(), rel=1e-6)
    assert report[f"{NAME}_std"] == pytest.approx(expected.std().item(), rel=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
