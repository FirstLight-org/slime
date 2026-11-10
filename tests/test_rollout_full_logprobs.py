"""Full-vocabulary rollout log-prob rows reach the training batch unchanged."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest

from slime.data.batch_builder import BatchBuilder
from slime.utils.types import Sample

NUM_GPUS = 0


def rows(*values):
    array = np.asarray(values, dtype="<f4")
    return array, [base64.b64encode(row.tobytes()).decode("ascii") for row in array]


def append(sample, tokens, encoded, version="1"):
    meta_info = {"finish_reason": {"type": "stop"}, "weight_version": version}
    if encoded is not None:
        meta_info["full_logprobs"] = encoded
    sample.append_response_tokens(tokens=tokens, log_probs=[-0.5] * len(tokens), meta_info=meta_info)


@pytest.mark.unit
def test_rows_accumulate_across_generation_segments():
    first, first_encoded = rows([-0.25, -1.5, -3.0], [-2.0, -0.125, float("-inf")])
    second, second_encoded = rows([-1.0, -1.0, -1.0])
    sample = Sample(tokens=[7])
    append(sample, [1, 2], first_encoded)
    append(sample, [0], second_encoded, version="2")
    assert sample.rollout_full_logprobs.dtype == np.float32
    assert sample.rollout_full_logprobs.tobytes() == np.concatenate((first, second)).tobytes()
    assert sample.weight_versions == ["1", "2"]


@pytest.mark.unit
def test_rows_must_match_the_generated_tokens():
    _, encoded = rows([-0.25, -1.5], [-2.0, -0.125])
    with pytest.raises(ValueError, match="one row per generated token"):
        append(Sample(tokens=[7]), [1], encoded)
    with pytest.raises(ValueError, match="one non-empty vocabulary width"):
        append(Sample(tokens=[7]), [1, 2], [encoded[0], rows([-1.0])[1][0]])
    sample = Sample(tokens=[7])
    append(sample, [1], None)
    with pytest.raises(ValueError, match="every earlier response token"):
        append(sample, [2], encoded[:1])


def finished(index, encoded):
    sample = Sample(index=index, group_index=index, tokens=[7], reward=1.0)
    append(sample, [1, 2], encoded)
    return sample


@pytest.mark.unit
def test_batch_carries_rows_and_weight_versions():
    builder = BatchBuilder(
        SimpleNamespace(
            custom_reward_post_process_path=None,
            custom_convert_samples_to_train_data_path=None,
            advantage_estimator="ppo",
            rewards_normalization=False,
            reward_key=None,
        )
    )
    array, encoded = rows([-0.25, -1.5], [-2.0, -0.125])
    data = builder.convert([finished(0, encoded), finished(1, encoded)])
    assert data["weight_versions"] == [["1"], ["1"]]
    assert [item.tobytes() for item in data["rollout_full_logprobs"]] == [array.tobytes()] * 2
    assert "rollout_full_logprobs" not in builder.convert([finished(0, None), finished(1, None)])
    with pytest.raises(ValueError, match="every sample or none"):
        builder.convert([finished(0, encoded), finished(1, None)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
