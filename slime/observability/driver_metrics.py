"""Driver-side step timing: one monotonic bracket per training step, split into named phases.

The bracket opens right before ``rollout_manager.generate`` and closes when the next generation can
start (weights pushed to the rollout engines and their KV cache onloaded). Evaluation and startup are
outside it. ``perf/step_time`` (trainer wait + train) is a different quantity and is left as it is.
"""

import time


class StepClock:
    """Wall clock of one driver step; ``mark(name)`` closes the phase that started at the previous mark."""

    def __init__(self):
        self._start = self._last = time.monotonic()
        self._phases: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.monotonic()
        self._phases[name] = self._phases.get(name, 0.0) + now - self._last
        self._last = now

    def metrics(self) -> dict[str, float]:
        """``perf/e2e_step_time`` up to the last mark, plus ``perf/e2e_<phase>_time`` for every phase."""
        metrics = {f"perf/e2e_{name}_time": seconds for name, seconds in self._phases.items()}
        metrics["perf/e2e_step_time"] = self._last - self._start
        return metrics


def reported_successful_updates(train_results, previous: int) -> int:
    """The actor's count of successful optimizer updates after a train call; ``previous`` if it reported none."""
    for result in train_results or []:
        if isinstance(result, dict) and result.get("successful_updates") is not None:
            return int(result["successful_updates"])
    return previous
