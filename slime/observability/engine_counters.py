"""Generated-token counters of the rollout engines, read around one generation window.

SGLang adds the generated tokens of every finished request to ``sglang:generation_tokens_total``.
Each engine keeps one such counter in its HTTP process, so tensor-parallel ranks are not counted
twice. The counter's increase over a window in which the engines only serve this rollout, divided by
the window's wall time, is the engines' aggregate generation throughput. It is not a decode-kernel
rate: the window also holds prefill, scheduling and whatever else runs between the two reads
(reward calls, for a training rollout).
"""

import logging
import time

import requests

logger = logging.getLogger(__name__)

COUNTER = "sglang:generation_tokens_total"


def parse_counter(metrics_text: str, name: str = COUNTER) -> float | None:
    """Sum of the samples of counter ``name`` in a Prometheus text exposition; ``None`` if it has none."""
    total = None
    for line in metrics_text.splitlines():
        if not line.startswith(name) or line[len(name) : len(name) + 1] not in ("{", " "):
            continue  # a comment, another metric, or a longer name such as ``<name>_created``
        value = line[line.rindex("}") + 1 :] if "{" in line else line[len(name) :]
        total = (total or 0.0) + float(value.split()[0])
    return total


def read_generated_tokens(engine_urls: list[str], timeout: float = 10.0) -> dict[str, float | None]:
    """The counter of every distinct engine; ``None`` for an engine whose ``/metrics`` gave no counter."""
    session = requests.Session()
    session.trust_env = False  # engines are addressed directly, never through a proxy from the environment
    counters: dict[str, float | None] = {}
    for url in dict.fromkeys(engine_urls):
        try:
            response = session.get(f"{url}/metrics", timeout=timeout)
            response.raise_for_status()
            counters[url] = parse_counter(response.text)
        except Exception as exc:
            logger.warning(f"Cannot read {COUNTER} from {url}: {exc}")
            counters[url] = None
    return counters


class GenerationWindow:
    """Opens at construction (first counter read) and closes at ``metrics`` (second read)."""

    def __init__(self, engine_urls: list[str]):
        self._urls = list(dict.fromkeys(engine_urls))
        self._before = read_generated_tokens(self._urls)
        self._start = time.monotonic()

    def metrics(self, prefix: str, samples: list | None = None) -> dict[str, float]:
        """The window's throughput with its numerator, denominator, engine count and validity.

        The window is valid when every engine gave a counter at both ends and no counter went down
        (a restarted engine starts again from zero). An invalid window reports no token count and no
        rate. ``samples``, when given, adds the response tokens the rollout itself recorded, to check
        the counters' coverage against.
        """
        seconds = time.monotonic() - self._start
        after = read_generated_tokens(self._urls)
        deltas = [
            None if before is None or after[url] is None else after[url] - before
            for url, before in self._before.items()
        ]
        valid = bool(deltas) and seconds > 0 and all(delta is not None and delta >= 0 for delta in deltas)
        metrics = {
            f"{prefix}engine_generation_window_valid": int(valid),
            f"{prefix}engine_generation_engine_count": len(self._urls),
            f"{prefix}engine_generation_window_seconds": seconds,
        }
        if valid:
            metrics[f"{prefix}engine_generation_tokens"] = sum(deltas)
            metrics[f"{prefix}engine_generation_tokens_per_sec"] = sum(deltas) / seconds
        if samples is not None:
            metrics[f"{prefix}engine_generation_response_tokens"] = sum(sample.response_length for sample in samples)
        return metrics
