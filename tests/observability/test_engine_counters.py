"""CPU tests for the engines' generated-token counter window, against local HTTP servers playing ``/metrics``."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from slime.observability.engine_counters import GenerationWindow

NUM_GPUS = 0

METRICS = """# HELP sglang:generation_tokens_total Number of generation tokens processed.
# TYPE sglang:generation_tokens_total counter
sglang:generation_tokens_total{{model_name="/models/a b"}} {first}
sglang:generation_tokens_total{{model_name="other"}} {second}
sglang:generation_tokens_created{{model_name="other"}} 1.7e+09
sglang:prompt_tokens_total{{model_name="other"}} 999999.0
"""


class _Engine:
    """A server whose ``/metrics`` reports ``tokens`` generated tokens, split over two label sets."""

    def __init__(self, tokens):
        self.tokens, engine = tokens, self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = METRICS.format(first=engine.tokens - 2.0, second=2.0).encode()
                self.send_response(200 if self.path == "/metrics" and engine.tokens is not None else 503)
                self.end_headers()
                self.wfile.write(body if engine.tokens is not None else b"")

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def engines():
    pair = [_Engine(1000.0), _Engine(50.0)]
    yield pair
    for engine in pair:
        engine.close()


@pytest.mark.unit
def test_window_adds_each_engine_once_and_reports_numerator_and_denominator(engines):
    first, second = engines
    window = GenerationWindow([first.url, second.url, first.url])  # an engine listed twice is one engine
    first.tokens += 300.0
    second.tokens += 120.0
    samples = [SimpleNamespace(response_length=n) for n in (200, 100, 120)]
    metrics = window.metrics("perf/", samples=samples)

    assert metrics["perf/engine_generation_window_valid"] == 1
    assert metrics["perf/engine_generation_engine_count"] == 2
    assert metrics["perf/engine_generation_tokens"] == 420.0
    assert metrics["perf/engine_generation_response_tokens"] == 420  # the rollout's own count agrees
    seconds = metrics["perf/engine_generation_window_seconds"]
    assert seconds > 0
    assert metrics["perf/engine_generation_tokens_per_sec"] == pytest.approx(420.0 / seconds)


@pytest.mark.unit
@pytest.mark.parametrize("after", [10.0, None], ids=["counter reset by a restart", "engine not answering"])
def test_reset_or_missing_engine_makes_the_window_invalid_not_zero(engines, after):
    first, second = engines
    window = GenerationWindow([first.url, second.url])
    first.tokens += 300.0
    second.tokens = after
    metrics = window.metrics("eval/")

    assert metrics["eval/engine_generation_window_valid"] == 0
    assert "eval/engine_generation_tokens" not in metrics
    assert "eval/engine_generation_tokens_per_sec" not in metrics


@pytest.mark.unit
def test_no_engine_is_an_invalid_window():
    assert GenerationWindow([]).metrics("perf/")["perf/engine_generation_window_valid"] == 0
