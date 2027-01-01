import json
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sentinelops.live.observe import (
    OUTSTANDING_LIMIT,
    SERVER_MEMORY_BYTES,
    SERVERS,
    SITE,
    BlindError,
    Prometheus,
    lab_topology,
    observe,
)

LIVE = Path(__file__).parents[2] / "live"


class FakePrometheus(Prometheus):
    """Answers each query with the first entry whose key appears in it."""

    def __init__(self, values: dict[str, dict[str, float]]) -> None:
        super().__init__("http://unused")
        self.values = values

    def query(self, expression: str) -> dict[str, float]:
        return next((v for key, v in self.values.items() if key in expression), {})


def _healthy() -> dict[str, dict[str, float]]:
    return {
        "up{": {"": 1.0},
        "dnsdist_queries": {"": 50.0},
        "dnsdist_responses": {"": 48.0},
        "servfail": {"": 3.0},
        "downstream_timeouts": {"": 1.5},
        "no_policy": {"": 0.5},
        "latency_bucket": {"": 0.9},
        "outstanding": {"": 4.0},
        "server_responses": {"dns-1": 0.0, "dns-2": 25.0, "dns-3": 25.0},
        "cpu": {"dns-2": 0.02, "dns-3": 1.7},
        "memory": {"dns-2": SERVER_MEMORY_BYTES / 4, "dns-3": 0.0},
    }


def test_maps_metrics_to_an_observation() -> None:
    obs = observe(FakePrometheus(_healthy()), tick=7)

    site = obs.sites[SITE]
    assert obs.tick == 7
    assert (site.qps, site.ok_replies, site.failed_replies) == (50.0, 45.0, 5.0)
    assert (site.p95_latency_ms, site.queue_depth, site.loss) == (0.9, 4.0, None)
    down, busy = obs.servers[SERVERS[0]], obs.servers[SERVERS[1]]
    assert (down.served_qps, down.cpu, down.mem) == (0.0, None, None)
    assert (busy.served_qps, busy.cpu, busy.mem) == (25.0, 0.02, 0.25)
    assert obs.servers[SERVERS[2]].cpu == 1.0


def test_an_unknown_part_makes_the_failure_count_unknown() -> None:
    values = _healthy()
    del values["downstream_timeouts"]
    site = observe(FakePrometheus(values), tick=0).sites[SITE]
    assert site.ok_replies is None
    assert site.failed_replies is None


@pytest.mark.parametrize("up", [{}, {"": 0.0}])
def test_blind_without_current_balancer_metrics(up: dict[str, float]) -> None:
    with pytest.raises(BlindError):
        observe(FakePrometheus({**_healthy(), "up{": up}), tick=0)


def test_topology_matches_the_lab_files() -> None:
    compose, balancer = (LIVE / "compose.yaml").read_text(), (LIVE / "dnsdist.conf").read_text()
    topology = lab_topology()
    assert all(f"  {server}:\n" in compose for server in topology.servers)
    assert f"mem_limit: {SERVER_MEMORY_BYTES // 1024**2}m" in compose
    assert f"setMaxUDPOutstanding({OUTSTANDING_LIMIT})" in balancer


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, object]]]:
    """A web server that answers ``/api/v1/query`` from a dictionary."""
    answers: dict[str, object] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["query"][0]
            body = json.dumps(answers.get(query, "nonsense")).encode()
            self.send_response(200 if query in answers else 400)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None: ...

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{http.server_port}", answers
    finally:
        http.shutdown()
        http.server_close()


def test_reads_prometheus_answers(server: tuple[str, dict[str, object]]) -> None:
    url, answers = server
    answers['rate(x{job="dns"}[5s])'] = {
        "data": {
            "result": [
                {"metric": {"server": "dns-1"}, "value": [1.0, "2.5"]},
                {"metric": {"server": "dns-2"}, "value": [1.0, "NaN"]},
                {"metric": {}, "value": [1.0, "4"]},
            ]
        }
    }
    assert Prometheus(url).query('rate(x{job="dns"}[5s])') == {"dns-1": 2.5, "": 4.0}


def test_unreadable_prometheus_means_blind(server: tuple[str, dict[str, object]]) -> None:
    url, answers = server
    answers["odd"] = {"data": None}
    for query in ("odd", "refused"):
        with pytest.raises(BlindError):
            Prometheus(url).query(query)
    with pytest.raises(BlindError):
        Prometheus("http://127.0.0.1:9").query("up")
