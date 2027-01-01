"""Crashes a real DNS server in the lab. Needs Docker, so it only runs when asked to."""

import json
import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SENTINELOPS_LAB") != "1", reason="set SENTINELOPS_LAB=1 to run the Docker lab"
)

COMPOSE = ["docker", "compose", "-f", str(Path(__file__).parents[2] / "live" / "compose.yaml")]


def _compose(*args: str, check: bool = True) -> str:
    done = subprocess.run(
        [*COMPOSE, *args], capture_output=True, text=True, encoding="utf-8", timeout=600
    )
    assert not check or done.returncode == 0, done.stderr
    return done.stdout


def _seconds() -> list[dict]:
    lines = _compose("logs", "--no-log-prefix", "--no-color", "traffic").splitlines()
    return [json.loads(line) for line in lines if line.startswith('{"second"')]


def _wait_for_seconds(count: int) -> list[dict]:
    deadline = time.monotonic() + 60
    while len(seconds := _seconds()) < count:
        assert time.monotonic() < deadline, _compose("logs", "--tail", "20")
        time.sleep(1)
    return seconds


def _ask(server: str) -> str:
    """Query one server directly from the traffic container."""
    code = (
        "import socket\n"
        "from live.traffic import encode_query, judge\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "s.settimeout(2)\n"
        f"s.connect(('{server}', 5300))\n"
        "s.send(encode_query(1, 'host-7.lab.test'))\n"
        "try:\n    print(judge(s.recv(512), '192.0.2.7'))\n"
        "except ConnectionRefusedError:\n    print('refused')\n"
    )
    return _compose("exec", "-T", "traffic", "python", "-c", code).strip()


@pytest.fixture
def lab() -> Iterator[None]:
    _compose("down", "--timeout", "3", check=False)
    try:
        _compose("up", "-d", "--build")
        yield
    finally:
        _compose("down", "--timeout", "3", check=False)


def test_a_crash_fails_queries_until_the_balancer_avoids_the_server(lab: None) -> None:
    healthy = _wait_for_seconds(5)
    assert all(second["ok"] == second["sent"] == 50 for second in healthy)
    assert _ask("dns-1") == "ok"

    _compose("exec", "-T", "dns-1", "sh", "-c", "kill -9 $(cat /run/lab/dns.pid)")
    after = _wait_for_seconds(len(_seconds()) + 12)[len(healthy) :]

    assert sum(second["timeout"] for second in after) > 0
    assert all(second["ok"] == second["sent"] for second in after[-3:])
    # The host is still up with nothing listening, and nothing restarted the process.
    assert "dns-1" in _compose("ps", "--services", "--status", "running").split()
    assert _ask("dns-1") == "refused"

    _compose("restart", "--timeout", "3", "dns-1")
    deadline = time.monotonic() + 20
    while _ask("dns-1") != "ok":
        assert time.monotonic() < deadline, "dns-1 did not come back"
        time.sleep(1)


def test_the_lab_is_closed_off(lab: None) -> None:
    ids = _compose("ps", "-q").split()
    assert len(ids) == 5
    inspected = subprocess.run(
        ["docker", "inspect", *ids], capture_output=True, text=True, encoding="utf-8", check=True
    )
    for container in json.loads(inspected.stdout):
        assert not any(container["NetworkSettings"]["Ports"].values()), "a port is published"
        assert container["Config"]["User"] not in ("", "0", "root")
        assert "docker.sock" not in json.dumps(container["Mounts"])
    code = "import socket; socket.create_connection(('1.1.1.1', 53), 2)"
    done = subprocess.run(
        [*COMPOSE, "exec", "-T", "traffic", "python", "-c", code], capture_output=True, text=True
    )
    assert done.returncode != 0
    assert "unreachable" in done.stderr
