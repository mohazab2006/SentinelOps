"""Breaks real servers in the lab. Needs Docker, so it only runs when asked to."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SENTINELOPS_LAB") != "1", reason="set SENTINELOPS_LAB=1 to run the Docker lab"
)

WARMUP = 20
"""Seconds the rules measure normal traffic for; shorter than usual to keep the test quick."""

LIVE = Path(__file__).parents[2] / "live"
COMPOSE = ["docker", "compose", "-f", str(LIVE / "compose.yaml")]


def _compose(*args: str, check: bool = True) -> str:
    done = subprocess.run(
        [*COMPOSE, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
        env={**os.environ, "LAB_WARMUP": str(WARMUP), "LAB_STEADY": "5", "LAB_MAX_FIXES": "99"},
    )
    assert not check or done.returncode == 0, done.stderr
    return done.stdout


def _seconds() -> list[dict]:
    lines = _compose("logs", "--no-log-prefix", "--no-color", "traffic").splitlines()
    return [json.loads(line) for line in lines if line.startswith('{"second"')]


def _events(kind: str) -> list[dict]:
    lines = _compose("logs", "--no-log-prefix", "--no-color", "watcher").splitlines()
    events = [json.loads(line) for line in lines if line.startswith("{")]
    return [event for event in events if event["event"] == kind]


def _wait_for_event(kind: str, count: int = 1, seconds: float = 60) -> list[dict]:
    deadline = time.monotonic() + seconds
    while len(events := _events(kind)) < count:
        assert time.monotonic() < deadline, _compose("logs", "--tail", "20")
        time.sleep(1)
    return events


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
        "from sentinelops.live.traffic import encode_query, judge\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "s.settimeout(2)\n"
        f"s.connect(('{server}', 5300))\n"
        "s.send(encode_query(1, 'host-7.lab.test'))\n"
        "try:\n    print(judge(s.recv(512), '192.0.2.7'))\n"
        "except ConnectionRefusedError:\n    print('refused')\n"
    )
    return _compose("exec", "-T", "traffic", "python", "-c", code).strip()


def _queries_the_balancer_lost() -> float:
    code = (
        "import urllib.request\n"
        "print(urllib.request.urlopen('http://balancer:8083/metrics').read().decode())"
    )
    lines = _compose("exec", "-T", "traffic", "python", "-c", code).splitlines()
    return next(float(x.split()[1]) for x in lines if x.startswith("dnsdist_downstream_timeouts "))


@pytest.fixture
def lab() -> Iterator[None]:
    subprocess.run([sys.executable, str(LIVE / "setup.py")], check=True)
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

    _compose("exec", "-T", "dns-1", "sabotage", "crash")
    after = _wait_for_seconds(len(_seconds()) + 12)[len(healthy) :]

    assert sum(second["timeout"] for second in after) > 0
    assert all(second["ok"] == second["sent"] for second in after[-3:])
    assert _queries_the_balancer_lost() > 0  # so the failures show in the metrics too
    # The host is still up with nothing listening, and nothing restarted the process.
    assert "dns-1" in _compose("ps", "--services", "--status", "running").split()
    assert _ask("dns-1") == "refused"

    _compose("restart", "--timeout", "3", "dns-1")
    deadline = time.monotonic() + 20
    while _ask("dns-1") != "ok":
        assert time.monotonic() < deadline, "dns-1 did not come back"
        time.sleep(1)


def test_the_rules_propose_a_restart_but_do_nothing(lab: None) -> None:
    while (status := _wait_for_event("status")[-1])["warming_up"]:
        time.sleep(1)
    assert status["qps"] == pytest.approx(50, abs=5)
    assert all(served > 10 for served in status["served_qps"].values())
    assert _events("proposal") == []
    blind_before = len(_events("blind"))  # usually one, while Prometheus starts

    _compose("exec", "-T", "dns-1", "sabotage", "crash")
    (proposal,) = _wait_for_event("proposal")
    assert (proposal["action"], proposal["target"]) == ("restart", "dns-1")
    time.sleep(5)
    assert _ask("dns-1") == "refused"

    _compose("restart", "--timeout", "3", "dns-1")
    assert _wait_for_event("answering_again")[0]["target"] == "dns-1"

    _compose("stop", "--timeout", "3", "prometheus")
    _wait_for_event("blind", blind_before + 1)
    assert len(_events("proposal")) == 1


def test_repairs_every_kind_of_server_once_approved(lab: None) -> None:
    _wait_for_seconds(3)
    # Together these need each rehearsed fix, and a restart alone would repair none of them.
    # The website comes last: it needs the other two, so if all broke at once, how many
    # proposals it gets would depend on which one failed a moment earlier.
    results = []
    for jobs in ({"dns-1": "bad_data", "db-1": "bad_config"}, {"web-1": "crash_on_bad_config"}):
        drills = [
            subprocess.Popen(
                [sys.executable, str(LIVE / "drill.py"), "--servers", server, "--faults", fault],
                stdout=subprocess.PIPE,
                text=True,
            )
            for server, fault in jobs.items()
        ]
        results += [json.loads(d.communicate(timeout=200)[0].splitlines()[0]) for d in drills]
    assert [(r["server"], r["rehearsed"], r["proposals"]) for r in results] == [
        ("dns-1", True, ["restore_data: fixed"]),
        ("db-1", True, ["restore_config: fixed"]),
        ("web-1", True, ["restore_config: fixed"]),
    ]


def test_repairs_only_the_server_that_started_it(lab: None, tmp_path: Path) -> None:
    _wait_for_seconds(3)
    results = tmp_path / "results.json"
    # In the second one, the culprit looks healthy by its own checks.
    command = [sys.executable, str(LIVE / "chains.py"), "--json", str(results), "--scenarios"]
    done = subprocess.run(
        [*command, "db-config", "dns-record"], capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert [(r["failed"], r["proposals"]) for r in json.loads(results.read_text())] == [
        (["app-1", "db-1", "web-1"], [["db-1", "restore_config", "fixed", None]]),
        (["app-1", "web-1"], [["dns-1", "restore_data", "fixed", "app-1"]]),
    ]


PROPOSE = """
import json, sys
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import RemoteServer
from sentinelops.live.responder import RemoteGuard
from sentinelops.live.rpc import read_key
state = RemoteServer("10.89.53.41", read_key("read")).state()
guard = RemoteGuard("http://10.89.53.50:9100", read_key("propose"))
edit = Edit.parse(json.loads(sys.argv[1]))
evidence = {"rehearsed": True, "trials": []}
print(guard.propose("web-1", Fix.EDIT_CONFIG, state["fingerprint"], evidence, edit, None))
"""


def _carry_out_edit(line: int, new: str) -> str:
    """Propose an edit as the responder would after asking the AI, approve it, await the result."""
    edit = json.dumps(
        {"file": "nginx.conf", "line": line, "old": "        listen 8008;", "new": new}
    )
    number = _compose("exec", "-T", "responder", "python", "-c", PROPOSE, edit).strip()
    _compose("exec", "-T", "guard", "ops", "approve", number)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        overview = json.loads(_compose("exec", "-T", "guard", "ops", "list", "--json"))
        status = next(p["status"] for p in overview["proposals"] if p["id"] == int(number))
        if status not in ("waiting", "approved", "running"):
            return str(status)
        time.sleep(1)
    raise AssertionError("the guard never finished")


def test_edits_a_real_server_and_undoes_an_edit_that_does_not_help(lab: None) -> None:
    config = ("exec", "-T", "web-1", "cat", "/srv/live/config/nginx.conf")
    good = _compose(*config)
    line = next(n for n, text in enumerate(good.splitlines(), 1) if "listen 8080" in text)
    _compose("exec", "-T", "web-1", "sabotage", "old_mistake")
    _wait_for_seconds(2)
    broken = _compose(*config)
    assert _carry_out_edit(line, "        listen 8009;") == "undone"
    assert _compose(*config) == broken
    assert _carry_out_edit(line, "        listen 8080;") == "fixed"
    assert _compose(*config) == good


def _can_connect(container: str, host: str, port: int) -> bool:
    code = f"import socket; socket.create_connection(('{host}', {port}), 2)"
    done = subprocess.run(
        [*COMPOSE, "exec", "-T", container, "python", "-c", code], capture_output=True, text=True
    )
    return done.returncode == 0


def test_the_lab_is_closed_off(lab: None) -> None:
    ids = _compose("ps", "-q").split()
    assert len(ids) == 16
    inspected = subprocess.run(
        ["docker", "inspect", *ids], capture_output=True, text=True, encoding="utf-8", check=True
    )
    for container in json.loads(inspected.stdout):
        assert not any(container["NetworkSettings"]["Ports"].values()), "a port is published"
        assert container["Config"]["User"] not in ("", "0", "root")
        assert "docker.sock" not in json.dumps(container["Mounts"])
    assert not _can_connect("traffic", "1.1.1.1", 53)
    # A spare server, where anything may be tried, can't reach a real one.
    assert _can_connect("responder", "10.89.53.42", 9000)
    assert not _can_connect("db-twin", "10.89.53.42", 9000)
    # Who proposes can't approve or act.
    assert _compose("exec", "-T", "responder", "ls", "/run/secrets").split() == [
        "propose",
        "read",
        "twin",
    ]
