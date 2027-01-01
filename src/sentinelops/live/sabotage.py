"""Break the server in this container on purpose, in one of a few realistic ways.

Runs inside the container (``docker compose exec web-1 sabotage bad_config``).
Nothing that detects or repairs can call it, and nothing tells them it was used.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from sentinelops.live.helper import RUN
from sentinelops.live.kinds import KINDS, ROOT

LIVE = ROOT / "live"


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"{path} no longer contains {old!r}; is it broken already?")
    path.write_text(text.replace(old, new))


def _process_group() -> int:
    return int((RUN / "server.pid").read_text())


def _relaunch() -> None:
    os.kill(int((RUN / "helper.pid").read_text()), signal.SIGUSR1)


def crash(kind: str) -> None:
    """Kill the server, as running out of memory would."""
    os.killpg(_process_group(), signal.SIGKILL)


def hang(kind: str) -> None:
    """Freeze the server: it still exists but answers nothing."""
    os.killpg(_process_group(), signal.SIGSTOP)


def bad_config(kind: str) -> None:
    """Deploy a config that is valid but wrong, so the server runs and fails its users."""
    config = LIVE / "config"
    if kind == "dns":
        _edit(config / "Corefile", "lab.test:5300", "lab.example:5300")
    elif kind == "web":
        _edit(config / "nginx.conf", "/srv/live/data", "/srv/live/old-site")
    elif kind == "app":
        _edit(config / "shop.conf", "db.lab.test", "bd.lab.test")
    else:
        _edit(config / "pg_hba.conf", "trust # users", "reject # users")
    _relaunch()


def bad_data(kind: str) -> None:
    """Damage what the server serves, leaving its config alone."""
    data = LIVE / "data"
    if kind == "dns":
        _edit(data / "lab.test.zone", "192.0.2.$", "203.0.113.$")
        _relaunch()
    elif kind == "app":
        _edit(data / "page.txt", "{total}", "{totl}")
    elif kind == "web":
        (data / "index.html").write_text("<h1>Welcome to nginx!</h1>\n")
    else:
        query = "DELETE FROM orders WHERE id > 40"
        subprocess.run(["psql", "-h", "/tmp", "-d", "app", "-qc", query], check=True)


def crash_on_bad_config(kind: str) -> None:
    """Crash, with a config on disk that stops the server from starting again.

    A broken edit often goes unnoticed until the next restart.
    """
    name = {"dns": "Corefile", "web": "nginx.conf", "app": "shop.conf", "db": "postgresql.conf"}[
        kind
    ]
    with (LIVE / "config" / name).open("a") as file:
        file.write("\nthis line { was meant for another file\n")
    crash(kind)


def old_mistake(kind: str) -> None:
    """Deploy a config with a mistake that is in the good copy as well.

    So neither a restart nor the good copy helps: this one has to be understood.
    """
    name, old, new = {
        "dns": ("Corefile", "lab.test.zone", "lab.tset.zone"),
        "web": ("nginx.conf", "listen 8080;", "listen 8008;"),
        "app": ("shop.conf", "port = 8000", "port = 8080"),
        "db": ("postgresql.conf", "shared_buffers = 16MB", "shared_buffers = 16QB"),
    }[kind]
    for copy in ("good", "live"):
        _edit(ROOT / copy / "config" / name, old, new)
    _relaunch()


def bad_record(kind: str) -> None:
    """Send the shop to the wrong database address, on a DNS server.

    The server answers everything else correctly, so its own checks pass: only
    the servers that need this one record fail.
    """
    if kind != "dns":
        raise SystemExit("only a DNS server has records")
    _edit(LIVE / "data" / "lab.test.zone", "10.89.53.42", "10.89.53.24")
    _relaunch()


FAULTS: dict[str, Callable[[str], None]] = {
    fault.__name__: fault
    for fault in (crash, hang, bad_config, bad_data, crash_on_bad_config, old_mistake, bad_record)
}


def main() -> None:
    """Inject the fault named on the command line."""
    parser = argparse.ArgumentParser(description="Break this server on purpose.")
    parser.add_argument("fault", choices=FAULTS)
    args = parser.parse_args()
    kind = os.environ["LAB_KIND"]
    if kind not in KINDS:
        raise SystemExit(f"unknown kind {kind!r}")
    FAULTS[args.fault](kind)
    print(f"{args.fault} at {time.time():.3f}")


if __name__ == "__main__":
    main()
