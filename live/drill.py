"""Break the lab's servers in every known way, approve each proposal, report what happened.

Needs a running lab and only the standard library. Nobody reads the proposals
here, so the times leave out the time a person would need to decide. Start the
lab with ``LAB_MAX_FIXES=99``, or the guard will rightly stop after three fixes
on one server.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

COMPOSE = ["docker", "compose", "-f", str(Path(__file__).parent / "compose.yaml")]
SERVERS = ("dns-1", "web-1", "db-1")
FAULTS = ("crash", "hang", "bad_config", "bad_data", "crash_on_bad_config")
NEEDS_AI = ("old_mistake",)
OPEN = ("waiting", "approved", "running")
LIMIT = 300


def compose(*args: str) -> str:
    """Run a Docker Compose command on the lab and return what it printed."""
    done = subprocess.run([*COMPOSE, *args], capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def proposals(server: str, after: int) -> list[dict]:
    """The proposals for ``server`` with a higher number than ``after``."""
    overview = json.loads(compose("exec", "-T", "guard", "ops", "list", "--json"))
    return [p for p in overview["proposals"] if p["service"] == server and p["id"] > after]


def drill(server: str, fault: str) -> dict:
    """Break ``server`` once and follow it until it is repaired or given up on."""
    seen = max((p["id"] for p in proposals(server, 0)), default=0)
    start = time.time()
    compose("exec", "-T", server, "sabotage", fault)
    approved: set[int] = set()
    proposed = None
    while time.time() - start < LIMIT:
        mine = proposals(server, seen)
        for proposal in mine:
            if proposal["status"] == "waiting" and proposal["id"] not in approved:
                proposed = proposed or time.time()
                approved.add(proposal["id"])
                compose("exec", "-T", "guard", "ops", "approve", str(proposal["id"]))
        if mine and mine[-1]["status"] == "fixed":
            break
        time.sleep(1)
    mine = proposals(server, seen)
    last = mine[-1] if mine else None
    return {
        "server": server,
        "fault": fault,
        "proposals": [f"{p['fix']}: {p['status']}" for p in mine],
        "rehearsed": bool(last and last["evidence"]["rehearsed"]),
        "tried": [t["fix"] for t in (last["evidence"].get("trials", []) if last else [])],
        "repaired": bool(last and last["status"] == "fixed"),
        "edit": last["edit"] if last else None,
        "seconds_to_proposal": round(proposed - start, 1) if proposed else None,
        "seconds_total": round(time.time() - start, 1),
    }


def main() -> None:
    """Run the drill on each server at the same time and print a line per fault."""
    parser = argparse.ArgumentParser(description="Break every server in every known way.")
    parser.add_argument("--servers", nargs="+", choices=SERVERS, default=SERVERS)
    parser.add_argument("--faults", nargs="+", choices=FAULTS + NEEDS_AI, default=FAULTS)
    args = parser.parse_args()
    results: list[dict] = []

    def run(server: str) -> None:
        for fault in args.faults:
            try:
                result = drill(server, fault)
            except (RuntimeError, ValueError) as error:
                result = {"server": server, "fault": fault, "repaired": False, "error": str(error)}
            results.append(result)
            print(json.dumps(result), flush=True)
            if not result["repaired"]:
                compose("restart", "--timeout", "3", server)
            time.sleep(3)

    threads = [threading.Thread(target=run, args=(server,)) for server in args.servers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    repaired = sum(result["repaired"] for result in results)
    print(f"{repaired} of {len(results)} repaired")
    sys.exit(repaired != len(results))


if __name__ == "__main__":
    main()
