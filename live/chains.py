"""Break servers that others need, and report whether the right one was repaired.

Needs a running lab and only the standard library. Like ``drill.py``, it approves
every proposal by itself, including wrong ones, to see what would come of them.

How SentinelOps works is chosen when the lab is started, always with
``LAB_MAX_FIXES=99 LAB_STEADY=5``, and can be compared that way:

* nothing else: the map of who needs whom, and servers that look healthy can be suspected;
* ``LAB_TRUST_CHECKS=1``: the map, but a server that looks healthy is never suspected;
* ``LAB_IGNORE_NEEDS=1``: no map, so every server is treated on its own.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from drill import OPEN, compose

LIMIT = 240
"""Seconds to repair everything after the faults."""

CLEAN_LIMIT = 90
"""Seconds to become healthy before a scenario."""

STEADY = 5
"""Times in a row that everything has to look healthy."""

CARRIED_OUT = ("fixed", "undone", "failed", "interrupted")

SERVERS = ("dns-1", "db-1", "app-1", "web-1")
"""Each after the ones it needs, because nginx only starts if it can find the shop's backend."""


@dataclass(frozen=True)
class Scenario:
    """Faults that happen at the same time.

    Attributes:
        name: What to call it.
        faults: Server and fault, for each.
        expected: The right fix for each server that should be repaired.
        chain: Whether servers fail that have no fault of their own.
    """

    name: str
    faults: tuple[tuple[str, str], ...]
    expected: dict[str, str]
    chain: bool = True


SCENARIOS = {
    scenario.name: scenario
    for scenario in (
        Scenario("db-crash", (("db-1", "crash"),), {"db-1": "restart"}),
        Scenario("db-hang", (("db-1", "hang"),), {"db-1": "restart"}),
        Scenario("db-config", (("db-1", "bad_config"),), {"db-1": "restore_config"}),
        Scenario("db-data", (("db-1", "bad_data"),), {"db-1": "restore_data"}),
        Scenario("dns-crash", (("dns-1", "crash"),), {"dns-1": "restart"}),
        Scenario("dns-config", (("dns-1", "bad_config"),), {"dns-1": "restore_config"}),
        # The DNS server passes its own checks, so only the shop shows that something is wrong.
        Scenario("dns-record", (("dns-1", "bad_record"),), {"dns-1": "restore_data"}),
        # The shop doesn't use the damaged records, so nothing else fails.
        Scenario("dns-data", (("dns-1", "bad_data"),), {"dns-1": "restore_data"}, chain=False),
        Scenario("app-crash", (("app-1", "crash"),), {"app-1": "restart"}),
        Scenario("app-config", (("app-1", "bad_config"),), {"app-1": "restore_config"}),
        Scenario("app-data", (("app-1", "bad_data"),), {"app-1": "restore_data"}),
        Scenario("web-config", (("web-1", "bad_config"),), {"web-1": "restore_config"}, False),
        Scenario(
            "db-crash+web-config",
            (("db-1", "crash"), ("web-1", "bad_config")),
            {"db-1": "restart", "web-1": "restore_config"},
        ),
        Scenario(
            "db-config+dns-crash",
            (("db-1", "bad_config"), ("dns-1", "crash")),
            {"db-1": "restore_config", "dns-1": "restart"},
        ),
        Scenario(
            "db-data+app-config",
            (("db-1", "bad_data"), ("app-1", "bad_config")),
            {"db-1": "restore_data", "app-1": "restore_config"},
        ),
    )
}


def problems() -> dict[str, str]:
    """What is wrong with each failing server."""
    printed = compose(
        "exec", "-T", "responder", "python", "-m", "sentinelops.live.services"
    ).strip()
    return {name: found for name, found in json.loads(printed).items() if found is not None}


def proposals(after: int = 0) -> list[dict]:
    """Every proposal with a higher number than ``after``."""
    overview = json.loads(compose("exec", "-T", "guard", "ops", "list", "--json"))
    return [p for p in overview["proposals"] if p["id"] > after]


def wait_until_clean() -> None:
    """Wait until every server is healthy and nothing is left to decide.

    Raises:
        RuntimeError: If that takes too long.
    """
    deadline = time.monotonic() + CLEAN_LIMIT
    good = 0
    while good < STEADY:
        found = problems()
        good = 0 if found or any(p["status"] in OPEN for p in proposals()) else good + 1
        if good < STEADY and time.monotonic() > deadline:
            raise RuntimeError(f"the lab doesn't become healthy: {found}")
        time.sleep(0.5)


def inject(faults: tuple[tuple[str, str], ...]) -> None:
    """Cause every fault at the same time.

    Raises:
        RuntimeError: If one couldn't be caused.
    """
    errors: list[RuntimeError] = []

    def cause(server: str, fault: str) -> None:
        try:
            compose("exec", "-T", server, "sabotage", fault)
        except RuntimeError as error:
            errors.append(error)

    threads = [threading.Thread(target=cause, args=fault) for fault in faults]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def run(scenario: Scenario) -> dict:
    """Cause a scenario's faults and follow it until all is well or time is up."""
    wait_until_clean()
    seen = max((p["id"] for p in proposals()), default=0)
    start = time.monotonic()
    inject(scenario.faults)
    failed: set[str] = set()
    good = 0
    repaired_after = None
    while time.monotonic() - start < LIMIT:
        found = problems()
        failed |= set(found)
        mine = proposals(seen)
        for proposal in mine:
            if proposal["status"] == "waiting":
                with contextlib.suppress(RuntimeError):  # withdrawn or replaced a moment ago
                    compose("exec", "-T", "guard", "ops", "approve", str(proposal["id"]))
        healthy = failed and not found
        if healthy and good == 0:
            repaired_after = round(time.monotonic() - start, 1)
        good = good + 1 if healthy else 0
        if good >= STEADY and not any(p["status"] in OPEN for p in mine):
            break
        time.sleep(1)
    made = [(p["service"], p["fix"], p["status"], p["symptom"]) for p in proposals(seen)]
    wrong = [p for p in made if scenario.expected.get(p[0]) != p[1]]
    repaired = good >= STEADY
    return {
        "scenario": scenario.name,
        "chain": scenario.chain,
        "repaired": repaired,
        "failed": sorted(failed),
        "proposals": made,
        "wrong": len(wrong),
        "wrong_carried_out": sum(status in CARRIED_OUT for _, _, status, _ in wrong),
        "seconds": repaired_after if repaired else None,
    }


def start_afresh() -> None:
    """Restart the servers. Their files are in memory, so they come back as new."""
    for server in SERVERS:
        compose("restart", "--timeout", "3", server)


def summarize(results: list[dict]) -> str:
    """The numbers to compare."""
    repaired = [result for result in results if result["repaired"]]
    times = [result["seconds"] for result in repaired]
    return (
        f"{len(repaired)} of {len(results)} repaired; "
        f"{sum(result['wrong'] > 0 for result in results)} with a wrong proposal; "
        f"{sum(result['wrong'] for result in results)} wrong proposals, "
        f"{sum(result['wrong_carried_out'] for result in results)} of them carried out; "
        f"median {statistics.median(times) if times else '-'} seconds to repair"
    )


def main() -> None:
    """Run the scenarios one after the other and print a line for each."""
    parser = argparse.ArgumentParser(description="Break servers that others need.")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--json", type=Path, metavar="FILE", help="save the results here")
    args = parser.parse_args()
    results: list[dict] = []
    for name in args.scenarios:
        scenario = SCENARIOS[name]
        try:
            result = run(scenario)
        except (RuntimeError, ValueError) as error:
            result = {"scenario": name, "chain": scenario.chain, "repaired": False}
            result |= {"failed": [], "proposals": [], "wrong": 0, "wrong_carried_out": 0}
            result |= {"seconds": None, "error": str(error)}
        results.append(result)
        print(json.dumps(result), flush=True)
        if args.json is not None:
            args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if not result["repaired"]:
            start_afresh()
    print(summarize(results))
    sys.exit(any(not result["repaired"] or result["wrong"] for result in results))


if __name__ == "__main__":
    main()
