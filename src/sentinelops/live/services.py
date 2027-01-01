"""Read the services file: which servers exist, what each needs, and what a right answer is."""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from sentinelops.live.checks import Check, problem
from sentinelops.live.kinds import KINDS

SERVICES_FILE = Path("/etc/sentinelops/services.toml")


@dataclass(frozen=True, slots=True)
class Service:
    """One server that SentinelOps looks after.

    Attributes:
        name: What people call it.
        kind: One of :data:`~sentinelops.live.kinds.KINDS`.
        host: Its address.
        port: The port it serves users on.
        twin: Address of the spare server that fixes are rehearsed on.
        checks: Questions a healthy server answers correctly.
        needs: Every server it can't work without, directly or through another
            one, in an order in which each comes after what it needs itself.
    """

    name: str
    kind: str
    host: str
    port: int
    twin: str
    checks: tuple[Check, ...]
    needs: tuple[str, ...] = ()

    def problem(self, host: str | None = None) -> str | None:
        """What is wrong with the server, or with the copy of it at ``host``."""
        return problem(self.kind, host or self.host, self.port, self.checks)


def _all_needs(direct: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Follow the needs of every server to the end.

    Raises:
        ValueError: If servers need each other in a circle.
    """
    try:
        order = list(TopologicalSorter(direct).static_order())
    except CycleError as error:
        raise ValueError(f"servers need each other in a circle: {error.args[1]}") from error
    everything: dict[str, set[str]] = {}
    for name in order:
        everything[name] = set(direct[name]).union(*(everything[need] for need in direct[name]))
    return {name: tuple(n for n in order if n in needs) for name, needs in everything.items()}


def parse_services(text: str) -> Mapping[str, Service]:
    """Read services from TOML, by name. Each comes after the ones it needs.

    Raises:
        ValueError: If one has an unknown kind, no checks or impossible needs, or
            if a spare server is also a real one.
    """
    document = tomllib.loads(text)
    entries = document["services"]
    direct = {name: tuple(entry.get("needs", ())) for name, entry in entries.items()}
    if unknown := {need for needs in direct.values() for need in needs} - set(entries):
        raise ValueError(f"needed, but not in the file: {', '.join(sorted(unknown))}")
    needs = _all_needs(direct)
    services = {}
    for name in needs:
        entry = entries[name]
        kind = document["kinds"][entry["kind"]]
        checks = tuple(Check(**check) for check in kind["checks"])
        if entry["kind"] not in KINDS:
            raise ValueError(f"{name}: unknown kind {entry['kind']!r}")
        if not checks:
            raise ValueError(f"{name}: needs at least one check")
        services[name] = Service(
            name, entry["kind"], entry["host"], kind["port"], kind["twin"], checks, needs[name]
        )
    if {s.twin for s in services.values()} & {s.host for s in services.values()}:
        raise ValueError("a spare server must not be one of the services")
    for service in services.values():
        twins = [service.twin, *(services[need].twin for need in service.needs)]
        if len(set(twins)) != len(twins):
            raise ValueError(f"{service.name} and all it needs must have a spare server each")
    return services


def load_services(path: Path = SERVICES_FILE) -> Mapping[str, Service]:
    """Read the services file.

    With ``LAB_IGNORE_NEEDS=1`` nobody needs anybody, to measure what the map is worth.
    """
    text = path.read_text(encoding="utf-8")
    services = parse_services(text)
    if os.environ.get("LAB_IGNORE_NEEDS") == "1":
        return {
            s.name: Service(s.name, s.kind, s.host, s.port, s.twin, s.checks)
            for s in services.values()
        }
    return services


if __name__ == "__main__":
    print(json.dumps({service.name: service.problem() for service in load_services().values()}))
