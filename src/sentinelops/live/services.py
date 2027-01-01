"""Read the services file: which servers exist, and what a right answer looks like."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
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
    """

    name: str
    kind: str
    host: str
    port: int
    twin: str
    checks: tuple[Check, ...]

    def problem(self, host: str | None = None) -> str | None:
        """What is wrong with the server, or with the copy of it at ``host``."""
        return problem(self.kind, host or self.host, self.port, self.checks)


def parse_services(text: str) -> Mapping[str, Service]:
    """Read services from TOML, by name.

    Raises:
        ValueError: If one has an unknown kind or no checks, or if a spare server
            is also a real one.
    """
    document = tomllib.loads(text)
    services = {}
    for name, entry in document["services"].items():
        kind = document["kinds"][entry["kind"]]
        checks = tuple(Check(**check) for check in kind["checks"])
        if entry["kind"] not in KINDS:
            raise ValueError(f"{name}: unknown kind {entry['kind']!r}")
        if not checks:
            raise ValueError(f"{name}: needs at least one check")
        services[name] = Service(
            name, entry["kind"], entry["host"], kind["port"], kind["twin"], checks
        )
    if {s.twin for s in services.values()} & {s.host for s in services.values()}:
        raise ValueError("a spare server must not be one of the services")
    return services


def load_services(path: Path = SERVICES_FILE) -> Mapping[str, Service]:
    """Read the services file."""
    return parse_services(path.read_text(encoding="utf-8"))
