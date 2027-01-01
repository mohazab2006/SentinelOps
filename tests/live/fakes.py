"""Stand-ins for servers and time, shared by the lab's unit tests."""

from __future__ import annotations

from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rpc import RemoteError
from sentinelops.live.services import Service


class Clock:
    """Time that only moves when something sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.on_sleep = lambda: None

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.on_sleep()


class FakeServer:
    """A server whose failure is cured by the fixes in ``cures``. Any other fix breaks it.

    With ``hidden``, its own checks miss the failure and only the servers that need it suffer.
    """

    def __init__(self, *cures: Fix, broken: bool = True, hidden: bool = False) -> None:
        self.cures = cures
        self.broken = broken
        self.hidden = hidden
        self.calls: list[str] = []
        self.edits: list[Edit | None] = []
        self.right_line: str | None = None
        self.refuse: RemoteError | None = None
        self.fingerprint = "as rehearsed"

    def load(self, snapshot: bytes) -> None:
        self.calls.append("load")
        self.broken = snapshot != b"healthy"
        self.hidden = snapshot == b"hidden"

    def fix(self, fix: Fix, fingerprint: str | None = None, edit: Edit | None = None) -> None:
        if self.refuse is not None:
            raise self.refuse
        if fingerprint is not None and fingerprint != self.fingerprint:
            raise RemoteError(409, "changed")
        self.calls.append(fix.value)
        self.edits.append(edit)
        self.broken = fix not in self.cures and (edit is None or edit.new != self.right_line)

    def undo(self) -> None:
        self.calls.append("undo")

    def state(self) -> dict[str, object]:
        return {"fingerprint": self.fingerprint}

    def snapshot(self) -> bytes:
        if not self.broken:
            return b"healthy"
        return b"hidden" if self.hidden else b"broken"


class FakeService(Service):
    """A service that works if its :class:`FakeServer` and those of all its needs do.

    Args:
        real: The real server.
        spare: The one its copy is on.
        name: Its name.
        needs: Every service it needs, directly or not, each after what it needs itself.
    """

    __slots__ = ("needed", "real", "spare")

    def __init__(
        self,
        real: FakeServer,
        spare: FakeServer | None = None,
        name: str = "db-1",
        needs: tuple[FakeService, ...] = (),
    ) -> None:
        super().__init__(name, "db", "real", 1, "spare", (), tuple(need.name for need in needs))
        object.__setattr__(self, "real", real)
        object.__setattr__(self, "spare", spare)
        object.__setattr__(self, "needed", needs)

    def problem(self, host: str | None = None) -> str | None:
        def server(service: FakeService) -> FakeServer:
            return service.spare if host == "spare" else service.real

        if server(self).broken and not server(self).hidden:
            return "no answer"
        for need in self.needed:
            if server(need).broken:
                return f"can't reach {need.name}"
        return None
