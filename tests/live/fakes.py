"""Stand-ins for servers and time, shared by the lab's unit tests."""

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
    """A server whose failure is cured by the fixes in ``cures``."""

    def __init__(self, *cures: Fix, broken: bool = True) -> None:
        self.cures = cures
        self.broken = broken
        self.calls: list[str] = []
        self.edits: list[Edit | None] = []
        self.right_line: str | None = None
        self.refuse: RemoteError | None = None
        self.fingerprint = "as rehearsed"

    def load(self, snapshot: bytes) -> None:
        self.calls.append("load")
        self.broken = True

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
        return b"snapshot"


class FakeService(Service):
    """A service whose health is that of a :class:`FakeServer`."""

    __slots__ = ("real", "spare")

    def __init__(self, real: FakeServer, spare: FakeServer | None = None) -> None:
        super().__init__("db-1", "db", "real", 1, "spare", ())
        object.__setattr__(self, "real", real)
        object.__setattr__(self, "spare", spare)

    def problem(self, host: str | None = None) -> str | None:
        server = self.spare if host == "spare" else self.real
        return "no answer" if server.broken else None
