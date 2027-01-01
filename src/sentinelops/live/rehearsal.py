"""Try fixes on a copy of a broken server before suggesting one for the real server.

The copy is a spare server of the same kind, on a network of its own. It loads
a snapshot of the broken server, and the same questions users would ask decide
whether it is broken in the same way and whether a fix helps. So the cause
doesn't have to be guessed: the fix that works on the copy is the evidence.

Fixes are tried from least to most drastic, each on a fresh copy, and the first
one that works is chosen. A copy has the server's files but not its memory or
its network, so a failure that lives there doesn't show on the copy. That is
reported as "not reproduced", never as a success.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from sentinelops.live.helper import PORT
from sentinelops.live.kinds import Fix
from sentinelops.live.rpc import RemoteError, call
from sentinelops.live.services import Service

TRIAL_SECONDS = 12.0
"""How long a fix gets to make the copy healthy."""

REPRODUCE_SECONDS = 5.0
"""How long the copy gets to turn out healthy, which would mean the failure isn't in it."""

STEADY = 3
"""Healthy looks in a row that count as working."""

PAUSE = 0.5
"""Seconds between two looks."""


class Spare(Protocol):
    """A server that can be turned into a copy of another and have fixes tried on it."""

    def load(self, snapshot: bytes) -> None:
        """Become a fresh copy."""
        ...

    def fix(self, fix: Fix) -> None:
        """Try a fix."""
        ...


class RemoteServer:
    """A server reached through its helper. Implements :class:`Spare` for spare servers."""

    def __init__(self, host: str, key: str) -> None:
        """Store where the helper is and the key to use."""
        self._url = f"http://{host}:{PORT}"
        self._key = key

    def state(self) -> dict[str, object]:
        """What the server looks like now."""
        state: dict[str, object] = json.loads(call(f"{self._url}/state", self._key))
        return state

    def snapshot(self) -> bytes:
        """Everything needed to make a copy of it."""
        return call(f"{self._url}/snapshot", self._key, timeout=60)

    def load(self, snapshot: bytes) -> None:
        """Become a fresh copy."""
        call(f"{self._url}/load", self._key, snapshot, timeout=60)

    def fix(self, fix: Fix, fingerprint: str | None = None) -> None:
        """Carry out a fix, if the server is still in the state ``fingerprint`` names."""
        wanted = {"fix": fix.value, "fingerprint": fingerprint}
        call(f"{self._url}/fix", self._key, json.dumps(wanted).encode(), timeout=60)

    def undo(self) -> None:
        """Undo the last fix."""
        call(f"{self._url}/undo", self._key, b"{}", timeout=60)


@dataclass(frozen=True, slots=True)
class Trial:
    """How one fix did on the copy.

    Attributes:
        fix: The fix.
        worked: Whether the copy became and stayed healthy.
        seconds: Time until it was healthy, or until the trial ended.
        problem: What was still wrong, if it didn't work.
    """

    fix: Fix
    worked: bool
    seconds: float
    problem: str | None


@dataclass(frozen=True, slots=True)
class Rehearsal:
    """The result of rehearsing.

    Attributes:
        reproduced: Whether the copy failed like the real server.
        trials: The fixes tried, in order; none if the failure wasn't reproduced.
    """

    reproduced: bool
    trials: tuple[Trial, ...] = ()

    @property
    def chosen(self) -> Fix | None:
        """The least drastic fix that worked."""
        return next((trial.fix for trial in self.trials if trial.worked), None)


def rehearse(
    service: Service,
    snapshot: bytes,
    spare: Spare,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Rehearsal:
    """Find the least drastic fix that works on a copy of ``service``.

    Args:
        service: The broken server.
        snapshot: Its snapshot.
        spare: The server to rehearse on; whatever it held is replaced.
        clock: Returns the time in seconds.
        sleep: Waits for some seconds.

    Raises:
        RemoteError: If the spare server can't be used.
    """

    def settle(limit: float) -> tuple[bool, float, str | None]:
        """Watch the copy until it is steadily healthy or ``limit`` seconds have passed."""
        start = clock()
        streak, healthy_at = 0, 0.0
        while True:
            found = service.problem(service.twin)
            now = clock() - start
            if found is None:
                healthy_at = healthy_at if streak else now
                streak += 1
                if streak >= STEADY:
                    return True, healthy_at, None
            else:
                streak = 0
                if now >= limit:
                    return False, now, found
            sleep(PAUSE)

    spare.load(snapshot)
    healthy, _, _ = settle(REPRODUCE_SECONDS)
    if healthy:
        return Rehearsal(reproduced=False)
    trials: list[Trial] = []
    for number, fix in enumerate(Fix):
        if number:
            spare.load(snapshot)
        try:
            spare.fix(fix)
        except RemoteError as error:
            trials.append(Trial(fix, False, 0.0, str(error)))
            continue
        worked, seconds, found = settle(TRIAL_SECONDS)
        trials.append(Trial(fix, worked, round(seconds, 1), found))
        if worked:
            break
    return Rehearsal(True, tuple(trials))
