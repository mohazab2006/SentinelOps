"""Try fixes on a copy of a broken server before suggesting one for the real server.

The copy is a spare server of the same kind, on a network of its own. It loads
a snapshot of the broken server, and the same questions users would ask decide
whether it is broken in the same way and whether a fix helps. So the cause
doesn't have to be guessed: the fix that works on the copy is the evidence.

Fixes are tried from least to most drastic, each on a fresh copy, and the first
one that works is chosen. A copy has the server's files but not its memory or
its network, so a failure that lives there doesn't show on the copy. That is
reported as "not reproduced", never as a success.

If no built-in fix works, :func:`consult` asks an AI model for a change to the
config and tries its suggestions the same way.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from sentinelops.live.advisor import Advisor, Broken, Suggestion
from sentinelops.live.edits import Edit
from sentinelops.live.helper import PORT
from sentinelops.live.kinds import BUILT_IN, Fix
from sentinelops.live.rpc import RemoteError, call
from sentinelops.live.services import Service

TRIAL_SECONDS = 12.0
"""How long a fix gets to make the copy healthy."""

EDIT_TRIAL_SECONDS = 6.0
"""The same for an edit. Shorter, because several may have to be tried."""

REPRODUCE_SECONDS = 5.0
"""How long the copy gets to turn out healthy, which would mean the failure isn't in it."""

STEADY = 3
"""Healthy looks in a row that count as working."""

MAX_TRIALS = 6
"""Suggestions of the AI model that are tried on a copy for one failure."""

MAX_ANSWERS = 14
"""Answers the AI model may give for one failure, including useless ones."""

PER_LINE = 3
"""Answers it may give about the same line."""

PAUSE = 0.5
"""Seconds between two looks."""


class Spare(Protocol):
    """A server that can be turned into a copy of another and have fixes tried on it."""

    def load(self, snapshot: bytes) -> None:
        """Become a fresh copy."""
        ...

    def fix(self, fix: Fix, *, edit: Edit | None = None) -> None:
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

    def fix(self, fix: Fix, fingerprint: str | None = None, edit: Edit | None = None) -> None:
        """Carry out a fix, if the server is still in the state ``fingerprint`` names."""
        wanted = {
            "fix": fix.value,
            "fingerprint": fingerprint,
            "edit": None if edit is None else edit.to_json(),
        }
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


class Stage:
    """A spare server on which fixes for one broken server are tried.

    Args:
        service: The broken server.
        snapshot: Its snapshot.
        spare: The server to rehearse on; whatever it held is replaced.
        symptom: A server that needs ``service`` and fails, if that is the reason to
            suspect ``service``. Its copy is already running and has to recover too.
        clock: Returns the time in seconds.
        sleep: Waits for some seconds.
    """

    def __init__(
        self,
        service: Service,
        snapshot: bytes,
        spare: Spare,
        *,
        symptom: Service | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Store the parts."""
        self._service = service
        self._snapshot = snapshot
        self._spare = spare
        self._symptom = symptom
        self._clock = clock
        self._sleep = sleep

    def reproduces(self) -> bool:
        """Whether a fresh copy fails like the real server."""
        self._spare.load(self._snapshot)
        healthy, _, _ = self._settle(REPRODUCE_SECONDS)
        return not healthy

    def attempt(self, fix: Fix, edit: Edit | None = None) -> Trial:
        """Try one fix on a fresh copy."""
        self._spare.load(self._snapshot)
        try:
            self._spare.fix(fix, edit=edit)
        except RemoteError as error:
            if error.status == 0:
                raise  # the spare is gone, which says nothing about the fix
            return Trial(fix, False, 0.0, str(error))
        limit = TRIAL_SECONDS if edit is None else EDIT_TRIAL_SECONDS
        worked, seconds, found = self._settle(limit)
        return Trial(fix, worked, round(seconds, 1), found)

    def _settle(self, limit: float) -> tuple[bool, float, str | None]:
        """Watch the copy until it is steadily healthy or ``limit`` seconds have passed."""
        start = self._clock()
        streak, healthy_at = 0, 0.0
        while True:
            found = self._service.problem(self._service.twin)
            if found is None and self._symptom is not None:
                found = self._symptom.problem(self._symptom.twin)
            now = self._clock() - start
            if found is None:
                healthy_at = healthy_at if streak else now
                streak += 1
                if streak >= STEADY:
                    return True, healthy_at, None
            else:
                streak = 0
                if now >= limit:
                    return False, now, found
            self._sleep(PAUSE)


def rehearse(stage: Stage) -> Rehearsal:
    """Find the least drastic built-in fix that works on a copy.

    Raises:
        RemoteError: If the spare server can't be used.
    """
    if not stage.reproduces():
        return Rehearsal(reproduced=False)
    trials: list[Trial] = []
    for fix in BUILT_IN:
        trials.append(stage.attempt(fix))
        if trials[-1].worked:
            break
    return Rehearsal(True, tuple(trials))


@dataclass(frozen=True, slots=True)
class Advice:
    """How asking the AI model went.

    Attributes:
        suggestion: The first suggestion that worked on a copy, if any did.
        seconds: How fast the copy was healthy with it.
        failures: The suggestions before it, and why each was no good.
        answers: How many answers the model gave, including useless and repeated ones.
    """

    suggestion: Suggestion | None
    seconds: float
    failures: tuple[str, ...]
    answers: int


def consult(stage: Stage, broken: Broken, advisor: Advisor) -> Advice:
    """Ask the AI model for an edit until one works on a copy, or its tries run out.

    Small models like to repeat themselves, so an answer that can't be tried
    costs less than one that was, and a line is closed after :data:`PER_LINE` answers.

    Raises:
        RemoteError: If the model or the spare server can't be used.
    """
    failures: list[str] = []
    seen: set[Edit] = set()
    about: Counter[str] = Counter()
    tried = answers = 0
    for number in range(MAX_ANSWERS):
        answers = number + 1
        closed = [line for line, answers in about.items() if answers >= PER_LINE]
        try:
            suggestion = advisor.suggest(broken, failures, number, closed)
        except ValueError:
            continue  # not an answer at all, so there is nothing to tell the model about it
        edit = suggestion.edit
        about[f"{edit.file}:{edit.line}"] += 1
        if edit in seen:
            continue
        seen.add(edit)
        what = f"{edit.file}:{edit.line} changed to {edit.new!r}"
        try:
            edit.check(broken.service.kind)
        except ValueError as error:
            failures.append(f"{what}: {error}")
            continue
        trial = stage.attempt(Fix.EDIT_CONFIG, edit)
        if trial.worked:
            return Advice(suggestion, trial.seconds, tuple(failures), answers)
        failures.append(f"{what}: {trial.problem}")
        tried += 1
        if tried >= MAX_TRIALS:
            break
    return Advice(None, 0.0, tuple(failures), answers)
