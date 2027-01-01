import threading

import pytest
from fakes import Clock, FakeServer, FakeService

from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import Rehearsal, Trial
from sentinelops.live.responder import Responder
from sentinelops.live.rpc import RemoteError


class FakeGuard:
    def __init__(self, outcome: str = "fixed", refuse: RemoteError | None = None) -> None:
        self.outcome, self.refuse = outcome, refuse
        self.proposed: list[tuple[Fix, str, dict[str, object]]] = []
        self.notes: list[str] = []
        self.withdrawn: list[str] = []

    def propose(self, service: str, fix: Fix, fingerprint: str, evidence: dict[str, object]) -> int:
        if self.refuse is not None:
            raise self.refuse
        self.proposed.append((fix, fingerprint, evidence))
        return 1

    def status(self, number: int) -> tuple[str, str]:
        return self.outcome, ""

    def withdraw(self, number: int, reason: str) -> None:
        self.withdrawn.append(reason)
        self.outcome = "cancelled"

    def note(self, service: str, text: str) -> None:
        self.notes.append(text)


def _handle(server: FakeServer, guard: FakeGuard, result: Rehearsal) -> None:
    clock = Clock()
    clock.on_sleep = lambda: setattr(server, "broken", False)  # someone repairs it
    Responder(
        FakeService(server),
        server,
        FakeServer(),
        threading.Lock(),
        guard,
        rehearsing=lambda service, snapshot, spare: result,
        sleep=clock.sleep,
    ).handle()


WORKED = Rehearsal(
    True,
    (Trial(Fix.RESTART, False, 12.0, "no answer"), Trial(Fix.RESTORE_CONFIG, True, 1.5, None)),
)


def test_proposes_the_fix_that_worked_with_its_evidence() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, WORKED)
    ((fix, fingerprint, evidence),) = guard.proposed
    assert (fix, fingerprint) == (Fix.RESTORE_CONFIG, "as rehearsed")
    assert evidence["rehearsed"] is True
    assert [(t["fix"], t["worked"]) for t in evidence["trials"]] == [
        ("restart", False),
        ("restore_config", True),
    ]


def test_says_so_when_the_failure_is_not_in_the_copy() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, Rehearsal(reproduced=False))
    ((fix, _, evidence),) = guard.proposed
    assert fix is Fix.RESTART
    assert evidence["rehearsed"] is False


def test_a_server_that_can_not_be_copied_gets_an_unrehearsed_restart() -> None:
    guard, server = FakeGuard(), FakeServer()

    def fail() -> bytes:
        raise RemoteError(503, "took too long")

    server.snapshot = fail
    _handle(server, guard, WORKED)
    ((fix, _, evidence),) = guard.proposed
    assert (fix, evidence["rehearsed"]) == (Fix.RESTART, False)
    assert "took too long" in evidence["why"]


def test_proposes_nothing_when_no_fix_works() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, Rehearsal(True, (Trial(Fix.RESTART, False, 12.0, "x"),)))
    assert guard.proposed == []
    assert any("a person must look" in note for note in guard.notes)


def test_proposes_nothing_when_the_host_is_gone() -> None:
    guard, server = FakeGuard(), FakeServer()

    def gone() -> dict[str, object]:
        raise RemoteError(0, "no route")

    server.state = gone
    _handle(server, guard, WORKED)
    assert guard.proposed == []
    assert any("host doesn't answer" in note for note in guard.notes)


@pytest.mark.parametrize(
    ("guard", "left"),
    [
        (FakeGuard("rejected"), True),
        (FakeGuard(refuse=RemoteError(429, "too many")), True),
        (FakeGuard(refuse=RemoteError(409, "healthy")), False),
        (FakeGuard("fixed"), False),
    ],
)
def test_leaves_it_to_a_person_after_a_no(guard: FakeGuard, left: bool) -> None:
    _handle(FakeServer(), guard, WORKED)
    assert ("working again" in guard.notes) is left


def test_takes_back_a_proposal_when_the_server_recovers() -> None:
    guard = FakeGuard("waiting")
    _handle(FakeServer(), guard, WORKED)
    assert guard.withdrawn == ["the server is healthy again"]


def test_takes_back_a_proposal_when_the_server_changes() -> None:
    guard, server = FakeGuard("waiting"), FakeServer()
    states = iter(["as proposed"])
    server.state = lambda: {"fingerprint": next(states, "edited")}
    _handle(server, guard, WORKED)
    assert guard.withdrawn == ["the server has changed since this was proposed"]
