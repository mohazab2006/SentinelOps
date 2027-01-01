import threading

import pytest
from fakes import Clock, FakeServer, FakeService

from sentinelops.live.advisor import Broken, Suggestion
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import Stage
from sentinelops.live.responder import Responder
from sentinelops.live.rpc import RemoteError


class FakeGuard:
    def __init__(self, outcome: str = "fixed", refuse: RemoteError | None = None) -> None:
        self.outcome, self.refuse = outcome, refuse
        self.proposed: list[tuple[Fix, str, dict[str, object], Edit | None]] = []
        self.notes: list[str] = []
        self.withdrawn: list[str] = []

    def propose(
        self,
        service: str,
        fix: Fix,
        fingerprint: str,
        evidence: dict[str, object],
        edit: Edit | None,
    ) -> int:
        if self.refuse is not None:
            raise self.refuse
        self.proposed.append((fix, fingerprint, evidence, edit))
        return 1

    def status(self, number: int) -> tuple[str, str]:
        return self.outcome, ""

    def withdraw(self, number: int, reason: str) -> None:
        self.withdrawn.append(reason)
        self.outcome = "cancelled"

    def note(self, service: str, text: str) -> None:
        self.notes.append(text)


class FakeAdvisor:
    def __init__(self, *lines: str) -> None:
        self.lines = list(lines)

    def suggest(self, broken: Broken, failures: list[str], *_: object) -> Suggestion:
        if not self.lines:
            raise RemoteError(0, "the model is away")
        return Suggestion(Edit("postgresql.conf", 1, "port = 1", self.lines.pop(0)), "a hunch")


def _handle(
    server: FakeServer,
    guard: FakeGuard,
    spare: FakeServer | None = None,
    advisor: FakeAdvisor | None = None,
) -> None:
    clock, rehearsal = Clock(), Clock()
    clock.on_sleep = lambda: setattr(server, "broken", False)  # someone repairs it
    Responder(
        FakeService(server, spare or FakeServer(Fix.RESTORE_CONFIG)),
        server,
        spare or FakeServer(Fix.RESTORE_CONFIG),
        threading.Lock(),
        guard,
        advisor=advisor,
        stage=lambda service, snapshot, _: Stage(
            service, snapshot, service.spare, clock=rehearsal, sleep=rehearsal.sleep
        ),
        sleep=clock.sleep,
    ).handle()


def test_proposes_the_fix_that_worked_with_its_evidence() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard)
    ((fix, fingerprint, evidence, _),) = guard.proposed
    assert (fix, fingerprint) == (Fix.RESTORE_CONFIG, "as rehearsed")
    assert evidence["rehearsed"] is True
    assert [(t["fix"], t["worked"]) for t in evidence["trials"]] == [
        ("restart", False),
        ("restore_config", True),
    ]


def test_says_so_when_the_failure_is_not_in_the_copy() -> None:
    guard = FakeGuard()
    spare = FakeServer()
    spare.load = lambda snapshot: setattr(spare, "broken", False)
    _handle(FakeServer(), guard, spare)
    ((fix, _, evidence, _),) = guard.proposed
    assert fix is Fix.RESTART
    assert evidence["rehearsed"] is False


def test_a_server_that_can_not_be_copied_gets_an_unrehearsed_restart() -> None:
    guard, server = FakeGuard(), FakeServer()

    def fail() -> bytes:
        raise RemoteError(503, "took too long")

    server.snapshot = fail
    _handle(server, guard)
    ((fix, _, evidence, _),) = guard.proposed
    assert (fix, evidence["rehearsed"]) == (Fix.RESTART, False)
    assert "took too long" in evidence["why"]


def test_proposes_nothing_when_no_fix_works() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, FakeServer())
    assert guard.proposed == []
    assert any("a person must look" in note for note in guard.notes)


def test_proposes_nothing_when_the_host_is_gone() -> None:
    guard, server = FakeGuard(), FakeServer()

    def gone() -> dict[str, object]:
        raise RemoteError(0, "no route")

    server.state = gone
    _handle(server, guard)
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
    _handle(FakeServer(), guard)
    assert ("working again" in guard.notes) is left


def test_proposes_again_once_the_guard_is_resumed() -> None:
    guard, refusals = FakeGuard(), [RemoteError(423, "stopped")] * 3
    propose = guard.propose

    def stopped_at_first(*args: object) -> int:
        if refusals:
            raise refusals.pop()
        return propose(*args)

    guard.propose = stopped_at_first
    _handle(FakeServer(), guard)
    assert [fix for fix, *_ in guard.proposed] == [Fix.RESTORE_CONFIG]


def test_takes_back_a_proposal_when_the_server_recovers() -> None:
    guard = FakeGuard("waiting")
    _handle(FakeServer(), guard)
    assert guard.withdrawn == ["the server is healthy again"]


def test_takes_back_a_proposal_when_the_server_changes() -> None:
    guard, server = FakeGuard("waiting"), FakeServer()
    states = iter(["as proposed"])
    server.state = lambda: {"fingerprint": next(states, "edited")}
    _handle(server, guard)
    assert guard.withdrawn == ["the server has changed since this was proposed"]


@pytest.fixture(autouse=True)
def readable_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(service: FakeService, problem: str, snapshot: bytes) -> Broken:
        return Broken(service, problem, {"postgresql.conf": "port = 1"}, (), ())

    monkeypatch.setattr(Broken, "from_snapshot", read)


def test_proposes_the_first_ai_suggestion_that_works_on_a_copy() -> None:
    guard, spare = FakeGuard(), FakeServer()
    spare.right_line = "port = 5432"
    unsafe = "archive_command = 'rm -rf /'"
    _handle(FakeServer(), guard, spare, FakeAdvisor("port = 2", unsafe, "port = 2", "port = 5432"))
    ((fix, _, evidence, edit),) = guard.proposed
    assert fix is Fix.EDIT_CONFIG
    assert edit is not None
    assert edit.new == "port = 5432"
    assert evidence["ai_reason"] == "a hunch"
    assert len(evidence["ai_failures"]) == 2
    # The unsafe one and the repeated one never reached even the copy.
    assert [e.new for e in spare.edits if e is not None] == ["port = 2", "port = 5432"]


def test_the_ai_is_not_asked_when_a_built_in_fix_works() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, advisor=FakeAdvisor())
    assert guard.proposed[0][0] is Fix.RESTORE_CONFIG
    assert not any("AI" in note for note in guard.notes)


@pytest.mark.parametrize("lines", [(), tuple(f"port = {n}" for n in range(10, 40))])
def test_proposes_nothing_when_the_ai_is_away_or_wrong(lines: tuple[str, ...]) -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, FakeServer(), FakeAdvisor(*lines))
    assert guard.proposed == []
    assert any("a person must look" in note for note in guard.notes)
