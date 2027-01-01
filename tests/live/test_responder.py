import threading
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fakes import Clock, FakeServer, FakeService

from sentinelops.live.advisor import Broken, Suggestion
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import Stage
from sentinelops.live.responder import BAD_LOOKS, Responder, groups
from sentinelops.live.rpc import RemoteError
from sentinelops.live.services import load_services


@dataclass
class Proposal:
    service: str
    fix: Fix
    fingerprint: str
    evidence: dict[str, Any]
    edit: Edit | None
    symptom: str | None


class FakeGuard:
    def __init__(self, outcome: str = "fixed", refuse: RemoteError | None = None) -> None:
        self.outcome, self.refuse = outcome, refuse
        self.proposed: list[Proposal] = []
        self.notes: list[str] = []
        self.withdrawn: list[str] = []

    def propose(self, *wanted: Any) -> int:
        if self.refuse is not None:
            raise self.refuse
        self.proposed.append(Proposal(*wanted))
        return len(self.proposed)

    def status(self, number: int) -> tuple[str, str]:
        return self.outcome, ""

    def withdraw(self, number: int, reason: str) -> None:
        self.withdrawn.append(reason)
        self.outcome = "cancelled"

    def note(self, service: str, text: str) -> None:
        self.notes.append(f"{service}: {text}")


class FakeAdvisor:
    def __init__(self, *lines: str) -> None:
        self.lines = list(lines)

    def suggest(self, broken: Broken, failures: list[str], *_: object) -> Suggestion:
        if not self.lines:
            raise RemoteError(0, "the model is away")
        return Suggestion(Edit("postgresql.conf", 1, "port = 1", self.lines.pop(0)), "a hunch")


class Lab:
    """A responder with fake servers. ``needs`` says who needs whom, needed ones first."""

    def __init__(
        self,
        guard: FakeGuard,
        servers: dict[str, FakeServer],
        spares: dict[str, FakeServer],
        needs: dict[str, tuple[str, ...]],
        advisor: FakeAdvisor | None = None,
        suspect_healthy: bool = True,
    ) -> None:
        self.guard, self.servers, self.spares = guard, servers, spares
        self.clock, rehearsal = Clock(), Clock()
        self.services: dict[str, FakeService] = {}
        for name, server in servers.items():
            needed = tuple(self.services[need] for need in needs.get(name, ()))
            self.services[name] = FakeService(server, spares[name], name, needed)
        self.responder = Responder(
            self.services,
            servers,
            spares,
            [threading.Lock()],
            guard,
            advisor=advisor,
            suspect_healthy=suspect_healthy,
            stage=partial(Stage, clock=rehearsal, sleep=rehearsal.sleep),
            sleep=self.clock.sleep,
        )

    def broken(self) -> dict[str, str]:
        found = {name: service.problem() for name, service in self.services.items()}
        return {name: problem for name, problem in found.items() if problem is not None}

    def repair(self) -> None:
        for server in self.servers.values():
            server.broken = False

    def handle(self) -> None:
        self.responder.handle(self.broken())


def _handle(
    server: FakeServer,
    guard: FakeGuard,
    spare: FakeServer | None = None,
    advisor: FakeAdvisor | None = None,
) -> Lab:
    spares = {"db-1": spare or FakeServer(Fix.RESTORE_CONFIG)}
    lab = Lab(guard, {"db-1": server}, spares, {}, advisor)
    lab.clock.on_sleep = lab.repair  # someone repairs it
    lab.handle()
    return lab


def _trials(proposal: Proposal) -> list[tuple[str, str, bool]]:
    return [(t["server"], t["fix"], t["worked"]) for t in proposal.evidence["trials"]]


def test_proposes_the_fix_that_worked_with_its_evidence() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard)
    (proposal,) = guard.proposed
    assert (proposal.service, proposal.fix) == ("db-1", Fix.RESTORE_CONFIG)
    assert (proposal.fingerprint, proposal.symptom) == ("as rehearsed", None)
    assert proposal.evidence["rehearsed"] is True
    assert proposal.evidence["problem"] == "no answer"
    assert _trials(proposal) == [("db-1", "restart", False), ("db-1", "restore_config", True)]


def test_says_so_when_the_failure_is_not_in_the_copy() -> None:
    guard = FakeGuard()
    spare = FakeServer()
    spare.load = lambda snapshot: setattr(spare, "broken", False)
    _handle(FakeServer(), guard, spare)
    (proposal,) = guard.proposed
    assert (proposal.fix, proposal.evidence["rehearsed"]) == (Fix.RESTART, False)
    assert "its files are fine" in proposal.evidence["why"]


def test_a_server_that_can_not_be_copied_gets_an_unrehearsed_restart() -> None:
    guard, server = FakeGuard(), FakeServer()

    def fail() -> bytes:
        raise RemoteError(503, "took too long")

    server.snapshot = fail
    _handle(server, guard)
    (proposal,) = guard.proposed
    assert (proposal.fix, proposal.evidence["rehearsed"]) == (Fix.RESTART, False)
    assert "took too long" in proposal.evidence["why"]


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
    lab = _handle(FakeServer(), guard)
    guard.notes.clear()
    lab.servers["db-1"].broken = True
    lab.handle()  # what is left to a person is ignored until it works again
    assert (guard.notes == []) is left


def test_notices_a_failure_and_ignores_what_is_left_to_a_person_until_it_works_again() -> None:
    guard = FakeGuard("rejected")
    server = FakeServer(broken=False)
    lab = Lab(guard, {"db-1": server}, {"db-1": FakeServer(Fix.RESTORE_CONFIG)}, {})
    seen: list[int] = []  # how many proposals there were, second by second

    class EndError(Exception): ...

    def pass_a_second() -> None:
        seen.append(len(guard.proposed))
        second = len(seen)
        if second == 40:
            raise EndError
        # Two bad answers, a good one, 20 bad ones, a good one, and bad ones for good.
        server.broken = second not in (3, 24)

    lab.clock.on_sleep = pass_a_second
    with pytest.raises(EndError):
        lab.responder.run()
    assert seen[: 3 + BAD_LOOKS] == [0] * (3 + BAD_LOOKS)
    assert seen[3 + BAD_LOOKS : 24] == [1] * (21 - BAD_LOOKS)
    assert seen[-1] == 2
    assert guard.notes.count("db-1: working again") == 1


def test_starts_over_when_the_guard_goes_away() -> None:
    guard, errors = FakeGuard(), [RemoteError(0, "away")]
    lab = Lab(guard, {"db-1": FakeServer()}, {"db-1": FakeServer(Fix.RESTORE_CONFIG)}, {})

    class EndError(Exception): ...

    def away_at_first(number: int) -> tuple[str, str]:
        if errors:
            raise errors.pop()
        raise EndError

    guard.status = away_at_first
    with pytest.raises(EndError):
        lab.responder.run()
    assert len(guard.proposed) == 2


def test_proposes_again_once_the_guard_is_resumed() -> None:
    guard, refusals = FakeGuard(), [RemoteError(423, "stopped")] * 3
    propose = guard.propose

    def stopped_at_first(*args: object) -> int:
        if refusals:
            raise refusals.pop()
        return propose(*args)

    guard.propose = stopped_at_first
    _handle(FakeServer(), guard)
    assert [p.fix for p in guard.proposed] == [Fix.RESTORE_CONFIG]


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


@pytest.mark.parametrize("outcome", ["waiting", "running"])
def test_looks_again_when_another_server_fails_while_a_fix_waits(outcome: str) -> None:
    guard = FakeGuard(outcome)
    servers = {"db-1": FakeServer(broken=False), "web-1": FakeServer()}
    spares = {"db-1": FakeServer(Fix.RESTART), "web-1": FakeServer(Fix.RESTORE_CONFIG)}
    lab = Lab(guard, servers, spares, {"web-1": ("db-1",)})
    looks = 0

    def sleep() -> None:
        nonlocal looks
        looks += 1
        servers["db-1"].broken = looks >= 3
        if looks == 20:
            guard.outcome = "fixed"

    lab.clock.on_sleep = sleep
    lab.handle()
    assert [p.service for p in guard.proposed] == ["web-1"]
    if outcome == "running":  # a fix under way is left to finish
        assert guard.withdrawn == []
        return
    assert guard.withdrawn == ["db-1 fails too now, so looking again"]
    assert looks < 10

    guard.outcome, lab.clock.on_sleep = "fixed", lambda: None
    lab.responder.handle(lab.responder._wait_until_broken())
    assert guard.proposed[1].service == "db-1"
    assert guard.proposed[1].evidence["own_problem"] == ["web-1"]


def test_a_victim_that_fails_late_does_not_start_the_incident_again() -> None:
    guard = FakeGuard("waiting")
    servers = {"db-1": FakeServer(), "web-1": FakeServer(broken=False)}
    spares = {"db-1": FakeServer(Fix.RESTART), "web-1": FakeServer()}
    lab = Lab(guard, servers, spares, {"web-1": ("db-1",)})
    looks = 0

    def sleep() -> None:
        nonlocal looks
        looks += 1
        if looks == 20:
            guard.outcome = "fixed"

    lab.clock.on_sleep = sleep
    lab.responder.handle({"db-1": "no answer"})
    assert guard.withdrawn == []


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
    (proposal,) = guard.proposed
    assert proposal.fix is Fix.EDIT_CONFIG
    assert proposal.edit is not None
    assert proposal.edit.new == "port = 5432"
    assert proposal.evidence["ai_reason"] == "a hunch"
    assert len(proposal.evidence["ai_failures"]) == 2
    # The unsafe one and the repeated one never reached even the copy.
    assert [e.new for e in spare.edits if e is not None] == ["port = 2", "port = 5432"]


def test_the_ai_is_not_asked_when_a_built_in_fix_works() -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, advisor=FakeAdvisor())
    assert guard.proposed[0].fix is Fix.RESTORE_CONFIG
    assert not any("AI" in note for note in guard.notes)


@pytest.mark.parametrize("lines", [(), tuple(f"port = {n}" for n in range(10, 40))])
def test_proposes_nothing_when_the_ai_is_away_or_wrong(lines: tuple[str, ...]) -> None:
    guard = FakeGuard()
    _handle(FakeServer(), guard, FakeServer(), FakeAdvisor(*lines))
    assert guard.proposed == []
    assert any("a person must look" in note for note in guard.notes)


# ---------------------------------------------------------------------- chains

NEEDS = {"app-1": ("dns-1", "db-1"), "web-1": ("dns-1", "db-1", "app-1")}


def _chain(
    guard: FakeGuard,
    faults: dict[str, tuple[Fix, ...]],
    *,
    hidden: str | None = None,
    suspect_healthy: bool = True,
) -> Lab:
    """A website that needs a shop, which needs DNS and a database.

    Args:
        guard: Where proposals go.
        faults: The servers with a fault of their own, and what cures it.
        hidden: One of them whose own checks don't notice.
        suspect_healthy: Passed on to the responder.
    """
    names = ("dns-1", "db-1", "app-1", "web-1")
    return Lab(
        guard,
        {name: FakeServer(broken=name in faults, hidden=name == hidden) for name in names},
        {name: FakeServer(*faults.get(name, ())) for name in names},
        NEEDS,
        suspect_healthy=suspect_healthy,
    )


def test_victims_are_named_but_left_alone() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"db-1": (Fix.RESTORE_DATA,)})
    assert set(lab.broken()) == {"db-1", "app-1", "web-1"}
    lab.handle()
    (proposal,) = guard.proposed
    assert (proposal.service, proposal.fix) == ("db-1", Fix.RESTORE_DATA)
    assert proposal.evidence["recovers"] == ["app-1", "web-1"]
    assert proposal.evidence["with"] == []
    assert "own_problem" not in proposal.evidence
    assert [note for note in guard.notes if "failing" in note] == ["db-1: failing: no answer"]


def test_a_victim_with_a_fault_of_its_own_is_not_called_cured() -> None:
    guard = FakeGuard()
    _chain(guard, {"db-1": (Fix.RESTORE_CONFIG,), "app-1": (Fix.RESTART,)}).handle()
    (proposal,) = guard.proposed
    assert proposal.service == "db-1"
    assert proposal.evidence["own_problem"] == ["app-1"]
    assert "recovers" not in proposal.evidence


def test_the_rest_of_the_chain_gets_its_turn_once_the_first_part_works() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"db-1": (Fix.RESTORE_CONFIG,), "app-1": (Fix.RESTART,)})
    lab.handle()
    lab.servers["db-1"].broken = False
    lab.handle()
    assert [p.service for p in guard.proposed] == ["db-1", "app-1"]
    assert guard.proposed[1].evidence["recovers"] == ["web-1"]


def test_two_causes_get_a_proposal_each_and_name_each_other() -> None:
    guard = FakeGuard()
    _chain(guard, {"db-1": (Fix.RESTORE_CONFIG,), "dns-1": (Fix.RESTART,)}).handle()
    dns, db = guard.proposed
    assert (dns.service, dns.fix) == ("dns-1", Fix.RESTART)
    assert (db.service, db.fix) == ("db-1", Fix.RESTORE_CONFIG)
    assert dns.evidence["recovers"] == db.evidence["recovers"] == ["app-1", "web-1"]
    assert dns.evidence["with"] == ["db-1"]
    assert db.evidence["with"] == ["dns-1"]


def test_proposes_in_the_order_of_the_group_not_of_the_failures() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"db-1": (Fix.RESTART,), "dns-1": (Fix.RESTART,)})
    lab.responder.handle(dict(reversed(lab.broken().items())))
    assert [p.service for p in guard.proposed] == ["dns-1", "db-1"]


def test_blames_a_server_that_looks_healthy() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"db-1": (Fix.RESTORE_DATA,)}, hidden="db-1")
    assert set(lab.broken()) == {"app-1", "web-1"}
    lab.handle()
    (proposal,) = guard.proposed
    assert (proposal.service, proposal.fix) == ("db-1", Fix.RESTORE_DATA)
    assert proposal.symptom == "app-1"
    assert proposal.evidence["recovers"] == ["app-1", "web-1"]
    assert _trials(proposal) == [
        ("app-1", "restart", False),
        ("app-1", "restore_config", False),
        ("app-1", "restore_data", False),
        ("db-1", "restore_config", False),
        ("dns-1", "restore_config", False),
        ("db-1", "restore_data", True),
    ]
    assert all(server.calls == [] for server in lab.servers.values())


def test_blames_no_healthy_server_when_told_not_to() -> None:
    guard = FakeGuard()
    faults = {"db-1": (Fix.RESTORE_DATA,)}
    lab = _chain(guard, faults, hidden="db-1", suspect_healthy=False)
    lab.handle()
    assert guard.proposed == []
    assert any("app-1: nothing that was tried" in note for note in guard.notes)
    assert lab.spares["db-1"].calls == ["load"]


def test_a_copy_is_put_back_after_a_fix_that_did_not_help() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"dns-1": (Fix.RESTORE_CONFIG,)}, hidden="dns-1")
    lab.handle()
    # The attempt on the database breaks its copy, so DNS can only be found out if that is undone.
    assert lab.spares["db-1"].calls == ["load", "load", "restore_config", "load"]
    (proposal,) = guard.proposed
    assert (proposal.service, proposal.symptom) == ("dns-1", "app-1")


def test_follows_the_symptom_when_the_blamed_server_looks_healthy() -> None:
    guard = FakeGuard("waiting")
    lab = _chain(guard, {"db-1": (Fix.RESTORE_CONFIG,)}, hidden="db-1")
    start = lab.clock.now

    def repair_after_a_while() -> None:
        if lab.clock.now >= start + 20:
            lab.repair()

    lab.clock.on_sleep = repair_after_a_while
    lab.handle()
    assert guard.withdrawn == ["the server is healthy again"]
    assert lab.clock.now >= start + 20


def test_a_no_to_a_blamed_server_leaves_the_symptom_to_a_person() -> None:
    guard = FakeGuard("rejected")
    lab = _chain(guard, {"db-1": (Fix.RESTORE_CONFIG,)}, hidden="db-1")
    lab.handle()
    lab.handle()
    assert len(guard.proposed) == 1
    assert "app-1: left to a person" in guard.notes


def test_a_server_left_to_a_person_does_not_hold_up_the_others() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"dns-1": (), "db-1": (Fix.RESTART,)})
    lab.handle()
    (proposal,) = guard.proposed
    assert proposal.service == "db-1"
    assert "recovers" not in proposal.evidence  # the shop still needs DNS
    assert any("dns-1: nothing that was tried" in note for note in guard.notes)


def test_victims_of_a_server_left_to_a_person_are_not_handled() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"dns-1": ()})
    lab.handle()
    guard.notes.clear()
    lab.handle()
    assert (guard.proposed, guard.notes) == ([], [])
    lab.servers["db-1"].broken = True  # a new failure still gets its proposal
    lab.spares["db-1"].cures = (Fix.RESTART,)
    lab.handle()
    assert [p.service for p in guard.proposed] == ["db-1"]


def test_says_nothing_about_victims_of_a_server_that_can_not_be_copied() -> None:
    guard = FakeGuard()
    lab = _chain(guard, {"db-1": (Fix.RESTART,)})

    def fail() -> bytes:
        raise RemoteError(503, "took too long")

    lab.servers["db-1"].snapshot = fail
    lab.handle()
    (proposal,) = guard.proposed
    assert (proposal.fix, proposal.evidence["rehearsed"]) == (Fix.RESTART, False)
    # The spare database holds something else, so how the shop's copy does there means nothing.
    assert not {"recovers", "own_problem"} & set(proposal.evidence)


def test_two_symptoms_of_one_hidden_fault_get_one_proposal() -> None:
    guard = FakeGuard()
    lab = Lab(
        guard,
        {
            "db-1": FakeServer(hidden=True),
            "app-1": FakeServer(broken=False),
            "app-2": FakeServer(broken=False),
        },
        {"db-1": FakeServer(Fix.RESTORE_CONFIG), "app-1": FakeServer(), "app-2": FakeServer()},
        {"app-1": ("db-1",), "app-2": ("db-1",)},
    )
    lab.handle()
    assert [(p.service, p.fix) for p in guard.proposed] == [("db-1", Fix.RESTORE_CONFIG)]


def test_groups_servers_that_have_to_do_with_each_other() -> None:
    services = load_services(Path(__file__).parents[2] / "live" / "services.toml")
    found = groups(services)
    assert sorted(sorted(group) for group in found) == [
        ["app-1", "db-1", "dns-1", "web-1"],
        ["dns-2"],
        ["dns-3"],
    ]
    for group in found:
        names = list(group)
        for name, service in group.items():
            assert set(service.needs) <= set(names[: names.index(name)])
