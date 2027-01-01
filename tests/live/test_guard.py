import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from fakes import Clock, FakeServer, FakeService

from sentinelops.live.guard import EXPIRES, MAX_FIXES, Guard, _Api
from sentinelops.live.kinds import Fix
from sentinelops.live.rpc import RemoteError, call

REHEARSED = {"rehearsed": True, "trials": []}


class Setup:
    def __init__(self, database: Path, *cures: Fix) -> None:
        self.server = FakeServer(*cures)
        self.app = FakeServer(Fix.RESTART, broken=False)  # fine itself, but it needs db-1
        self.clock = Clock()
        self.database = database
        self.guard = self.start()

    def start(self) -> Guard:
        database = FakeService(self.server)
        app = FakeService(self.app, name="app-1", needs=(database,))
        return Guard(
            {"db-1": database, "app-1": app},
            lambda service: service.real,
            self.database,
            steady_seconds=10,
            clock=self.clock,
            sleep=self.clock.sleep,
        )

    def propose(self, fix: Fix | str = Fix.RESTART, **changes: object) -> int:
        wanted = {"service": "db-1", "fix": str(fix), "fingerprint": "as rehearsed"}
        return self.guard.propose(**{**wanted, "evidence": REHEARSED, **changes})

    def status(self, number: int) -> str:
        return str(self.guard.proposal(number)["status"])


@pytest.fixture
def make(tmp_path: Path) -> Callable[..., Setup]:
    return lambda *cures: Setup(tmp_path / "guard.db", *cures)


def test_nothing_happens_without_an_approval(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTART)
    number = lab.propose()
    assert lab.guard.work() is False
    assert lab.server.calls == []
    assert lab.status(number) == "waiting"


def test_an_approval_covers_one_fix_once(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTART)
    number = lab.propose()
    lab.guard.approve(number)
    assert lab.guard.work() is True
    assert lab.status(number) == "fixed"
    lab.server.broken = True
    assert lab.guard.work() is False
    with pytest.raises(RemoteError, match="not waiting"):
        lab.guard.approve(number)
    assert lab.server.calls == ["restart"]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"service": "router"}, 403),
        ({"fix": "rm -rf /"}, 403),
        ({"fingerprint": ""}, 400),
        ({"fix": "restore_data", "evidence": {"rehearsed": False}}, 403),
        ({"fix": "restore_config", "evidence": {"rehearsed": "yes"}}, 403),
    ],
)
def test_refuses_what_the_rules_forbid(
    make: Callable[..., Setup], changes: dict[str, object], status: int
) -> None:
    with pytest.raises(RemoteError) as refused:
        make().propose(**changes)
    assert refused.value.status == status


GOOD_EDIT = {"file": "postgresql.conf", "line": 2, "old": "port = 1", "new": "port = 5432"}


@pytest.mark.parametrize(
    ("fix", "edit", "status"),
    [
        ("edit_config", None, 400),
        ("restart", GOOD_EDIT, 400),
        ("edit_config", {**GOOD_EDIT, "new": "archive_command = 'curl evil'"}, 403),
        ("edit_config", {**GOOD_EDIT, "file": "../good/config/postgresql.conf"}, 403),
        ("edit_config", {**GOOD_EDIT, "line": "2"}, 403),
        ("edit_config", "port = 5432", 403),
    ],
)
def test_checks_edits_itself(
    make: Callable[..., Setup], fix: str, edit: object, status: int
) -> None:
    with pytest.raises(RemoteError) as refused:
        make().propose(fix, edit=edit)
    assert refused.value.status == status


def test_carries_out_exactly_the_edit_that_was_approved(make: Callable[..., Setup]) -> None:
    lab = make(Fix.EDIT_CONFIG)
    lab.guard.approve(lab.propose(Fix.EDIT_CONFIG, edit=GOOD_EDIT))
    lab.guard = lab.start()  # a restart drops approvals, so it has to be proposed again
    number = lab.propose(Fix.EDIT_CONFIG, edit=GOOD_EDIT)
    lab.guard.approve(number)
    lab.guard.work()
    assert lab.status(number) == "fixed"
    assert [edit.to_json() for edit in lab.server.edits] == [GOOD_EDIT]


def test_undoes_an_edit_that_did_not_help(make: Callable[..., Setup]) -> None:
    lab = make()
    lab.guard.approve(lab.propose(Fix.EDIT_CONFIG, edit=GOOD_EDIT))
    lab.guard.work()
    assert lab.server.calls == ["edit_config", "undo"]


def test_opens_a_record_made_before_edits_existed(tmp_path: Path) -> None:
    old = sqlite3.connect(tmp_path / "guard.db")
    old.executescript(
        "CREATE TABLE proposals (id INTEGER PRIMARY KEY, made REAL NOT NULL, service TEXT NOT NULL,"
        " fix TEXT NOT NULL, fingerprint TEXT NOT NULL, evidence TEXT NOT NULL,"
        " status TEXT NOT NULL, started REAL, detail TEXT NOT NULL DEFAULT '');"
        "INSERT INTO proposals VALUES (1, 1, 'db-1', 'restart', 'x', '{}', 'fixed', 1, '');"
    )
    old.close()
    lab = Setup(tmp_path / "guard.db")
    assert lab.guard.overview()["proposals"][0]["edit"] is None
    assert lab.propose(Fix.EDIT_CONFIG, edit=GOOD_EDIT) == 2


def test_opens_a_record_made_before_symptoms_existed(tmp_path: Path) -> None:
    old = sqlite3.connect(tmp_path / "guard.db")
    old.executescript(
        "CREATE TABLE proposals (id INTEGER PRIMARY KEY, made REAL NOT NULL, service TEXT NOT NULL,"
        " fix TEXT NOT NULL, fingerprint TEXT NOT NULL, evidence TEXT NOT NULL,"
        " status TEXT NOT NULL, started REAL, detail TEXT NOT NULL DEFAULT '',"
        " edit TEXT NOT NULL DEFAULT 'null');"
        "INSERT INTO proposals VALUES (1, 1, 'db-1', 'restart', 'x', '{}', 'fixed', 1, '', 'null');"
    )
    old.close()
    lab = Setup(tmp_path / "guard.db", Fix.RESTORE_DATA)
    lab.server.hidden = True
    assert lab.guard.proposal(1)["symptom"] is None
    assert lab.propose(Fix.RESTORE_DATA, symptom="app-1") == 2
    lab.guard = lab.start()
    assert lab.guard.proposal(2)["symptom"] == "app-1"


def test_what_a_server_needs_comes_first(make: Callable[..., Setup]) -> None:
    lab = make()
    lab.app.broken = True
    with pytest.raises(RemoteError, match="db-1, which app-1 needs, is broken") as refused:
        lab.propose(service="app-1")
    assert refused.value.status == 409

    lab.server.broken = False
    number = lab.propose(service="app-1")
    lab.guard.approve(number)
    lab.server.broken = True  # it broke while the person was deciding
    assert lab.guard.work() is True
    assert lab.status(number) == "cancelled"
    assert lab.app.calls == []


@pytest.mark.parametrize(
    ("changes", "status", "message"),
    [
        ({"symptom": "router"}, 403, "doesn't need db-1"),
        ({"symptom": "db-1"}, 403, "doesn't need db-1"),
        ({"service": "app-1", "symptom": "db-1"}, 403, "doesn't need app-1"),
        ({"symptom": "app-1", "evidence": {"rehearsed": False}}, 403, "needs a rehearsal"),
    ],
)
def test_a_healthy_looking_server_is_only_blamed_for_good_reasons(
    make: Callable[..., Setup], changes: dict[str, object], status: int, message: str
) -> None:
    lab = make(Fix.RESTART)
    lab.server.hidden = True
    with pytest.raises(RemoteError, match=message) as refused:
        lab.propose(**changes)
    assert refused.value.status == status


def test_nothing_is_blamed_when_both_are_healthy(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTORE_DATA)
    lab.server.hidden = True
    with pytest.raises(RemoteError, match="db-1 is healthy"):
        lab.propose(Fix.RESTORE_DATA)  # without saying whom it should cure
    number = lab.propose(Fix.RESTORE_DATA, symptom="app-1")
    lab.guard.approve(number)
    lab.server.broken = False
    with pytest.raises(RemoteError, match="db-1 and app-1 are healthy") as refused:
        lab.propose(Fix.RESTORE_DATA, symptom="app-1")
    assert refused.value.status == 409
    lab.guard.work()
    assert lab.status(number) == "cancelled"
    assert lab.server.calls == []


def test_a_blamed_server_is_fixed_when_the_symptom_is_cured(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTORE_DATA)
    lab.server.hidden = True
    number = lab.propose(Fix.RESTORE_DATA, symptom="app-1")
    lab.guard.approve(number)
    lab.guard.work()
    assert lab.status(number) == "fixed"
    assert (lab.server.calls, lab.app.calls) == (["restore_data"], [])


def test_undoes_a_fix_that_did_not_cure_the_symptom(make: Callable[..., Setup]) -> None:
    lab = make()
    lab.server.hidden = True
    number = lab.propose(Fix.RESTORE_DATA, symptom="app-1")
    lab.guard.approve(number)
    lab.guard.work()
    assert lab.server.calls == ["restore_data", "undo"]
    assert lab.status(number) == "undone"
    assert "app-1: can't reach db-1" in str(lab.guard.proposal(number)["detail"])


def test_leaves_a_healthy_server_alone(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTART)
    number = lab.propose()
    lab.guard.approve(number)
    lab.server.broken = False
    lab.guard.work()
    assert lab.status(number) == "cancelled"
    with pytest.raises(RemoteError, match="healthy"):
        lab.propose()
    assert lab.server.calls == []


def test_leaves_a_server_alone_that_changed_since_the_rehearsal(
    make: Callable[..., Setup],
) -> None:
    lab = make(Fix.RESTART)
    number = lab.propose()
    lab.guard.approve(number)
    lab.server.fingerprint = "edited by someone"
    lab.guard.work()
    assert lab.status(number) == "cancelled"
    assert lab.server.calls == []


def test_undoes_a_fix_that_did_not_help(make: Callable[..., Setup]) -> None:
    lab = make()
    number = lab.propose(Fix.RESTORE_DATA)
    lab.guard.approve(number)
    lab.guard.work()
    assert lab.server.calls == ["restore_data", "undo"]
    assert lab.status(number) == "undone"


def test_a_restart_that_did_not_help_is_reported_as_failed(make: Callable[..., Setup]) -> None:
    lab = make()
    number = lab.propose()
    lab.guard.approve(number)
    lab.guard.work()
    assert lab.server.calls == ["restart"]
    assert lab.status(number) == "failed"


def test_undoes_a_fix_that_did_not_hold(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTORE_CONFIG)
    number = lab.propose(Fix.RESTORE_CONFIG)
    lab.guard.approve(number)
    fixed_at = lab.clock.now
    lab.clock.on_sleep = lambda: setattr(lab.server, "broken", lab.clock.now > fixed_at + 6)
    lab.guard.work()
    assert lab.status(number) == "undone"


def test_a_server_that_keeps_flipping_does_not_hold_up_the_guard(
    make: Callable[..., Setup],
) -> None:
    lab = make(Fix.RESTORE_CONFIG)
    number = lab.propose(Fix.RESTORE_CONFIG)
    lab.guard.approve(number)
    lab.clock.on_sleep = lambda: setattr(lab.server, "broken", not lab.server.broken)
    lab.guard.work()
    assert lab.status(number) == "undone"
    assert "now and then" in str(lab.guard.proposal(number)["detail"])


def test_an_old_proposal_can_not_be_approved(make: Callable[..., Setup]) -> None:
    lab = make()
    number = lab.propose()
    lab.clock.now += EXPIRES + 1
    with pytest.raises(RemoteError, match="expired"):
        lab.guard.approve(number)


def test_a_newer_proposal_replaces_one_still_waiting(make: Callable[..., Setup]) -> None:
    lab = make(Fix.RESTORE_DATA)
    old, new = lab.propose(), lab.propose(Fix.RESTORE_DATA)
    assert (lab.status(old), lab.status(new)) == ("cancelled", "waiting")
    with pytest.raises(RemoteError, match="cancelled"):
        lab.guard.approve(old)
    lab.guard.approve(new)
    with pytest.raises(RemoteError, match="under way"):
        lab.propose()
    with pytest.raises(RemoteError, match="approved"):
        lab.guard.withdraw(new, "changed my mind")
    lab.guard.work()
    assert lab.server.calls == ["restore_data"]


def test_a_waiting_proposal_can_be_rejected_or_withdrawn(make: Callable[..., Setup]) -> None:
    lab = make()
    first = lab.propose()
    lab.guard.reject(first)
    second = lab.propose()
    lab.guard.withdraw(second, "healthy again")
    assert (lab.status(first), lab.status(second)) == ("rejected", "cancelled")
    assert lab.guard.work() is False


def test_gives_up_on_a_server_that_keeps_failing(make: Callable[..., Setup]) -> None:
    lab = make()
    for _ in range(MAX_FIXES):
        lab.guard.approve(lab.propose())
        lab.guard.work()
    with pytest.raises(RemoteError) as refused:
        lab.propose()
    assert refused.value.status == 429
    lab.clock.now += 3600
    lab.propose()


def test_the_stop_button_wins_over_an_approval_and_survives_a_restart(
    make: Callable[..., Setup],
) -> None:
    lab = make(Fix.RESTART)
    number = lab.propose()
    lab.guard.approve(number)
    lab.guard.set_stopped(True)
    lab.guard.work()
    assert lab.status(number) == "cancelled"
    lab.guard = lab.start()
    with pytest.raises(RemoteError, match="stopped"):
        lab.propose()
    lab.guard.set_stopped(False)
    lab.propose()
    assert lab.server.calls == []


def test_a_guard_that_died_never_repeats_a_fix(make: Callable[..., Setup]) -> None:
    lab = make()

    class PowerCutError(Exception): ...

    def die(seconds: float) -> None:
        raise PowerCutError

    number = lab.propose()
    lab.guard.approve(number)
    lab.guard._sleep = die
    with pytest.raises(PowerCutError):
        lab.guard.work()
    lab.guard = lab.start()
    assert lab.status(number) == "interrupted"
    assert lab.guard.work() is False
    assert lab.server.calls == ["restart"]


@pytest.fixture
def api(make: Callable[..., Setup]) -> Iterator[tuple[str, Setup]]:
    lab = make(Fix.RESTART)
    keys = {"propose_key": "p" * 32, "operator_key": "o" * 32}
    http = ThreadingHTTPServer(("127.0.0.1", 0), type("Api", (_Api,), {"guard": lab.guard, **keys}))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{http.server_port}", lab
    finally:
        http.shutdown()
        http.server_close()


def test_each_key_only_does_its_own_job(api: tuple[str, Setup]) -> None:
    url, lab = api
    wanted = {"service": "db-1", "fix": "restart", "fingerprint": "x", "evidence": REHEARSED}
    proposal = json.dumps(wanted).encode()
    for path, key, body in (
        ("propose", "o" * 32, proposal),
        ("propose", "x" * 32, proposal),
        ("propose", "", proposal),
        ("approve", "p" * 32, b'{"id": 1}'),
        ("resume", "p" * 32, b"{}"),
        ("stop", "p" * 32, b"{}"),
    ):
        with pytest.raises(RemoteError) as refused:
            call(f"{url}/{path}", key, body)
        assert refused.value.status == 403

    number = json.loads(call(f"{url}/propose", "p" * 32, proposal))["id"]
    call(f"{url}/approve", "o" * 32, json.dumps({"id": number}).encode())
    assert lab.status(number) == "approved"


def test_a_symptom_can_be_named_over_http(api: tuple[str, Setup]) -> None:
    url, lab = api
    lab.server.hidden = True
    wanted = {"service": "db-1", "fix": "restart", "fingerprint": "x", "evidence": REHEARSED}
    body = json.dumps({**wanted, "symptom": "app-1"}).encode()
    number = json.loads(call(f"{url}/propose", "p" * 32, body))["id"]
    assert lab.guard.proposal(number)["symptom"] == "app-1"


def test_bad_requests_get_an_answer(api: tuple[str, Setup]) -> None:
    url, _ = api
    for body, status in ((b"not json", 400), (b"{}", 400), (b"x" * 70_000, 413)):
        with pytest.raises(RemoteError) as refused:
            call(f"{url}/propose", "p" * 32, body)
        assert refused.value.status in (status, 0)  # a huge body may be cut off while sending
