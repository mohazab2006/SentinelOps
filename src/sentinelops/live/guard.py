"""The guard: the only program that can change a real server.

Anyone holding the propose key can suggest a fix. The guard checks it against
fixed rules, waits for a person to approve it, carries it out, checks the
server itself, and undoes the fix if it didn't help. It trusts nothing it is
told about a server: before acting and after acting it asks the server the same
questions a user would.

The rules:

* only servers in the services file, and only the fixes in
  :class:`~sentinelops.live.kinds.Fix`;
* nothing happens without an approval, which covers one exact fix, once, and
  has to come within :data:`EXPIRES` seconds;
* a server that is healthy, or that has changed since the fix was rehearsed, is
  left alone;
* a server is only touched if it is the trouble: not while one that it needs is
  broken, and if it looks healthy itself, only to cure a server that needs it;
* a fix that wasn't rehearsed can only be a restart, which changes no files;
* a config edit suggested by the AI model must pass the rules in
  :mod:`~sentinelops.live.edits`, whoever says it is fine;
* a server has one proposal at a time: a newer one replaces one still waiting;
* one fix at a time, and at most :data:`MAX_FIXES` per server per hour;
* after ``stop``, no new fix starts until ``resume``. One already under way is
  still checked, and undone if it didn't help.

Everything is written to a database first, so a guard that dies half way knows
on its next start that a fix may have been left half done. It never repeats it.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping
from enum import StrEnum
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import RemoteServer
from sentinelops.live.rpc import Handler, RemoteError, read_key
from sentinelops.live.services import Service, load_services

PORT = 9100
EXPIRES = 300
"""Seconds a proposal can be approved for."""

MAX_FIXES = 3
"""Fixes carried out on one server in an hour before only a person may continue."""

START_SECONDS = 30
"""Seconds a server gets to become healthy after a fix."""

BAD_LOOKS = 5
"""Bad answers in a row, one a second, that mean a fix didn't hold."""


class Status(StrEnum):
    """Where a proposal stands."""

    WAITING = "waiting"
    APPROVED = "approved"
    RUNNING = "running"
    FIXED = "fixed"
    UNDONE = "undone"
    FAILED = "failed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


_CARRIED_OUT = (Status.RUNNING, Status.FIXED, Status.UNDONE, Status.FAILED, Status.INTERRUPTED)


class Repairable(Protocol):
    """What the guard needs from a server's helper."""

    def fix(self, fix: Fix, fingerprint: str | None = None, edit: Edit | None = None) -> None:
        """Carry out a fix."""
        ...

    def undo(self) -> None:
        """Undo the last fix."""
        ...


_TABLES = """
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY, made REAL NOT NULL, service TEXT NOT NULL, fix TEXT NOT NULL,
    fingerprint TEXT NOT NULL, evidence TEXT NOT NULL, status TEXT NOT NULL,
    started REAL, detail TEXT NOT NULL DEFAULT '', edit TEXT NOT NULL DEFAULT 'null',
    symptom TEXT
);
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY, time REAL NOT NULL, service TEXT, proposal INTEGER, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Guard:
    """Applies the rules, keeps the record and carries out approved fixes.

    Args:
        services: The servers it may touch.
        connect: Returns the helper of a service.
        database: File to keep the record in.
        steady_seconds: How long a server must stay healthy after a fix.
        max_fixes: Fixes allowed on one server in an hour.
        clock: Returns the time in seconds since 1970.
        sleep: Waits for some seconds.
    """

    def __init__(
        self,
        services: Mapping[str, Service],
        connect: Callable[[Service], Repairable],
        database: Path | str,
        *,
        steady_seconds: int = 60,
        max_fixes: int = MAX_FIXES,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Open the record and close whatever an earlier guard left unfinished."""
        self._services = services
        self._connect = connect
        self._steady = steady_seconds
        self._max_fixes = max_fixes
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.RLock()
        self._db = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA synchronous = FULL")
        self._db.executescript(_TABLES)
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(proposals)")}
        if "edit" not in columns:  # a record made before edits existed
            self._db.execute("ALTER TABLE proposals ADD COLUMN edit TEXT NOT NULL DEFAULT 'null'")
        if "symptom" not in columns:
            self._db.execute("ALTER TABLE proposals ADD COLUMN symptom TEXT")
        for row in self._rows(Status.RUNNING):
            note = "the guard stopped during this fix, so check the server; it won't be repeated"
            self._finish(row["id"], Status.INTERRUPTED, note)
        for row in self._rows(Status.APPROVED):
            self._finish(row["id"], Status.CANCELLED, "the guard restarted before this fix began")

    # ------------------------------------------------------------------ the record

    def _rows(self, *statuses: Status, service: str | None = None) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(statuses))
        query = f"SELECT * FROM proposals WHERE status IN ({marks})"
        values: list[str] = [status.value for status in statuses]
        if service is not None:
            query += " AND service = ?"
            values.append(service)
        return self._db.execute(query + " ORDER BY id", values).fetchall()

    def _row(self, number: int) -> sqlite3.Row:
        row: sqlite3.Row | None = self._db.execute(
            "SELECT * FROM proposals WHERE id = ?", (number,)
        ).fetchone()
        if row is None:
            raise RemoteError(404, f"there is no proposal {number}")
        return row

    def note(self, text: str, service: str | None = None, proposal: int | None = None) -> None:
        """Add a line to the log."""
        with self._lock:
            self._db.execute(
                "INSERT INTO log (time, service, proposal, text) VALUES (?, ?, ?, ?)",
                (self._clock(), service, proposal, text),
            )
        print(json.dumps({"service": service, "proposal": proposal, "text": text}), flush=True)

    def _finish(self, number: int, status: Status, detail: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE proposals SET status = ?, detail = ? WHERE id = ?",
                (status.value, detail, number),
            )
            row = self._row(number)
            self.note(f"{row['fix']}: {status.value}: {detail}", row["service"], number)

    def _expire(self) -> None:
        for row in self._rows(Status.WAITING):
            if self._clock() - row["made"] > EXPIRES:
                self._finish(row["id"], Status.EXPIRED, "nobody answered in time")

    @property
    def stopped(self) -> bool:
        """Whether the stop button is on."""
        with self._lock:
            row = self._db.execute("SELECT value FROM settings WHERE name = 'stopped'").fetchone()
        return row is not None and row["value"] == "yes"

    def overview(self, last: int = 50) -> dict[str, object]:
        """The latest proposals and log lines, and whether the guard is stopped."""
        with self._lock:
            self._expire()
            proposals = self._db.execute(
                "SELECT * FROM proposals ORDER BY id DESC LIMIT ?", (last,)
            ).fetchall()
            log = self._db.execute("SELECT * FROM log ORDER BY id DESC LIMIT ?", (last,)).fetchall()
            return {
                "stopped": self.stopped,
                "proposals": [
                    {
                        **dict(row),
                        "evidence": json.loads(row["evidence"]),
                        "edit": json.loads(row["edit"]),
                    }
                    for row in proposals
                ][::-1],
                "log": [dict(row) for row in log][::-1],
            }

    def proposal(self, number: int) -> dict[str, object]:
        """One proposal.

        Raises:
            RemoteError: If it doesn't exist.
        """
        with self._lock:
            self._expire()
            return dict(self._row(number))

    # ------------------------------------------------------------------ deciding

    def propose(
        self,
        service: str,
        fix: str,
        fingerprint: str,
        evidence: dict[str, object],
        edit: object = None,
        symptom: str | None = None,
    ) -> int:
        """File a proposal and return its number. It waits for a person.

        Args:
            service: The server to fix.
            fix: What to do.
            fingerprint: The state of the server the fix was rehearsed for.
            evidence: What was seen, for the person who decides.
            edit: The config change, for ``edit_config`` only.
            symptom: The failing server this should cure, if ``service`` itself looks healthy.

        Raises:
            RemoteError: If a rule forbids it.
        """
        if service not in self._services:
            raise RemoteError(403, f"{service!r} is not a server this guard looks after")
        if fix not in set(Fix):
            raise RemoteError(403, f"{fix!r} is not a fix this guard knows")
        if not fingerprint:
            raise RemoteError(400, "a proposal must say which state of the server it is for")
        if evidence.get("rehearsed") is not True and fix != Fix.RESTART:
            raise RemoteError(403, "only a restart may be proposed without a rehearsal")
        if (fix == Fix.EDIT_CONFIG) != (edit is not None):
            raise RemoteError(400, "an edit goes with edit_config, and only with it")
        if edit is not None:
            try:
                Edit.parse(edit).check(self._services[service].kind)
            except ValueError as error:
                raise RemoteError(403, f"this edit is not allowed: {error}") from error
        if symptom is not None:
            if symptom not in self._services or service not in self._services[symptom].needs:
                raise RemoteError(403, f"{symptom!r} doesn't need {service}")
            if evidence.get("rehearsed") is not True:
                raise RemoteError(403, f"{service} looks healthy, so blaming it needs a rehearsal")
        if (reason := self._reason_not_to(service, symptom)) is not None:
            raise RemoteError(409, reason)
        with self._lock:
            self._expire()
            if self.stopped:
                raise RemoteError(423, "the guard is stopped")
            if self._rows(Status.APPROVED, Status.RUNNING, service=service):
                raise RemoteError(409, f"a fix for {service} is already under way")
            self._check_limit(service)
            for row in self._rows(Status.WAITING, service=service):
                self._finish(row["id"], Status.CANCELLED, "replaced by a newer proposal")
            number = self._db.execute(
                "INSERT INTO proposals (made, service, fix, fingerprint, evidence, edit, status,"
                " symptom) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self._clock(),
                    service,
                    fix,
                    fingerprint,
                    json.dumps(evidence),
                    json.dumps(edit),
                    Status.WAITING,
                    symptom,
                ),
            ).lastrowid
            assert number is not None
            self.note(f"{fix}: waiting for approval", service, number)
            return number

    def _reason_not_to(self, name: str, symptom: str | None) -> str | None:
        """Why a server should be left alone now, by the guard's own checks."""
        service = self._services[name]
        for need in service.needs:
            if self._services[need].problem() is not None:
                return f"{need}, which {name} needs, is broken and comes first"
        if service.problem() is not None:
            return None
        if symptom is None:
            return f"{name} is healthy"
        if self._services[symptom].problem() is None:
            return f"{name} and {symptom} are healthy"
        return None

    def _check_limit(self, service: str) -> None:
        recent = [
            row
            for row in self._rows(*_CARRIED_OUT, service=service)
            if row["started"] is not None and self._clock() - row["started"] < 3600
        ]
        if len(recent) >= self._max_fixes:
            raise RemoteError(429, f"{service} had {len(recent)} fixes in an hour; a person's turn")

    def approve(self, number: int) -> None:
        """Approve a waiting proposal. :meth:`work` then carries it out.

        Raises:
            RemoteError: If it isn't waiting any more, or the guard is stopped.
        """
        with self._lock:
            self._expire()
            self._must_wait(number)
            if self.stopped:
                raise RemoteError(423, "the guard is stopped")
            self._db.execute(
                "UPDATE proposals SET status = ? WHERE id = ?", (Status.APPROVED, number)
            )
            self.note("approved", self._row(number)["service"], number)

    def reject(self, number: int) -> None:
        """Turn a waiting proposal down.

        Raises:
            RemoteError: If it isn't waiting any more.
        """
        with self._lock:
            self._expire()
            self._must_wait(number)
            self._finish(number, Status.REJECTED, "turned down by a person")

    def withdraw(self, number: int, reason: str) -> None:
        """Take a waiting proposal back, because it no longer fits the server.

        Raises:
            RemoteError: If it isn't waiting any more.
        """
        with self._lock:
            self._must_wait(number)
            self._finish(number, Status.CANCELLED, reason)

    def _must_wait(self, number: int) -> None:
        status = self._row(number)["status"]
        if status != Status.WAITING:
            raise RemoteError(409, f"proposal {number} is {status}, not waiting")

    def set_stopped(self, stopped: bool) -> None:
        """Press or release the stop button. It stays as it is across restarts."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO settings VALUES ('stopped', ?)",
                ("yes" if stopped else "no",),
            )
            self.note("stopped by a person" if stopped else "resumed by a person")

    # ------------------------------------------------------------------ acting

    def work(self) -> bool:
        """Carry out the oldest approved proposal, if there is one.

        Call it from one thread only: that is what keeps it to one fix at a time.

        Returns:
            Whether there was one.
        """
        with self._lock:
            approved = self._rows(Status.APPROVED)
        if not approved:
            return False
        number, name = int(approved[0]["id"]), str(approved[0]["service"])
        fix, fingerprint = Fix(approved[0]["fix"]), str(approved[0]["fingerprint"])
        wanted = json.loads(approved[0]["edit"])
        edit = None if wanted is None else Edit.parse(wanted)
        service = self._services.get(name)
        if service is None:
            self._finish(number, Status.CANCELLED, "this server is no longer looked after")
            return True
        symptom = approved[0]["symptom"]
        if symptom is not None and symptom not in self._services:
            self._finish(number, Status.CANCELLED, f"{symptom} is no longer looked after")
            return True
        if (reason := self._reason_not_to(name, symptom)) is not None:
            self._finish(number, Status.CANCELLED, reason)
            return True
        with self._lock:
            # Checked at the last moment: stopping has to win over an earlier approval.
            if self.stopped:
                self._finish(number, Status.CANCELLED, "the guard was stopped")
                return True
            self._db.execute(
                "UPDATE proposals SET status = ?, started = ? WHERE id = ?",
                (Status.RUNNING, self._clock(), number),
            )
        helper = self._connect(service)
        try:
            helper.fix(fix, fingerprint, edit)
        except RemoteError as error:
            if error.status == 409:
                self._finish(number, Status.CANCELLED, str(error))
            else:
                self._finish(number, Status.FAILED, f"the fix may be half done: {error}")
            return True
        found = self._verify(service, None if symptom is None else self._services[symptom])
        if found is None:
            self._finish(number, Status.FIXED, f"healthy for {self._steady} seconds")
        elif fix is Fix.RESTART:
            self._finish(number, Status.FAILED, f"{found}; a restart can't be undone")
        else:
            try:
                helper.undo()
            except RemoteError as error:
                self._finish(number, Status.FAILED, f"{found}; undoing it failed: {error}")
            else:
                self._finish(number, Status.UNDONE, f"{found}; the old files are back")
        return True

    def _verify(self, service: Service, symptom: Service | None) -> str | None:
        """Watch a server, and the one it should cure, after a fix.

        Returns:
            What is wrong, or ``None`` once all was well for long enough.
        """
        healthy_since: float | None = None
        start, bad = self._clock(), 0
        # Without an end, a server that keeps failing now and then would hold up every other fix.
        latest = start + START_SECONDS + 3 * self._steady
        while True:
            found = service.problem()
            if found is None and symptom is not None and (found := symptom.problem()) is not None:
                found = f"{symptom.name}: {found}"
            now = self._clock()
            if found is None:
                bad = 0
                if healthy_since is None:
                    healthy_since = now
                if now - healthy_since >= self._steady:
                    return None
            else:
                bad += 1
                if healthy_since is None and now - start >= START_SECONDS:
                    return f"still broken after {START_SECONDS} seconds: {found}"
                if healthy_since is not None and bad >= BAD_LOOKS:
                    return f"broke again: {found}"
                if now >= latest:
                    return f"keeps failing now and then: {found}"
                if healthy_since is not None:
                    healthy_since = now  # the healthy time has to be unbroken
            self._sleep(1)


class _Api(Handler):
    guard: Guard
    propose_key: str
    operator_key: str

    def route(self, method: str, path: str, body: bytes) -> bytes:
        guard = self.guard
        if method == "GET":
            self.require(self.propose_key, self.operator_key)
            if path == "/overview":
                return json.dumps(guard.overview()).encode()
            if path.startswith("/proposals/"):
                return json.dumps(guard.proposal(int(path.rsplit("/", 1)[1]))).encode()
            raise RemoteError(404, "no such page")
        # Each key does its own job only: whoever proposes must not be able to approve.
        if path in ("/propose", "/note", "/withdraw"):
            self.require(self.propose_key)
            wanted = json.loads(body)
            if path == "/note":
                guard.note(str(wanted["text"])[:2000], str(wanted["service"]))
                return b"{}"
            if path == "/withdraw":
                guard.withdraw(int(wanted["id"]), str(wanted["reason"])[:2000])
                return b"{}"
            number = guard.propose(
                str(wanted["service"]),
                str(wanted["fix"]),
                str(wanted["fingerprint"]),
                dict(wanted["evidence"]),
                wanted.get("edit"),
                None if wanted.get("symptom") is None else str(wanted["symptom"]),
            )
            return json.dumps({"id": number}).encode()
        self.require(self.operator_key)
        match path:
            case "/approve":
                guard.approve(int(json.loads(body)["id"]))
            case "/reject":
                guard.reject(int(json.loads(body)["id"]))
            case "/stop":
                guard.set_stopped(True)
            case "/resume":
                guard.set_stopped(False)
            case _:
                raise RemoteError(404, "no such command")
        return b"{}"


def main() -> None:
    """Run the guard until it is stopped."""
    parser = argparse.ArgumentParser(description="Carry out approved fixes, and nothing else.")
    parser.add_argument("--database", type=Path, default=Path("/data/guard.db"))
    parser.add_argument("--steady-seconds", type=int, default=60)
    parser.add_argument("--max-fixes", type=int, default=MAX_FIXES, help="per server per hour")
    args = parser.parse_args()
    act_key = read_key("act")
    guard = Guard(
        load_services(),
        lambda service: RemoteServer(service.host, act_key),
        args.database,
        steady_seconds=args.steady_seconds,
        max_fixes=args.max_fixes,
    )
    api = type(
        "Api",
        (_Api,),
        {
            "guard": guard,
            "propose_key": read_key("propose"),
            "operator_key": read_key("operator"),
        },
    )
    http = ThreadingHTTPServer(("0.0.0.0", PORT), api)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    guard.note("the guard started")
    while True:
        if not guard.work():
            time.sleep(0.2)


if __name__ == "__main__":
    main()
