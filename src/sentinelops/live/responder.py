"""Watch every server, and when some fail, find out which one is to blame and propose its fix.

A failing server often breaks the ones that need it. The services file says who
needs whom, but that is only a hint: both could be broken, and the one to blame
may look healthy. So the spare servers stand in for the whole chain. The suspect
is repaired on a copy, and if the copies of the others then work, they were only
victims and are left alone.

The responder can look at real servers and change spare ones. It holds no key
that could change a real server or approve anything: all it can do with a fix is
propose it to the guard.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Protocol

from sentinelops.live.advisor import Advisor, Broken
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import RemoteServer, Stage, Trial, consult, rehearse
from sentinelops.live.rpc import RemoteError, call, read_key
from sentinelops.live.services import Service, load_services

BAD_LOOKS = 5
"""Bad answers in a row, one a second, that open an incident."""

GOOD_LOOKS = 3
"""Right answers in a row that make a waiting proposal pointless."""

RETRY_SECONDS = 30
"""Wait before looking again at a server that nothing could be proposed for."""


class GuardClient(Protocol):
    """What the responder needs from the guard."""

    def propose(
        self,
        service: str,
        fix: Fix,
        fingerprint: str,
        evidence: dict[str, object],
        edit: Edit | None,
        symptom: str | None,
    ) -> int:
        """File a proposal and return its number."""
        ...

    def status(self, number: int) -> tuple[str, str]:
        """Return a proposal's status and its explanation."""
        ...

    def withdraw(self, number: int, reason: str) -> None:
        """Take back a proposal that is still waiting."""
        ...

    def note(self, service: str, text: str) -> None:
        """Add a line to the log a person reads."""
        ...


class RemoteGuard:
    """The guard, reached over HTTP."""

    def __init__(self, url: str, key: str) -> None:
        """Store where the guard is and the key for proposing."""
        self._url = url
        self._key = key

    def propose(
        self,
        service: str,
        fix: Fix,
        fingerprint: str,
        evidence: dict[str, object],
        edit: Edit | None,
        symptom: str | None,
    ) -> int:
        """File a proposal and return its number."""
        wanted = {
            "service": service,
            "fix": fix.value,
            "fingerprint": fingerprint,
            "evidence": evidence,
            "edit": None if edit is None else edit.to_json(),
            "symptom": symptom,
        }
        answer = call(f"{self._url}/propose", self._key, json.dumps(wanted).encode())
        return int(json.loads(answer)["id"])

    def status(self, number: int) -> tuple[str, str]:
        """Return a proposal's status and its explanation."""
        proposal = json.loads(call(f"{self._url}/proposals/{number}", self._key))
        return proposal["status"], proposal["detail"]

    def withdraw(self, number: int, reason: str) -> None:
        """Take back a proposal that is still waiting."""
        body = json.dumps({"id": number, "reason": reason}).encode()
        call(f"{self._url}/withdraw", self._key, body)

    def note(self, service: str, text: str) -> None:
        """Add a line to the log a person reads."""
        call(
            f"{self._url}/note", self._key, json.dumps({"service": service, "text": text}).encode()
        )


@dataclass(slots=True)
class _Plan:
    """A fix to propose.

    Attributes:
        service: The server to fix.
        fix: What to do.
        fingerprint: The state of the server it is meant for.
        evidence: What a person should know before deciding.
        edit: The config change, if that is the fix.
        symptom: The failing server it cures, if ``service`` looks healthy itself.
        copied: Whether the repaired copy is on the spare, so that others can be tried with it.
    """

    service: str
    fix: Fix
    fingerprint: str
    evidence: dict[str, object] = field(default_factory=dict)
    edit: Edit | None = None
    symptom: str | None = None
    copied: bool = True


class Responder:
    """Looks after a group of servers that need each other, or a single one.

    Args:
        group: The servers, each after the ones it needs.
        servers: Their helpers, for looking only.
        spares: For each of them, the server to rehearse on.
        locks: Held while rehearsing, because groups may share spares.
        guard: Where proposals go.
        advisor: The AI model to ask when no built-in fix works, if there is one.
        suspect_healthy: Whether to also suspect servers that look healthy.
        stage: Sets up a rehearsal.
        sleep: Waits for some seconds.
    """

    def __init__(
        self,
        group: Mapping[str, Service],
        servers: Mapping[str, RemoteServer],
        spares: Mapping[str, RemoteServer],
        locks: list[threading.Lock],
        guard: GuardClient,
        *,
        advisor: Advisor | None = None,
        suspect_healthy: bool = True,
        stage: Callable[..., Stage] = Stage,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Store the parts; call :meth:`run` to start."""
        self._group = group
        self._servers = servers
        self._spares = spares
        self._locks = locks
        self._guard = guard
        self._advisor = advisor
        self._suspect_healthy = suspect_healthy
        self._stage = stage
        self._sleep = sleep
        self._left: set[str] = set()
        self._pool = ThreadPoolExecutor(len(group))

    def run(self) -> None:
        """Look after the servers for ever."""
        while True:
            try:
                self.handle(self._wait_until_broken())
            except RemoteError as error:  # the guard or a spare is away: try again later
                print(json.dumps({"servers": list(self._group), "error": str(error)}), flush=True)
                self._sleep(RETRY_SECONDS)

    # ------------------------------------------------------------------ noticing

    def _look(self) -> dict[str, str | None]:
        """Ask every server at the same time, so that a slow one doesn't hide the others."""
        found = self._pool.map(lambda service: service.problem(), self._group.values())
        return dict(zip(self._group, found, strict=True))

    def _wait_until_broken(self) -> dict[str, str]:
        """Wait for a failure that isn't left to a person. Returns what is wrong, by server."""
        bad = dict.fromkeys(self._group, 0)
        while True:
            found = self._look()
            for name, problem in found.items():
                bad[name] = 0 if problem is None else bad[name] + 1
                if problem is None and name in self._left:
                    self._left.remove(name)
                    self._guard.note(name, "working again")
            # One that only just started to fail may belong to the same incident: look again.
            if 1 not in bad.values() and any(
                bad[name] >= BAD_LOOKS for name in self._suspects(found)
            ):
                return {name: problem for name, problem in found.items() if problem is not None}
            self._sleep(1)

    def _suspects(self, found: Mapping[str, str | None]) -> list[str]:
        """Failing servers that need no other failing one, without those left to a person."""
        broken = {name for name, problem in found.items() if problem is not None}
        return [
            name
            for name in self._group
            if name in broken
            and name not in self._left
            and not broken.intersection(self._group[name].needs)
        ]

    def _leave(self, name: str, text: str) -> None:
        """Say so once, and ignore the server until it works again."""
        self._left.add(name)
        self._guard.note(name, text)

    # ------------------------------------------------------------------ one incident

    def handle(self, broken: dict[str, str]) -> None:
        """Deal with one incident: rehearse, propose, and wait for the outcome.

        Args:
            broken: What is wrong with each failing server.
        """
        suspects = self._suspects(broken)
        for name in suspects:
            self._guard.note(name, f"failing: {broken[name]}")
        with ExitStack() as held:
            for lock in self._locks:
                held.enter_context(lock)
            ready: set[str] = set()
            plans: list[_Plan] = []
            diagnosed = set()
            for name in suspects:
                hidden = {plan.service for plan in plans if plan.symptom is not None}
                if hidden.intersection(self._group[name].needs):
                    continue  # perhaps one more victim of the same server: see below
                diagnosed.add(name)
                if (plan := self._diagnose(name, broken[name], broken, ready)) is not None:
                    plans.append(plan)
            self._sort_out_victims(plans, broken, ready, diagnosed)
        numbers = {}
        for plan in plans:
            if (number := self._propose(plan)) is not None:
                numbers[number] = plan
        self._follow(numbers, set(broken))

    def _prepare(self, name: str, broken: Mapping[str, str], ready: set[str]) -> str | None:
        """Put a copy of everything ``name`` needs on the spares.

        What is broken was repaired there just before, so that copy stays.

        Returns:
            The server that couldn't be copied, if there is one.
        """
        for need in self._group[name].needs:
            if need not in ready and need not in broken:
                try:
                    snapshot = self._servers[need].snapshot()
                except RemoteError:
                    return need
                self._spares[need].load(snapshot)
                ready.add(need)
        return None

    def _diagnose(
        self, name: str, found: str, broken: Mapping[str, str], ready: set[str]
    ) -> _Plan | None:
        """Find a fix for a failing server. It is still in place on the copy afterwards."""
        service = self._group[name]
        try:
            fingerprint = str(self._servers[name].state()["fingerprint"])
        except RemoteError as error:
            self._leave(name, f"its host doesn't answer either ({error}), so a person must look")
            return None
        unsure = _Plan(
            name, Fix.RESTART, fingerprint, {"rehearsed": False, "problem": found}, copied=False
        )
        try:
            snapshot = self._servers[name].snapshot()
        except RemoteError as error:
            unsure.evidence["why"] = f"it couldn't be copied: {error}"
            return unsure
        if (missing := self._prepare(name, broken, ready)) is not None:
            unsure.evidence["why"] = f"{missing}, which it needs, couldn't be copied"
            return unsure
        stage = self._stage(service, snapshot, self._spares[name])
        result = rehearse(stage)
        if not result.reproduced:
            unsure.evidence["why"] = "a copy of it works, so its files are fine"
            unsure.copied = True
            return unsure
        trials = [_describe(name, trial) for trial in result.trials]
        evidence: dict[str, object] = {"rehearsed": True, "problem": found, "trials": trials}
        if result.chosen is not None:
            return _Plan(name, result.chosen, fingerprint, evidence)
        if self._suspect_healthy and service.needs:
            plan = self._blame_a_need(service, snapshot, evidence, trials)
            if plan is not None:
                return plan
        if self._advisor is not None:
            self._guard.note(name, "no built-in fix works; asking the AI model")
            try:
                advice = consult(
                    stage, Broken.from_snapshot(service, found, snapshot), self._advisor
                )
            except RemoteError as error:
                self._guard.note(name, f"asking the AI model failed: {error}")
            else:
                if advice.suggestion is not None:
                    trials.append(
                        {
                            "server": name,
                            "fix": "edit_config",
                            "worked": True,
                            "seconds": advice.seconds,
                        }
                    )
                    evidence["ai_reason"] = advice.suggestion.reason
                    evidence["ai_failures"] = list(advice.failures)
                    edit = advice.suggestion.edit
                    return _Plan(name, Fix.EDIT_CONFIG, fingerprint, evidence, edit)
        self._leave(name, "nothing that was tried works on a copy, so a person must look")
        return None

    def _blame_a_need(
        self,
        service: Service,
        snapshot: bytes,
        evidence: dict[str, object],
        trials: list[dict[str, object]],
    ) -> _Plan | None:
        """Try to cure ``service`` by fixing something it needs, although that looks healthy.

        A server can give right answers to its own checks and wrong ones to the
        server that fails. Restarts are left out: the copies were only just started.
        """
        self._spares[service.name].load(snapshot)
        for fix in (Fix.RESTORE_CONFIG, Fix.RESTORE_DATA):
            for need in reversed(service.needs):
                before = str(self._servers[need].state()["fingerprint"])
                copy = self._servers[need].snapshot()
                spare = self._spares[need]
                stage = self._stage(self._group[need], copy, spare, symptom=service)
                trial = stage.attempt(fix)
                trials.append(_describe(need, trial))
                if trial.worked:
                    return _Plan(need, fix, before, evidence, symptom=service.name)
                spare.load(copy)
        return None

    def _sort_out_victims(
        self,
        plans: list[_Plan],
        broken: Mapping[str, str],
        ready: set[str],
        diagnosed: set[str],
    ) -> None:
        """See which other failing servers work once the plans are carried out on the copies."""
        cured = {plan.service for plan in plans if plan.copied}
        cured |= {plan.symptom for plan in plans if plan.symptom}
        blamed = {*broken, *(plan.service for plan in plans)}
        recovers: dict[str, list[str]] = {plan.symptom: [] for plan in plans if plan.symptom}
        own_problem: list[str] = []
        for name, service in self._group.items():
            troubles = [need for need in service.needs if need in blamed]
            if name not in broken or name in diagnosed or not cured.issuperset(troubles):
                continue
            try:
                if self._prepare(name, broken, ready) is not None:
                    continue
                stage = self._stage(service, self._servers[name].snapshot(), self._spares[name])
                fails = stage.reproduces()
            except RemoteError:
                continue  # it can't be copied, so nothing can be said about it
            if fails:
                own_problem.append(name)
            else:
                cured.add(name)
                recovers[name] = troubles
        for plan in plans:
            cause = {plan.service, plan.symptom}
            mine = [
                name for name in recovers if name == plan.symptom or cause & set(recovers[name])
            ]
            if mine:
                plan.evidence["recovers"] = mine
                others = {
                    p.service
                    for p in plans
                    if p is not plan and any(p.service in recovers[name] for name in mine)
                }
                plan.evidence["with"] = sorted(others)
            if own := [n for n in own_problem if plan.service in self._group[n].needs]:
                plan.evidence["own_problem"] = own

    # ------------------------------------------------------------------ proposing

    def _propose(self, plan: _Plan) -> int | None:
        while True:
            try:
                return self._guard.propose(
                    plan.service, plan.fix, plan.fingerprint, plan.evidence, plan.edit, plan.symptom
                )
            except RemoteError as error:
                if error.status == 409:
                    return None  # healthy again, or a fix is already under way
                if error.status != 423:
                    self._leave(plan.service, f"the guard refused {plan.fix.value}: {error}")
                    if plan.symptom is not None:
                        self._leave(plan.symptom, f"left to a person, like {plan.service}")
                    return None
            self._sleep(5)  # the guard is stopped: ask again until someone resumes it

    def _follow(self, numbers: dict[int, _Plan], known: set[str]) -> None:
        """Wait for every outcome, taking back proposals that stop fitting.

        Args:
            numbers: The proposals.
            known: The servers that failed when they were made. If another one fails
                while they wait, the incident is a different one and starts again.
        """
        good = dict.fromkeys(numbers, 0)
        bad = dict.fromkeys(self._group, 0)
        while numbers:
            found = self._look()
            known = {name for name in known if found[name] is not None}
            new = set(self._suspects(found)) - known
            bad = {name: bad[name] + 1 if name in new else 0 for name in bad}
            failed = [name for name in bad if bad[name] >= BAD_LOOKS]
            for number, plan in list(numbers.items()):
                status, _ = self._guard.status(number)
                if status not in ("waiting", "approved", "running"):
                    del numbers[number]
                    if status == "rejected":
                        self._leave(plan.symptom or plan.service, "left to a person")
                elif status == "waiting":
                    patient = plan.symptom or plan.service
                    good[number] = good[number] + 1 if found[patient] is None else 0
                    if good[number] >= GOOD_LOOKS:
                        self._withdraw(number, "the server is healthy again")
                    elif self._changed(plan):
                        self._withdraw(number, "the server has changed since this was proposed")
                    elif failed:
                        self._withdraw(number, f"{failed[0]} fails too now, so looking again")
            self._sleep(1)

    def _withdraw(self, number: int, reason: str) -> None:
        try:
            self._guard.withdraw(number, reason)
        except RemoteError as error:
            if error.status != 409:  # 409: a person just decided, so follow that
                raise

    def _changed(self, plan: _Plan) -> bool:
        try:
            return self._servers[plan.service].state()["fingerprint"] != plan.fingerprint
        except RemoteError:
            return False  # can't tell; the guard checks again before it acts


def _describe(server: str, trial: Trial) -> dict[str, object]:
    return {
        "server": server,
        "fix": trial.fix.value,
        "worked": trial.worked,
        "seconds": trial.seconds,
        "problem": trial.problem,
    }


def groups(services: Mapping[str, Service]) -> list[dict[str, Service]]:
    """Split the servers into groups that have nothing to do with each other."""
    found: list[set[str]] = []
    for service in services.values():
        linked = {service.name, *service.needs}
        apart = [group for group in found if not group & linked]
        found = [*apart, linked.union(*(group for group in found if group & linked))]
    return [{n: s for n, s in services.items() if n in group} for group in found]


def main() -> None:
    """Look after every server in the services file."""
    parser = argparse.ArgumentParser(description="Rehearse fixes and propose them to the guard.")
    parser.add_argument("guard", help="address, e.g. http://10.89.53.50:9100")
    parser.add_argument("--model", help="address of an AI model, e.g. http://10.89.55.10:8080")
    args = parser.parse_args()
    services = load_services()
    guard = RemoteGuard(args.guard, read_key("propose"))
    look, rehearse_key = read_key("read"), read_key("twin")
    locks = {service.twin: threading.Lock() for service in services.values()}
    threads = [
        threading.Thread(
            target=Responder(
                group,
                {name: RemoteServer(service.host, look) for name, service in group.items()},
                {name: RemoteServer(service.twin, rehearse_key) for name, service in group.items()},
                # Always in the same order, so that two groups can't wait for each other.
                [locks[twin] for twin in sorted({service.twin for service in group.values()})],
                guard,
                advisor=Advisor(args.model) if args.model else None,
                # Switched off to measure what suspecting healthy-looking servers is worth.
                suspect_healthy=os.environ.get("LAB_TRUST_CHECKS") != "1",
            ).run,
            name=" ".join(group),
        )
        for group in groups(services)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
