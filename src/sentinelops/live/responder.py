"""Watch every server, and when one fails, rehearse fixes and propose the best one.

The responder can look at real servers and change spare ones. It holds no key
that could change a real server or approve anything: all it can do with a fix is
propose it to the guard.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable
from typing import Protocol

from sentinelops.live.advisor import Advisor, Broken
from sentinelops.live.edits import Edit
from sentinelops.live.kinds import Fix
from sentinelops.live.rehearsal import RemoteServer, Stage, consult, rehearse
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
    ) -> int:
        """File a proposal and return its number."""
        wanted = {
            "service": service,
            "fix": fix.value,
            "fingerprint": fingerprint,
            "evidence": evidence,
            "edit": None if edit is None else edit.to_json(),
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


class Responder:
    """Looks after one server.

    Args:
        service: The server.
        server: Its helper, for looking only.
        spare: The server to rehearse on.
        spare_lock: Held while rehearsing, because servers of a kind share a spare.
        guard: Where proposals go.
        advisor: The AI model to ask when no built-in fix works, if there is one.
        stage: Sets up a rehearsal.
        sleep: Waits for some seconds.
    """

    def __init__(
        self,
        service: Service,
        server: RemoteServer,
        spare: RemoteServer,
        spare_lock: threading.Lock,
        guard: GuardClient,
        *,
        advisor: Advisor | None = None,
        stage: Callable[[Service, bytes, RemoteServer], Stage] = Stage,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Store the parts; call :meth:`run` to start."""
        self.service = service
        self._server = server
        self._spare = spare
        self._spare_lock = spare_lock
        self._guard = guard
        self._advisor = advisor
        self._stage = stage
        self._sleep = sleep

    def run(self) -> None:
        """Look after the server for ever."""
        while True:
            try:
                self._wait_until_broken()
                self.handle()
            except RemoteError as error:  # the guard or a spare is away: try again later
                print(json.dumps({"service": self.service.name, "error": str(error)}), flush=True)
                self._sleep(RETRY_SECONDS)

    def _wait_until_broken(self) -> None:
        bad = 0
        while bad < BAD_LOOKS:
            bad = 0 if self.service.problem() is None else bad + 1
            self._sleep(1)

    def handle(self) -> None:
        """Deal with one failure: rehearse, propose, and wait for the outcome."""
        name = self.service.name
        found = self.service.problem()
        if found is None:
            return
        self._guard.note(name, f"failing: {found}")
        try:
            before = self._server.state()
        except RemoteError as error:
            self._leave_to_person(
                f"its host doesn't answer either ({error}), so a person must look"
            )
            return
        fix, evidence, edit = self._find_fix(found)
        if fix is None:
            self._leave_to_person("nothing that was tried works on a copy, so a person must look")
            return
        try:
            number = None
            while number is None:
                try:
                    number = self._guard.propose(
                        name, fix, str(before["fingerprint"]), evidence, edit
                    )
                except RemoteError as error:
                    if error.status != 423:
                        raise
                    self._sleep(5)  # the guard is stopped: ask again until someone resumes it
        except RemoteError as error:
            if error.status == 409:
                return  # healthy again, or a fix is already under way
            self._leave_to_person(f"the guard refused {fix.value}: {error}")
            return
        if self._follow(number, str(before["fingerprint"])) == "rejected":
            self._leave_to_person("left to a person")

    def _follow(self, number: int, fingerprint: str) -> str:
        """Wait for a proposal's outcome, taking it back if it stops fitting the server."""
        good = 0
        while True:
            status, _ = self._guard.status(number)
            if status not in ("waiting", "approved", "running"):
                return status
            if status == "waiting":
                good = good + 1 if self.service.problem() is None else 0
                reason = None
                if good >= GOOD_LOOKS:
                    reason = "the server is healthy again"
                elif self._changed(fingerprint):
                    reason = "the server has changed since this was proposed"
                if reason is not None:
                    try:
                        self._guard.withdraw(number, reason)
                    except RemoteError as error:
                        if error.status != 409:  # 409: a person just decided, so follow that
                            raise
            self._sleep(1)

    def _changed(self, fingerprint: str) -> bool:
        try:
            return self._server.state()["fingerprint"] != fingerprint
        except RemoteError:
            return False  # can't tell; the guard checks again before it acts

    def _find_fix(self, found: str) -> tuple[Fix | None, dict[str, object], Edit | None]:
        guess: dict[str, object] = {"rehearsed": False, "problem": found}
        try:
            snapshot = self._server.snapshot()
        except RemoteError as error:
            return Fix.RESTART, {**guess, "why": f"it couldn't be copied: {error}"}, None
        with self._spare_lock:
            stage = self._stage(self.service, snapshot, self._spare)
            result = rehearse(stage)
            advice = None
            if result.reproduced and result.chosen is None and self._advisor is not None:
                broken = Broken.from_snapshot(self.service, found, snapshot)
                self._guard.note(self.service.name, "no built-in fix works; asking the AI model")
                try:
                    advice = consult(stage, broken, self._advisor)
                except RemoteError as error:
                    self._guard.note(self.service.name, f"asking the AI model failed: {error}")
        if not result.reproduced:
            return Fix.RESTART, {**guess, "why": "a copy of it works, so its files are fine"}, None
        trials: list[dict[str, object]] = [
            {"fix": t.fix.value, "worked": t.worked, "seconds": t.seconds, "problem": t.problem}
            for t in result.trials
        ]
        evidence: dict[str, object] = {"rehearsed": True, "problem": found, "trials": trials}
        if advice is None or advice.suggestion is None:
            return result.chosen, evidence, None
        trials.append({"fix": "edit_config", "worked": True, "seconds": advice.seconds})
        evidence["ai_reason"] = advice.suggestion.reason
        evidence["ai_failures"] = list(advice.failures)
        return Fix.EDIT_CONFIG, evidence, advice.suggestion.edit

    def _leave_to_person(self, text: str) -> None:
        """Say so once, then do nothing until the server works again."""
        self._guard.note(self.service.name, text)
        while self.service.problem() is not None:
            self._sleep(1)
        self._guard.note(self.service.name, "working again")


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
                service,
                RemoteServer(service.host, look),
                RemoteServer(service.twin, rehearse_key),
                locks[service.twin],
                guard,
                advisor=Advisor(args.model) if args.model else None,
            ).run,
            name=service.name,
        )
        for service in services.values()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
