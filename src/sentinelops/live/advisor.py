"""Ask a small language model which config line is wrong.

Used only when none of the built-in fixes works on the copy. The model runs on
this machine, in a container without internet, so nothing about a server leaves
it. It never acts: each suggestion is checked by the rules in
:mod:`sentinelops.live.edits` and tried on a copy, and what went wrong is fed
into the next question.

The model reads the server's own log and config, which an attacker may have
written. That is why nothing it says is trusted, only tested.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
import urllib.request
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from sentinelops.live.edits import Edit, grammar
from sentinelops.live.kinds import KINDS
from sentinelops.live.rpc import RemoteError
from sentinelops.live.services import Service

LOG_LINES = 8
MAX_FILE = 6000
"""Characters of a config file the model gets to see."""


@dataclass(frozen=True, slots=True)
class Suggestion:
    """What the model suggested.

    Attributes:
        edit: The change.
        reason: Why, in the model's words. Nobody has checked it.
    """

    edit: Edit
    reason: str


@dataclass(frozen=True, slots=True)
class Broken:
    """What the model gets to know about a broken server.

    Attributes:
        service: The server.
        problem: What its users see.
        config: Its config files.
        data_files: Names of its data files, if they are fixed.
        log: Its last log lines.
    """

    service: Service
    problem: str
    config: Mapping[str, str]
    data_files: tuple[str, ...]
    log: tuple[str, ...]

    @classmethod
    def from_snapshot(cls, service: Service, problem: str, snapshot: bytes) -> Broken:
        """Read it from a server's snapshot."""
        config: dict[str, str] = {}
        data_files: list[str] = []
        state: dict[str, Any] = {}
        with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                file = tar.extractfile(member) if member.isfile() else None
                if file is None:
                    continue
                if path.parts[:2] == ("live", "config"):
                    config[path.name] = file.read().decode(errors="replace")
                elif path.parts[:2] == ("live", "data") and KINDS[service.kind].data_is_fixed:
                    data_files.append(str(path.relative_to("live/data")))
                elif path.name == "state.json":
                    state = json.loads(file.read())
        log = tuple(str(line)[:300] for line in state.get("log", [])[-LOG_LINES:])
        return cls(service, problem, config, tuple(sorted(data_files)[:20]), log)


def _places(broken: Broken) -> dict[str, tuple[str, int, str]]:
    """Every line that could be changed, by the name the model knows it by (``file:line``)."""
    return {
        f"{file}:{number}": (file, number, line)
        for file, text in broken.config.items()
        for number, line in enumerate(text[:MAX_FILE].split("\n"), 1)
        if line.strip() and not line.strip().startswith("#")
    }


def _named_in_log(broken: Broken) -> list[str]:
    """The line the server's log complained about last, and the one before it.

    A server often notices a missing character only on the next line.
    """
    files = "|".join(re.escape(file) for file in broken.config)
    found = re.findall(rf'({files})"?(?::| line )(\d+)', "\n".join(broken.log))
    if not found:
        return []
    places = list(_places(broken))
    name = ":".join(found[-1])
    if name not in places:
        return []
    index = places.index(name)
    before = places[max(index - 1, 0)]
    return [before, name] if before != name and before.startswith(found[-1][0]) else [name]


def prompt(broken: Broken, failures: list[str]) -> list[dict[str, str]]:
    """The question for the model."""
    kind = KINDS[broken.service.kind]
    asks = " and ".join(check.ask for check in broken.service.checks)
    parts = [
        f"Server: {kind.about}",
        f"Users connect to port {broken.service.port} and ask for: {asks}",
        f"What they get: {broken.problem}",
    ]
    if broken.data_files:
        parts.append(f"Files in /srv/live/data: {', '.join(broken.data_files)}")
    lines = [f"{place}: {line}" for place, (_, _, line) in _places(broken).items()]
    parts.append("Config:\n" + "\n".join(lines))
    parts.append("Server log:\n" + ("\n".join(broken.log) or "(empty)"))
    if named := _named_in_log(broken):
        parts.append(f"Going by the log, the mistake is in {' or '.join(named)}.")
    if failures:
        parts.append("Already tried, and did NOT work. Suggest something else:")
        parts += [f"- {failure}" for failure in failures]
    return [
        {
            "role": "system",
            "content": (
                "You repair server config files. One line has a mistake: a typo, a wrong value or "
                "a missing character. Compare every line with what users ask for, the files that "
                'exist and the log. Answer with JSON: a short "reason", the "line" to change, '
                'its "old" text, and "new", the full corrected text. "new" must differ from the '
                "line as it is now."
            ),
        },
        {"role": "user", "content": "\n\n".join(parts)},
    ]


class Advisor:
    """A language model behind an OpenAI-style HTTP address, such as llama.cpp's.

    Args:
        url: Its address, e.g. ``http://10.89.55.10:8080``.
        ask: Sends a request and returns the answer; replaced in tests.
    """

    def __init__(self, url: str, ask: Callable[[str, bytes], bytes] | None = None) -> None:
        """Store the address."""
        self._url = f"{url}/v1/chat/completions"
        self._ask = ask or _post

    def suggest(
        self, broken: Broken, failures: list[str], number: int = 0, closed: Collection[str] = ()
    ) -> Suggestion:
        """Ask for one edit.

        Args:
            broken: The server.
            failures: Earlier suggestions and why each was no good.
            number: How many answers it gave before. The first is its best guess; later ones vary.
            closed: Lines it may not suggest any more, as ``file:line``.

        Raises:
            RemoteError: If the model can't be reached.
            ValueError: If its answer makes no sense.
        """
        places = {name: place for name, place in _places(broken).items() if name not in closed}
        if named := [name for name in _named_in_log(broken) if name in places]:
            places = {name: places[name] for name in named}  # the rest only once these are closed
        if not places:
            raise ValueError("there is no line left to change")
        kind = broken.service.kind
        # It repeats the old line before writing the new one: small models edit better than
        # they compose.
        answers = [
            {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "maxLength": 150},
                    "line": {"const": name},
                    "old": {"const": old.strip()},
                    "new": {"type": "string", "pattern": grammar(kind, file)},
                },
                "required": ["reason", "line", "old", "new"],
                "additionalProperties": False,
            }
            for name, (file, _, old) in places.items()
        ]
        request = {
            "messages": prompt(broken, failures),
            "temperature": min(0.3 * number, 1.2),
            "seed": number,
            "max_tokens": 300,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "edit", "schema": {"oneOf": answers}},
            },
        }
        answer = json.loads(self._ask(self._url, json.dumps(request).encode()))
        try:
            said = json.loads(answer["choices"][0]["message"]["content"])
            file, line, old = places[said["line"]]
            new, reason = str(said["new"]).rstrip(), str(said["reason"])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"the answer names no line that may be changed: {error}") from error
        return Suggestion(Edit(file, line, old, new), reason)


def _post(url: str, body: bytes) -> bytes:
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            answer: bytes = response.read()
            return answer
    except OSError as error:
        raise RemoteError(0, f"the model doesn't answer: {error}") from error
