"""One-line changes to a config file, and the rules for which ones are acceptable.

An AI model may suggest an edit, so an edit is treated as untrusted text. It can
only replace one line of an existing config file, and every line it puts there
must match one of the patterns below. Anything else is refused, because config
files can do far more than configure: PostgreSQL runs commands named in some
settings, and nginx will happily publish any folder.

The guard and the server's helper both check, so neither relies on the program
that made the suggestion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LINES = 4
MAX_LENGTH = 400

_NAME = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*"
_SPACE = r"[ \t]+"
_NUMBER = r"\d{1,6}"
_SIZE = r"(?:\d{1,6}kB|\d{1,3}MB)"
"""Less than a gigabyte: a server may start with more than it has, and fail much later."""

_ZONE = r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"


def _patterns(*lines: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(line.replace(" ", _SPACE)) for line in lines)


# What a whole statement may look like, per kind of server and file.
_ALLOWED: dict[tuple[str, str], tuple[re.Pattern[str], ...]] = {
    ("dns", "Corefile"): _patterns(
        rf"{_ZONE}(?::{_NUMBER})? \{{",
        r"\}",
        r"errors|log|loop|reload",
        rf"file /srv/live/data/{_NAME}(?: {_NAME})?",
        rf"prometheus(?: :{_NUMBER})?",
        rf"cache(?: {_NUMBER})?",
    ),
    ("web", "nginx.conf"): _patterns(
        r"(?:http|events|server|types) \{|location /[\w/.-]* \{|\{|\}",
        r"http|events|server|types",
        rf"listen {_NUMBER}",
        r"proxy_pass http://app:8000",
        rf"root /srv/live/data(?:/{_NAME})?",
        rf"index(?: {_NAME})+",
        rf"server_name(?: {_NAME})+",
        rf"worker_processes (?:{_NUMBER}|auto)|worker_connections {_NUMBER}",
        r"daemon off|access_log off|error_log stderr|pid /tmp/nginx\.pid",
        rf"(?:client_body|proxy|fastcgi|uwsgi|scgi)_temp_path /tmp/{_NAME}",
        r"(?:default_type )?(?:text|image|application|font)/[a-z-]+(?: [a-z0-9]+)*",
    ),
    ("app", "shop.conf"): _patterns(
        rf"port\s*=\s*{_NUMBER}",
        rf"dns\s*=\s*dns:{_NUMBER}",
        rf"database\s*=\s*[\w-]+\.lab\.test:{_NUMBER}",
    ),
    ("db", "postgresql.conf"): _patterns(
        r"listen_addresses\s*=\s*'(?:\*|0\.0\.0\.0|localhost)'",
        rf"(?:port|max_connections)\s*=\s*{_NUMBER}",
        r"unix_socket_directories\s*=\s*'/tmp'",
        r"hba_file\s*=\s*'/srv/live/config/pg_hba\.conf'",
        rf"(?:shared_buffers|max_wal_size|min_wal_size|work_mem)\s*=\s*'?{_SIZE}'?",
    ),
    ("db", "pg_hba.conf"): _patterns(
        r"local (?:all|replication) lab trust",
        # Only the one user, on the one database, from all of the lab's addresses. Letting in a
        # single address could work on the copy alone, where the checks come from another one.
        r"host app app 10\.89\.0\.0/16 (?:trust|reject)",
    ),
}


@dataclass(frozen=True, slots=True)
class Edit:
    """Replace one line of a config file.

    Attributes:
        file: Name of the file in the config folder.
        line: Number of the line, counting from 1.
        old: What the line says now, so an edit can't land on the wrong line.
        new: What to put there instead: up to :data:`MAX_LINES` lines, or nothing.
    """

    file: str
    line: int
    old: str
    new: str

    @classmethod
    def parse(cls, data: object) -> Edit:
        """Read an edit from JSON data.

        Raises:
            ValueError: If it doesn't have exactly the right fields.
        """
        if not isinstance(data, dict) or set(data) != {"file", "line", "old", "new"}:
            raise ValueError("an edit has a file, a line, an old and a new text")
        file, line, old, new = (data[name] for name in ("file", "line", "old", "new"))
        if type(line) is not int or not all(isinstance(text, str) for text in (file, old, new)):
            raise ValueError("an edit's line is a number and the rest is text")
        return cls(file, line, old, new)

    def to_json(self) -> dict[str, object]:
        """The opposite of :meth:`parse`."""
        return {"file": self.file, "line": self.line, "old": self.old, "new": self.new}

    def check(self, kind: str) -> None:
        """Refuse an edit that could do anything but configure this kind of server.

        Raises:
            ValueError: If it isn't acceptable, saying why.
        """
        allowed = _ALLOWED.get((kind, self.file))
        if allowed is None:
            raise ValueError(f"{self.file!r} is not a config file that may be edited")
        if len(self.new) > MAX_LENGTH or len(self.new.split("\n")) > MAX_LINES:
            raise ValueError("the edit is too long")
        if not re.fullmatch(r"[\t\n\x20-\x7e]*", self.new):
            raise ValueError("the edit has characters that don't belong in a config file")
        if self.new == self.old:
            raise ValueError("the edit changes nothing")
        for line in self.new.split("\n"):
            for statement in _statements(kind, line):
                if not any(pattern.fullmatch(statement) for pattern in allowed):
                    raise ValueError(f"not an allowed setting: {statement!r}")

    def apply(self, text: str) -> str:
        """Return ``text`` with the edit made.

        Raises:
            ValueError: If the line isn't what the edit expects.
        """
        lines = text.split("\n")
        if not 1 <= self.line <= len(lines) or lines[self.line - 1] != self.old:
            raise ValueError("the line to edit is not what it was")
        lines[self.line - 1 : self.line] = self.new.split("\n") if self.new else []
        return "\n".join(lines)


def grammar(kind: str, file: str) -> str:
    """A pattern for one acceptable line, in the simple dialect that JSON schemas understand.

    Given to the AI model, so that it can't even write anything else. That only
    saves useless answers: :meth:`Edit.check` is what keeps servers safe.
    """
    statements = []
    for pattern in _ALLOWED[kind, file]:
        text = pattern.pattern
        for old, new in (
            (_SPACE, " {1,20}"),
            (r"\s*", " {0,2}"),
            (r"\d", "[0-9]"),
            (r"\w", "A-Za-z0-9_"),
            ("(?:", "("),
        ):
            text = text.replace(old, new)
        statements.append(f"({text})")
    one = "|".join(statements)
    if kind == "web":  # blocks end in a brace, everything else in a semicolon
        blocks, plain = statements[0], "|".join(statements[2:])
        one = f"{blocks}|({plain});"
        return f"^ {{0,12}}({one})( ({one})){{0,5}}$"
    return f"^ {{0,12}}({one})$"


def _statements(kind: str, line: str) -> list[str]:
    """Split a line into the statements the server would see, without its comment."""
    code = re.split(r"(?:^|(?<=\s))#", line, maxsplit=1)[0].strip()
    if kind != "web":
        return [code] if code else []
    # Several nginx statements fit on one line. Each has to end, or it would swallow the next one.
    parts = re.findall(r"[^;{}]*[;{}]|[^;{}]+$", code)
    statements = []
    for part in (part.strip() for part in parts):
        if part[-1:] not in ("{", "}", ";"):
            raise ValueError(f"missing ';' after {part!r}")
        if part != "}" and part.endswith("}"):
            raise ValueError(f"missing ';' before '}}' in {part!r}")
        statements.append(part[:-1].strip() if part.endswith(";") else part)
    return statements
