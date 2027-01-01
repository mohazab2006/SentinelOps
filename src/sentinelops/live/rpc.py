"""The small HTTP layer the lab's programs talk to each other with.

Each program proves who it is with a key. The keys are random files made by
``live/setup.py``, and a container is only given the ones it needs.
"""

from __future__ import annotations

import hmac
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

KEYS = Path("/run/secrets")


class RemoteError(Exception):
    """A refused or failed request.

    Attributes:
        status: HTTP status code; 0 if the other side couldn't be reached.
    """

    def __init__(self, status: int, message: str) -> None:
        """Store the status and the message."""
        super().__init__(message)
        self.status = status


def read_key(name: str) -> str:
    """Return the key called ``name`` that this container was given.

    Raises:
        ValueError: If the key is too short to be one that ``live/setup.py`` made.
    """
    key = (KEYS / name).read_text().strip()
    if len(key) < 32:
        raise ValueError(f"key {name!r} is missing or too short; run live/setup.py")
    return key


def call(url: str, key: str, body: bytes | None = None, *, timeout: float = 10.0) -> bytes:
    """Send a request (a POST if there is a ``body``) and return the answer.

    Raises:
        RemoteError: If it was refused or nothing answered.
    """
    request = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer: bytes = response.read()
            return answer
    except urllib.error.HTTPError as error:
        raise RemoteError(error.code, error.read().decode(errors="replace")) from error
    except OSError as error:
        raise RemoteError(0, f"no answer: {error}") from error


class Handler(BaseHTTPRequestHandler):
    """Base of the lab's HTTP servers: checks size and key, turns errors into answers."""

    max_body = 64 * 1024

    def route(self, method: str, path: str, body: bytes) -> bytes:
        """Answer one request. Call :meth:`require` before doing anything."""
        raise NotImplementedError

    def require(self, *keys: str) -> None:
        """Refuse the request unless it carries one of ``keys``.

        Raises:
            RemoteError: If it doesn't.
        """
        given = self.headers.get("Authorization", "").encode()
        if not any([hmac.compare_digest(given, f"Bearer {key}".encode()) for key in keys]):
            raise RemoteError(403, "wrong key")

    def _answer(self, method: str) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= self.max_body:
                raise RemoteError(413, "too large")
            status, body = 200, self.route(method, self.path, self.rfile.read(length))
        except RemoteError as error:
            status, body = error.status or 502, str(error).encode()
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            status, body = 400, f"bad request: {error}".encode()
        except Exception as error:  # the other side gets an answer whatever goes wrong
            status, body = 500, f"{type(error).__name__}: {error}".encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Answer a GET request."""
        self._answer("GET")

    def do_POST(self) -> None:
        """Answer a POST request."""
        self._answer("POST")

    def log_message(self, format: str, *args: object) -> None:
        """Log nothing: the programs report what matters themselves."""
