"""Ask a server a real question and compare the answer.

A check acts like a user: it only knows an address, a question and the right
answer. So it catches every failure a user would notice, including a server that
runs happily and answers wrongly.
"""

from __future__ import annotations

import http.client
import socket
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from sentinelops.live.traffic import Result, encode_query, judge

TIMEOUT = 2.0
"""Seconds to wait for an answer."""


@dataclass(frozen=True, slots=True)
class Check:
    """One question with its right answer.

    Attributes:
        ask: A name (dns), a path (web) or a query (db).
        expect: The address, a piece of the page, or the exact result.
    """

    ask: str
    expect: str


def _dns(host: str, port: int, check: Check) -> str | None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(TIMEOUT)
        sock.connect((host, port))
        sock.send(encode_query(1, check.ask))
        result = judge(sock.recv(4096), check.expect)
    return None if result is Result.OK else f"{result.value} answer for {check.ask}"


def _web(host: str, port: int, check: Check) -> str | None:
    connection = http.client.HTTPConnection(host, port, timeout=TIMEOUT)
    try:
        connection.request("GET", check.ask)
        response = connection.getresponse()
        page = response.read(1_000_000).decode(errors="replace")
    finally:
        connection.close()
    if response.status != 200:
        return f"status {response.status} for {check.ask}"
    return None if check.expect in page else f"wrong page for {check.ask}"


def _db(host: str, port: int, check: Check) -> str | None:
    target = f"host={host} port={port} user=app dbname=app connect_timeout=2"
    done = subprocess.run(
        ["psql", target, "--no-psqlrc", "--no-password", "-tAc", check.ask],
        capture_output=True,
        text=True,
        timeout=TIMEOUT + 1,
    )
    if done.returncode != 0:
        return done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "query failed"
    return None if done.stdout.strip() == check.expect else "wrong result for a query"


CHECKS: dict[str, Callable[[str, int, Check], str | None]] = {
    "dns": _dns,
    "web": _web,
    "app": _web,
    "db": _db,
}
"""How to ask each kind of server; the keys match :data:`~sentinelops.live.kinds.KINDS`."""


def problem(kind: str, host: str, port: int, checks: tuple[Check, ...]) -> str | None:
    """Run ``checks`` and return what is wrong, or ``None`` if every answer is right."""
    for check in checks:
        try:
            found = CHECKS[kind](host, port, check)
        except (TimeoutError, subprocess.TimeoutExpired):
            found = "no answer in time"
        except ConnectionRefusedError:
            found = "connection refused"
        except (OSError, http.client.HTTPException) as error:
            found = f"no usable answer: {error}"
        if found is not None:
            return found
    return None
