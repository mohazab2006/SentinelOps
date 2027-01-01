"""Send steady DNS queries to the lab and count how many get the right answer.

This is the lab's independent judge: it plays the users, so the share of failed
queries comes from here and never from the agent. An answer counts as right only
if it holds the address the zone should give, so a server that answers quickly
but wrongly is a failure too.

Queries are sent on a fixed schedule whether or not earlier ones were answered.
Waiting for answers would send fewer queries during an outage and hide how bad
it was. Each second's queries are reported as one line of JSON, once every one
of them has been answered or has timed out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import socket
import struct
import time
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

ZONE = "lab.test"
HOSTS = 50
"""The zone holds ``host-1`` to ``host-50``; ``host-N`` has the address ``192.0.2.N``."""

_HEADER = struct.Struct("!HHHHHH")
_RECORD = struct.Struct("!HHIH")
_TYPE_A = 1
_CLASS_IN = 1


class Result(StrEnum):
    """What happened to one query."""

    OK = "ok"
    """The right address came back."""

    WRONG = "wrong"
    """An answer came back without the right address."""

    ERROR = "error"
    """The server replied with an error, such as SERVFAIL or NXDOMAIN."""

    TIMEOUT = "timeout"
    """No reply in time."""


def encode_query(query_id: int, name: str) -> bytes:
    """Build a DNS query for the IPv4 address of ``name``."""
    labels = b"".join(bytes([len(part)]) + part.encode("ascii") for part in name.split("."))
    question = labels + b"\0" + struct.pack("!HH", _TYPE_A, _CLASS_IN)
    return _HEADER.pack(query_id, 0x0100, 1, 0, 0, 0) + question


def _skip_name(packet: bytes, offset: int) -> int:
    """Return the offset just after the name that starts at ``offset``."""
    while True:
        length = packet[offset]
        if length >= 0xC0:  # a pointer to an earlier name ends this one
            return offset + 2
        offset += 1 + length
        if length == 0:
            return offset


def _read_addresses(reply: bytes) -> tuple[int, list[str]]:
    """Return the error code and the IPv4 addresses in ``reply``, up to where it is malformed."""
    found: list[str] = []
    code = 0
    try:
        _, flags, questions, answers, _, _ = _HEADER.unpack_from(reply)
        code = flags & 0x000F
        offset = _HEADER.size
        for _ in range(questions):
            offset = _skip_name(reply, offset) + 4
        for _ in range(answers):
            offset = _skip_name(reply, offset)
            kind, _, _, length = _RECORD.unpack_from(reply, offset)
            offset += _RECORD.size
            if kind == _TYPE_A and len(reply[offset : offset + length]) == 4:
                found.append(socket.inet_ntoa(reply[offset : offset + length]))
            offset += length
    except (struct.error, IndexError):
        pass
    return code, found


def addresses(reply: bytes) -> list[str]:
    """Return the IPv4 addresses in ``reply``; none if it is an error."""
    code, found = _read_addresses(reply)
    return [] if code else found


def judge(reply: bytes, address: str) -> Result:
    """Decide whether ``reply`` gives ``address``. A malformed reply is ``WRONG``."""
    code, found = _read_addresses(reply)
    if code:
        return Result.ERROR
    return Result.OK if address in found else Result.WRONG


@dataclass(frozen=True, slots=True)
class _Pending:
    second: int
    address: str
    deadline: float


class _Client(asyncio.DatagramProtocol):
    """Matches replies to queries and counts results by the second they were sent in."""

    def __init__(self) -> None:
        self.pending: dict[int, _Pending] = {}
        self.counts: dict[int, Counter[Result]] = {}

    def record(self, second: int, result: Result) -> None:
        self.counts.setdefault(second, Counter())[result] += 1

    def datagram_received(self, data: bytes, addr: object) -> None:
        if len(data) < 2:
            return
        query = self.pending.pop(int.from_bytes(data[:2], "big"), None)
        if query is not None:  # otherwise a reply that came after its timeout
            late = query.deadline <= asyncio.get_running_loop().time()
            self.record(query.second, Result.TIMEOUT if late else judge(data, query.address))

    def error_received(self, exc: Exception) -> None:
        """Ignore network errors: the query they belong to times out."""

    def expire(self, now: float) -> None:
        for query_id in [i for i, q in self.pending.items() if q.deadline <= now]:
            self.record(self.pending.pop(query_id).second, Result.TIMEOUT)


def _line(second: int, counts: Counter[Result]) -> str:
    total = counts.total()
    return json.dumps(
        {
            "second": second,
            "sent": total,
            **{result.value: counts[result] for result in Result},
            "failed_share": round(1 - counts[Result.OK] / total, 4) if total else 0.0,
        }
    )


async def run(
    host: str,
    port: int,
    *,
    rate: int,
    seconds: int | None = None,
    timeout: float = 1.0,
    seed: int = 0,
    ready_timeout: float = 30.0,
) -> Counter[Result]:
    """Wait for a first right answer, then send ``rate`` queries a second and print each second.

    Args:
        host: Server to query.
        port: Its UDP port.
        rate: Queries per second.
        seconds: How long to send for; ``None`` means until cancelled.
        timeout: Seconds to wait for a reply.
        seed: Seed for the order in which names are asked for.
        ready_timeout: Seconds to wait for the first right answer.

    Returns:
        How many queries had each result.

    Raises:
        ValueError: If ``rate`` or ``timeout`` allows more open queries than DNS has ids.
        TimeoutError: If no right answer came within ``ready_timeout``.
    """
    if rate < 1 or timeout <= 0 or rate * (timeout + 1) > 0xFFFF:
        raise ValueError("rate and timeout must be positive, with fewer than 65536 open queries")
    names = random.Random(seed)
    loop = asyncio.get_running_loop()
    transport, client = await loop.create_datagram_endpoint(_Client, remote_addr=(host, port))
    next_id = 0

    def send(second: int) -> None:
        nonlocal next_id
        next_id = (next_id + 1) & 0xFFFF
        number = names.randint(1, HOSTS)
        client.pending[next_id] = _Pending(second, f"192.0.2.{number}", loop.time() + timeout)
        transport.sendto(encode_query(next_id, f"host-{number}.{ZONE}"))

    try:
        give_up = loop.time() + ready_timeout
        while not any(counts[Result.OK] for counts in client.counts.values()):
            if loop.time() > give_up:
                raise TimeoutError(f"no right answer from {host}:{port} in {ready_timeout:g}s")
            send(-1)
            await asyncio.sleep(0.2)
            client.expire(loop.time())
        client.pending.clear()
        client.counts.clear()

        totals: Counter[Result] = Counter()
        print(json.dumps({"event": "started", "unix_time": time.time(), "rate": rate}), flush=True)
        start = loop.time()
        sent = printed = 0
        while seconds is None or printed < seconds:
            elapsed = loop.time() - start
            due = int(elapsed * rate) + 1
            if seconds is not None:
                due = min(due, seconds * rate)
            while sent < due:
                send(sent // rate)
                sent += 1
            client.expire(loop.time())
            # Checking pending too keeps a late second from being printed half counted.
            while (
                elapsed > printed + 1 + timeout
                and sent >= (printed + 1) * rate
                and all(query.second > printed for query in client.pending.values())
            ):
                counts = client.counts.pop(printed, Counter())
                totals += counts
                print(_line(printed, counts), flush=True)
                printed += 1
                if printed == seconds:
                    break
            await asyncio.sleep(0.005)
        return totals
    finally:
        transport.close()


def main() -> None:
    """Parse the command line and send traffic."""
    parser = argparse.ArgumentParser(description="Send DNS queries and check the answers.")
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=53)
    parser.add_argument("--rate", type=int, default=50, help="queries per second")
    parser.add_argument("--seconds", type=int, help="stop after this long (default: never)")
    parser.add_argument("--timeout", type=float, default=1.0, help="seconds to wait for a reply")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    totals = asyncio.run(
        run(
            args.host,
            args.port,
            rate=args.rate,
            seconds=args.seconds,
            timeout=args.timeout,
            seed=args.seed,
        )
    )
    print(json.dumps({"event": "finished", **{r.value: totals[r] for r in Result}}), flush=True)


if __name__ == "__main__":
    main()
