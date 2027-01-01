import asyncio
import json
import socket
import struct
from collections.abc import Callable

import pytest

from sentinelops.live.traffic import Result, _Client, _Pending, encode_query, judge, run


def _reply(query: bytes, *addresses: str, rcode: int = 0) -> bytes:
    header = query[:2] + struct.pack("!HHHHH", 0x8180 | rcode, 1, len(addresses), 0, 0)
    records = b"".join(
        b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 5, 4) + socket.inet_aton(address)
        for address in addresses
    )
    return header + query[12:] + records


def _asked_address(query: bytes) -> str:
    label = query[13 : 13 + query[12]].decode()
    return f"192.0.2.{label.removeprefix('host-')}"


def test_query_matches_the_dns_wire_format() -> None:
    assert encode_query(0x1234, "host-7.lab.test") == (
        b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00"
        b"\x06host-7\x03lab\x04test\x00\x00\x01\x00\x01"
    )


def test_judges_replies() -> None:
    query = encode_query(1, "host-7.lab.test")
    assert judge(_reply(query, "192.0.2.7"), "192.0.2.7") is Result.OK
    assert judge(_reply(query, "192.0.2.9", "192.0.2.7"), "192.0.2.7") is Result.OK
    assert judge(_reply(query, "192.0.2.9"), "192.0.2.7") is Result.WRONG
    assert judge(_reply(query), "192.0.2.7") is Result.WRONG
    assert judge(_reply(query, rcode=2), "192.0.2.7") is Result.ERROR
    assert judge(_reply(query, rcode=3), "192.0.2.7") is Result.ERROR


def test_cut_off_replies_are_never_ok() -> None:
    whole = _reply(encode_query(1, "host-7.lab.test"), "192.0.2.7")
    for length in range(len(whole)):
        assert judge(whole[:length], "192.0.2.7") is Result.WRONG


class _Server(asyncio.DatagramProtocol):
    def __init__(self, answer: Callable[[int, bytes], bytes | None]) -> None:
        self.answer = answer
        self.seen = 0

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr) -> None:
        self.seen += 1
        reply = self.answer(self.seen, data)
        if reply is not None:
            self.transport.sendto(reply, addr)


async def _measure(answer: Callable[[int, bytes], bytes | None], **options):
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(
        lambda: _Server(answer), local_addr=("127.0.0.1", 0)
    )
    try:
        port = transport.get_extra_info("sockname")[1]
        return await run("127.0.0.1", port, timeout=0.3, **options)
    finally:
        transport.close()


def test_counts_every_query_once_by_its_result(capsys: pytest.CaptureFixture[str]) -> None:
    def answer(seen: int, query: bytes) -> bytes | None:
        if seen == 1:  # the query that checks the server is ready
            return _reply(query, _asked_address(query))
        return [
            _reply(query, _asked_address(query)),
            _reply(query, "203.0.113.1"),
            _reply(query, rcode=2),
            None,
        ][seen % 4]

    totals = asyncio.run(_measure(answer, rate=40, seconds=2))

    assert totals == {result: 20 for result in Result}
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["sent"] for line in lines if "second" in line] == [40, 40]
    assert all(line["failed_share"] == 0.75 for line in lines if "second" in line)


def test_a_reply_after_its_deadline_is_a_timeout() -> None:
    async def receive(seconds_left: float) -> Result:
        client = _Client()
        now = asyncio.get_running_loop().time()
        client.pending[1] = _Pending(0, "192.0.2.7", now + seconds_left)
        client.datagram_received(_reply(encode_query(1, "host-7.lab.test"), "192.0.2.7"), None)
        return next(iter(client.counts[0]))

    assert asyncio.run(receive(-0.001)) is Result.TIMEOUT
    assert asyncio.run(receive(10)) is Result.OK


def test_gives_up_when_no_right_answer_comes() -> None:
    with pytest.raises(TimeoutError, match="no right answer"):
        asyncio.run(_measure(lambda _, query: None, rate=10, seconds=1, ready_timeout=0.5))


def test_rejects_more_open_queries_than_dns_has_ids() -> None:
    with pytest.raises(ValueError, match="65536"):
        asyncio.run(run("127.0.0.1", 9, rate=60_000))
