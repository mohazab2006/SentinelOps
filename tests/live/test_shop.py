import re
import socket
import struct
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from sentinelops.live import shop
from sentinelops.live.shop import ShopError, _Shop, look_up, parse_config
from sentinelops.live.traffic import addresses, encode_query

TEMPLATES = Path(__file__).parents[2] / "live" / "templates" / "app"


def _reply(query: bytes, *found: str, rcode: int = 0) -> bytes:
    header = query[:2] + struct.pack("!HHHHH", 0x8180 | rcode, 1, len(found), 0, 0)
    records = b"".join(
        b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 5, 4) + socket.inet_aton(address)
        for address in found
    )
    return header + query[12:] + records


def test_reads_the_good_config() -> None:
    assert parse_config((TEMPLATES / "config" / "shop.conf").read_text()) == {
        "port": ("", 8000),
        "dns": ("dns", 5300),
        "database": ("db.lab.test", 5432),
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# fine\nprt = 8000", "shop.conf:2: can't understand 'prt = 8000'"),
        ("port = eighty", "shop.conf:1: can't understand"),
        ("port = 8000\ndns = dns:", "shop.conf:2: can't understand"),
        ("dns = dns:5300", "shop.conf: missing database, port"),
        ("", "shop.conf: missing database, dns, port"),
    ],
)
def test_says_what_is_wrong_with_a_config(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_config(text)


def test_reads_addresses_from_a_reply() -> None:
    query = encode_query(1, "db.lab.test")
    assert addresses(_reply(query, "10.89.53.42", "10.89.53.44")) == ["10.89.53.42", "10.89.53.44"]
    assert addresses(_reply(query)) == []
    assert addresses(_reply(query, "10.89.53.42", rcode=2)) == []
    whole = _reply(query, "10.89.53.42")
    assert all(addresses(whole[:length]) == [] for length in range(len(whole)))


@pytest.fixture
def dns() -> Iterator[Callable[[Callable[[bytes], bytes]], tuple[str, int]]]:
    """Starts DNS servers that answer one question each."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(5)
        threads = []

        def start(answer: Callable[[bytes], bytes]) -> tuple[str, int]:
            def serve() -> None:
                query, sender = sock.recvfrom(4096)
                sock.sendto(answer(query), sender)

            threads.append(threading.Thread(target=serve))
            threads[-1].start()
            return sock.getsockname()

        yield start
        for thread in threads:
            thread.join()


def test_looks_a_name_up(dns: Callable[..., tuple[str, int]], monkeypatch) -> None:
    monkeypatch.delenv("LAB_NETWORK", raising=False)
    questions = []

    def answer(query: bytes) -> bytes:
        questions.append(query)
        return _reply(query, "10.89.53.42")

    assert look_up("db.lab.test", dns(answer)) == "10.89.53.42"
    assert questions == [encode_query(1, "db.lab.test")]


@pytest.mark.parametrize(
    ("given", "used"), [("10.89.53.42", "10.89.54.42"), ("192.0.2.7", "192.0.2.7")]
)
def test_a_copy_talks_to_the_copies(
    dns: Callable[..., tuple[str, int]], monkeypatch, given: str, used: str
) -> None:
    monkeypatch.setenv("LAB_NETWORK", "10.89.54.")
    assert look_up("db.lab.test", dns(lambda query: _reply(query, given))) == used


@pytest.mark.parametrize("rcode", [0, 2, 3])
def test_a_name_without_an_address_is_an_error(
    dns: Callable[..., tuple[str, int]], rcode: int
) -> None:
    with pytest.raises(ShopError, match=r"no address for db\.lab\.test"):
        look_up("db.lab.test", dns(lambda query: _reply(query, rcode=rcode)))


def test_silent_dns_is_an_error() -> None:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as silent:
        silent.bind(("127.0.0.1", 0))
        with pytest.raises(ShopError, match="doesn't answer"):
            look_up("db.lab.test", silent.getsockname())


@pytest.fixture
def page(tmp_path: Path, monkeypatch) -> Iterator[Callable[[], tuple[int, str]]]:
    """Fetches the shop's page, with working stand-ins for DNS and the database."""
    monkeypatch.setattr(shop, "look_up", lambda name, server: f"address of {name}")
    monkeypatch.setattr(shop, "count_orders", lambda host, port: ("100", "5050"))
    text = tmp_path / "page.txt"
    text.write_text((TEMPLATES / "data" / "page.txt").read_text())
    settings = parse_config((TEMPLATES / "config" / "shop.conf").read_text())
    handler = type("Shop", (_Shop,), {"settings": settings, "page": text})
    http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    def fetch() -> tuple[int, str]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{http.server_port}/orders") as answer:
                return answer.status, answer.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    yield fetch
    http.shutdown()
    http.server_close()


def test_shows_the_orders(page: Callable[[], tuple[int, str]], monkeypatch) -> None:
    asked = []

    def count(host: str, port: int) -> tuple[str, str]:
        asked.append((host, port))
        return "100", "5050"

    monkeypatch.setattr(shop, "count_orders", count)
    status, text = page()
    assert (status, text.strip()) == (200, "100 orders, 5050 in total")
    assert asked == [("address of db.lab.test", 5432)]


@pytest.mark.parametrize("part", ["look_up", "count_orders"])
def test_is_out_of_order_without_what_it_needs_and_recovers(
    page: Callable[[], tuple[int, str]], monkeypatch, part: str
) -> None:
    def fail(*_: object) -> None:
        raise ShopError("a secret detail")

    with monkeypatch.context() as broken:
        broken.setattr(shop, part, fail)
        assert page() == (503, "The shop is out of order.\n")
    assert page()[0] == 200


@pytest.mark.parametrize("text", ["{cuont} orders", "{count orders"])
def test_is_out_of_order_with_a_damaged_page(
    page: Callable[[], tuple[int, str]], tmp_path: Path, text: str
) -> None:
    (tmp_path / "page.txt").write_text(text)
    assert page() == (503, "The shop is out of order.\n")
