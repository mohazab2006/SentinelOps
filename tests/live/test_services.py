import importlib.util
import re
import threading
import tomllib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sentinelops.live.checks import CHECKS, Check, problem
from sentinelops.live.kinds import KINDS
from sentinelops.live.services import load_services, parse_services

LIVE = Path(__file__).parents[2] / "live"
VALID = (LIVE / "services.toml").read_text()


def test_the_lab_file_matches_the_lab() -> None:
    services = load_services(LIVE / "services.toml")
    compose = (LIVE / "compose.yaml").read_text()
    for service in services.values():
        for name, address in (
            (service.name, service.host),
            (f"{service.kind}-twin", service.twin),
        ):
            found = re.search(rf"^  {name}:\n((?:    .*\n|\n)+)", compose, re.MULTILINE)
            assert found, name
            assert re.search(rf"ipv4_address: {re.escape(address)}(?!\d)", found[1]), name
    assert {service.kind for service in services.values()} == set(KINDS) == set(CHECKS)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('twin = "10.89.54.42"', 'twin = "10.89.53.42"', "spare"),
        (
            'checks = [{ ask = "/orders", expect = "100 orders, 5050 in total" }]',
            "checks = []",
            "check",
        ),
        ('host = "10.89.53.42" }', 'host = "10.89.53.42", needs = ["web-1"] }', "circle"),
        ('host = "10.89.53.42" }', 'host = "10.89.53.42", needs = ["db-1"] }', "circle"),
        ('host = "10.89.53.42" }', 'host = "10.89.53.42", needs = ["mail"] }', "file: mail"),
        # a server and what it needs can't be rehearsed on one spare, however far apart they are
        (
            'host = "10.89.53.12" }',
            'host = "10.89.53.12", needs = ["dns-1"] }',
            "spare server each",
        ),
        ('needs = ["app-1"]', 'needs = ["app-1", "dns-2"]', "spare server each"),
    ],
)
def test_refuses_a_dangerous_file(old: str, new: str, message: str) -> None:
    assert old in VALID
    with pytest.raises(ValueError, match=message):
        parse_services(VALID.replace(old, new))
    with pytest.raises(tomllib.TOMLDecodeError):
        parse_services(VALID + "[")


def test_needs_are_followed_to_the_end_with_the_needed_first() -> None:
    services = parse_services(VALID)
    assert set(services["app-1"].needs) == {"dns-1", "db-1"}
    assert set(services["web-1"].needs) == {"dns-1", "db-1", "app-1"}
    assert services["web-1"].needs[-1] == "app-1"
    assert services["dns-2"].needs == ()
    order = list(services)
    for name, service in services.items():
        assert set(service.needs) <= set(order[: order.index(name)])


def test_the_needs_can_be_ignored_for_a_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_IGNORE_NEEDS", "1")
    services = load_services(LIVE / "services.toml")
    assert all(service.needs == () for service in services.values())
    monkeypatch.delenv("LAB_IGNORE_NEEDS")
    known = load_services(LIVE / "services.toml")
    assert services.keys() == known.keys()
    assert services["web-1"].checks == known["web-1"].checks


@pytest.fixture
def website() -> Iterator[int]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200 if self.path == "/" else 404)
            self.end_headers()
            self.wfile.write(b"it works")

        def log_message(self, *args: object) -> None: ...

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        yield http.server_port
    finally:
        http.shutdown()
        http.server_close()


def test_web_checks_judge_the_answer(website: int) -> None:
    def ask(path: str, expect: str) -> str | None:
        return problem("web", "127.0.0.1", website, (Check("/", "it works"), Check(path, expect)))

    assert ask("/", "works") is None
    assert ask("/", "something else") == "wrong page for /"
    assert ask("/gone", "works") == "status 404 for /gone"


def test_nothing_listening_is_a_problem() -> None:
    assert problem("web", "127.0.0.1", 9, (Check("/", "x"),)) is not None


def test_setup_keeps_existing_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("lab_setup", LIVE / "setup.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    monkeypatch.setattr(setup, "FOLDER", tmp_path / "secrets")
    setup.main()
    keys = {path.name: path.read_text() for path in (tmp_path / "secrets").iterdir()}
    assert set(keys) == {"read", "act", "twin", "propose", "operator"}
    assert len(set(keys.values())) == 5
    assert all(len(key) == 64 for key in keys.values())
    setup.main()
    assert keys == {path.name: path.read_text() for path in (tmp_path / "secrets").iterdir()}
