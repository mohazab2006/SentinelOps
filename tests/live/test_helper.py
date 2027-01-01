"""The helper on real processes. Needs Linux process groups, so it is skipped on Windows."""

import io
import json
import os
import signal
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from sentinelops.live.edits import Edit
from sentinelops.live.helper import Server, _Api
from sentinelops.live.kinds import Fix, Kind
from sentinelops.live.rpc import RemoteError, call

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the helper runs on Linux")


def _wait_for(condition: Callable[[], bool], seconds: float = 15.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Server]]:
    started: list[Server] = []

    def make(name: str = "one", command: str = "sleep 60 & sleep 60", kind: str = "web") -> Server:
        template = tmp_path / "template"
        for folder in ("config", "data"):
            (template / folder).mkdir(parents=True, exist_ok=True)
            (template / folder / "file").write_text(f"good {folder}")
        server = Server(
            Kind(kind, "a test server", ("sh", "-c", command)), template, tmp_path / name
        )
        started.append(server)
        server.relaunch()
        return server

    yield make
    for server in started:
        server.close()


def _file(server: Server, folder: str) -> Path:
    return server.root / "live" / folder / "file"


def test_a_crash_is_seen_and_not_repaired(start: Callable[..., Server]) -> None:
    server = start()
    assert server.state()["running"] is True
    os.killpg(server.pid, signal.SIGKILL)
    _wait_for(lambda: server.pid is None)
    time.sleep(0.3)
    state = server.state()
    assert (state["running"], state["exit_code"], state["starts"]) == (False, -9, 1)


def test_a_restart_also_ends_hung_children(start: Callable[..., Server]) -> None:
    server = start()
    group = server.pid
    os.killpg(group, signal.SIGSTOP)
    server.fix(Fix.RESTART)
    assert server.pid not in (None, group)
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)


@pytest.mark.parametrize(
    ("fix", "folder", "other"),
    [(Fix.RESTORE_CONFIG, "config", "data"), (Fix.RESTORE_DATA, "data", "config")],
)
def test_restores_only_what_it_says_and_can_undo_it(
    start: Callable[..., Server], fix: Fix, folder: str, other: str
) -> None:
    server = start()
    _file(server, "config").write_text("edited config")
    _file(server, "data").write_text("edited data")
    server.fix(fix)
    assert _file(server, folder).read_text() == f"good {folder}"
    assert _file(server, other).read_text() == f"edited {other}"
    server.undo()
    assert _file(server, folder).read_text() == f"edited {folder}"
    assert server.state()["running"] is True
    with pytest.raises(RemoteError, match="nothing to undo"):
        server.undo()


def test_edits_one_line_and_can_undo_it(start: Callable[..., Server]) -> None:
    server = start()
    path = server.root / "live" / "config" / "nginx.conf"
    path.write_text("daemon off;\nlisten 1;\n")
    server.fix(Fix.EDIT_CONFIG, edit=Edit("nginx.conf", 2, "listen 1;", "listen 8080;"))
    assert path.read_text() == "daemon off;\nlisten 8080;\n"
    server.undo()
    assert path.read_text() == "daemon off;\nlisten 1;\n"


@pytest.mark.parametrize(
    "edit",
    [
        None,
        Edit("nginx.conf", 1, "listen 2;", "listen 8080;"),
        Edit("nginx.conf", 1, "listen 1;", "root /etc;"),
        Edit("file", 1, "good config", "x"),
    ],
)
def test_a_refused_edit_touches_nothing(start: Callable[..., Server], edit: Edit | None) -> None:
    server = start()
    path = server.root / "live" / "config" / "nginx.conf"
    path.write_text("listen 1;")
    with pytest.raises(ValueError, match=r"edit|allowed"):
        server.fix(Fix.EDIT_CONFIG, edit=edit)
    assert path.read_text() == "listen 1;"
    assert server.state()["starts"] == 1


def test_a_restart_has_nothing_to_undo(start: Callable[..., Server]) -> None:
    server = start()
    server.fix(Fix.RESTORE_CONFIG)
    server.fix(Fix.RESTART)
    with pytest.raises(RemoteError, match="nothing to undo"):
        server.undo()


def test_refuses_a_fix_when_the_server_has_changed(start: Callable[..., Server]) -> None:
    server = start()
    seen = server.state()["fingerprint"]
    assert server.state()["fingerprint"] == seen
    _file(server, "config").write_text("edited meanwhile")
    with pytest.raises(RemoteError, match="changed"):
        server.fix(Fix.RESTORE_CONFIG, seen)
    assert _file(server, "config").read_text() == "edited meanwhile"
    server.fix(Fix.RESTORE_CONFIG, server.state()["fingerprint"])
    assert _file(server, "config").read_text() == "good config"


def test_a_copy_has_the_same_files_and_is_down_if_the_server_was(
    start: Callable[..., Server],
) -> None:
    server, spare = start(), start("two")
    _file(server, "config").write_text("edited config")
    spare.load(server.snapshot())
    assert _file(spare, "config").read_text() == "edited config"
    assert spare.state()["running"] is True

    os.killpg(server.pid, signal.SIGKILL)
    _wait_for(lambda: server.pid is None)
    spare.load(server.snapshot())
    assert spare.state()["running"] is False
    spare.fix(Fix.RESTORE_CONFIG)
    assert _file(spare, "config").read_text() == "good config"
    assert _file(server, "config").read_text() == "edited config"


def test_refuses_copies_it_should_not_load(start: Callable[..., Server], tmp_path: Path) -> None:
    web, database = start(), start("two", kind="db2")
    with pytest.raises(RemoteError, match="not web"):
        database.load(web.snapshot())

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("../../escaped")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(tarfile.FilterError):
        web.load(buffer.getvalue())
    assert not (tmp_path / "escaped").exists()
    assert web.state()["running"] is True


def test_only_the_act_key_changes_a_server_and_only_spares_load(
    start: Callable[..., Server],
) -> None:
    server = start()
    keys = {"read_keys": ("r" * 32, "a" * 32), "act_key": "a" * 32, "spare": False}
    api = type("Api", (_Api,), {"server_state": server, **keys})
    http = ThreadingHTTPServer(("127.0.0.1", 0), api)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        assert json.loads(call(f"{url}/state", "r" * 32))["running"] is True
        for path, key, status in (
            ("fix", "r" * 32, 403),
            ("undo", "r" * 32, 403),
            ("state", "x" * 32, 403),
            ("load", "a" * 32, 404),
        ):
            body = None if path == "state" else b'{"fix": "restart"}'
            with pytest.raises(RemoteError) as refused:
                call(f"{url}/{path}", key, body)
            assert refused.value.status == status
        assert server.state()["starts"] == 1
        call(f"{url}/fix", "a" * 32, b'{"fix": "restart"}')
        assert server.state()["starts"] == 2
        with pytest.raises(RemoteError) as refused:
            call(f"{url}/fix", "a" * 32, b'{"fix": "sh -c evil"}')
        assert refused.value.status == 400
    finally:
        http.shutdown()
        http.server_close()
