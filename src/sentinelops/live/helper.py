"""The helper that runs beside each server and carries out a few fixed commands.

It is the only way to change a server from outside, and it knows a few fixes
(:class:`~sentinelops.live.kinds.Fix`), not a shell. It starts the server and
stays up when the server dies, as a real host does. It never repairs anything by
itself.

Over HTTP it offers:

* ``GET /state`` and ``GET /snapshot`` (read key or act key),
* ``POST /fix`` and ``POST /undo`` (act key),
* ``POST /load`` (act key), only on a spare server: become a copy of another.

Only the guard holds the act key of the real servers.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path

from sentinelops.live.edits import Edit
from sentinelops.live.kinds import KINDS, ROOT, Fix, Kind
from sentinelops.live.rpc import Handler, RemoteError, read_key

PORT = 9000
RUN = Path("/run/lab")
MAX_SNAPSHOT = 64 * 1024 * 1024
LOG_LINES = 40


class Server:
    """One server process and its files.

    Args:
        kind: What kind of server it is.
        template: Folder with the ``config`` and ``data`` it starts life with.
        root: Folder to keep ``live``, ``good`` and ``undo`` in.
    """

    def __init__(self, kind: Kind, template: Path, root: Path = ROOT) -> None:
        """Copy the template into place; call :meth:`relaunch` to start the process."""
        self.kind = kind
        self.root = root
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._starts = 0
        self._log: deque[str] = deque(maxlen=LOG_LINES)
        self._undo: Fix | None = None
        self._good_since = time.time()
        for copy in ("good", "live"):
            _replace(template, root / copy)
        self._tidy()

    # ------------------------------------------------------------------ the process

    def relaunch(self) -> None:
        """Stop the process if it runs, then start it."""
        with self._lock:
            self._stop()
            self._starts += 1
            # Its own session, so that its children can be stopped with it.
            self._process = subprocess.Popen(
                self.kind.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            threading.Thread(target=self._read_log, args=(self._process,), daemon=True).start()

    def _read_log(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            self._log.append(line.rstrip())
            print(line, end="", flush=True)

    @property
    def pid(self) -> int | None:
        """Process id of the running server, or ``None``."""
        process = self._process
        return None if process is None or process.poll() is not None else process.pid

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            process.send_signal(self.kind.stop_signal)
            with contextlib.suppress(subprocess.TimeoutExpired):  # hung: killed just below
                process.wait(timeout=5)
        with contextlib.suppress(ProcessLookupError):  # children may outlive their parent
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        for _ in range(50):
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        self._tidy()

    def _tidy(self) -> None:
        """Remove what a killed process left behind. Only call while it isn't running."""
        data = self.root / "live" / "data"
        data.chmod(0o700)  # PostgreSQL refuses to start on a folder others can open
        for name in self.kind.leftovers:
            (data / name).unlink(missing_ok=True)

    # ------------------------------------------------------------------ what it looks like

    def state(self) -> dict[str, object]:
        """What the server looks like now.

        ``fingerprint`` changes whenever its config, its fixed data or its
        process does, so a fix rehearsed on a copy can be refused if the server
        is no longer what was copied.
        """
        with self._lock:
            process = self._process
            code = None if process is None else process.poll()
            running = process is not None and code is None
            digest = hashlib.sha256(f"{running} {self._starts}".encode())
            folders = ["config", "data"] if self.kind.data_is_fixed else ["config"]
            for folder in folders:
                for path in sorted((self.root / "live" / folder).rglob("*")):
                    if path.is_file():
                        digest.update(str(path.relative_to(self.root)).encode() + b"\0")
                        digest.update(hashlib.sha256(path.read_bytes()).digest())
            return {
                "kind": self.kind.name,
                "running": running,
                "exit_code": code,
                "starts": self._starts,
                "good_since": self._good_since,
                "fingerprint": digest.hexdigest(),
                "log": list(self._log),
            }

    def snapshot(self) -> bytes:
        """Everything needed to make a copy of this server, as a compressed tar file.

        Raises:
            RemoteError: If a running database can't be copied safely.
        """
        with self._lock, tempfile.TemporaryDirectory(dir=self.root) as scratch:
            state = self.state()
            data = self.root / "live" / "data"
            if state["running"] and not self.kind.data_is_fixed:
                data = Path(scratch) / "data"
                _copy_running_database(self.root / "live" / "data", data)
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as tar:
                tar.add(data, "live/data", filter=self._without_leftovers)
                tar.add(self.root / "live" / "config", "live/config")
                tar.add(self.root / "good", "good")
                about = json.dumps(state).encode()
                info = tarfile.TarInfo("state.json")
                info.size = len(about)
                tar.addfile(info, io.BytesIO(about))
            return buffer.getvalue()

    def _without_leftovers(self, info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if Path(info.name).name in self.kind.leftovers else info

    def load(self, snapshot: bytes) -> None:
        """Become a copy of the server ``snapshot`` was taken from.

        Raises:
            RemoteError: If it is a snapshot of another kind of server.
        """
        with self._lock, tempfile.TemporaryDirectory(dir=self.root) as scratch:
            with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as tar:
                tar.extractall(scratch, filter="data")
            state = json.loads((Path(scratch) / "state.json").read_text())
            if state["kind"] != self.kind.name:
                raise RemoteError(409, f"this is a {self.kind.name} server, not {state['kind']}")
            self._stop()
            self._undo = None
            self._good_since = state["good_since"]
            for copy in ("good", "live"):
                shutil.rmtree(self.root / copy, ignore_errors=True)
                shutil.move(Path(scratch) / copy, self.root / copy)
            self._tidy()
            if state["running"]:
                self.relaunch()

    # ------------------------------------------------------------------ fixes

    def fix(self, fix: Fix, fingerprint: str | None = None, edit: Edit | None = None) -> None:
        """Carry out ``fix``.

        Args:
            fix: What to do.
            fingerprint: If given, the state the server must still be in.
            edit: The change, for :attr:`~sentinelops.live.kinds.Fix.EDIT_CONFIG` only.

        Raises:
            RemoteError: If the server has changed since ``fingerprint``.
            ValueError: If the edit is missing, not allowed or doesn't fit the file.
        """
        if (fix is Fix.EDIT_CONFIG) != (edit is not None):
            raise ValueError("an edit goes with edit_config, and only with it")
        with self._lock:
            if fingerprint is not None and fingerprint != self.state()["fingerprint"]:
                raise RemoteError(409, "the server has changed since this fix was rehearsed")
            edited = None
            if edit is not None:
                edit.check(self.kind.name)
                path = self.root / "live" / "config" / edit.file
                edited = edit.apply(path.read_text())  # refused before anything is touched
            self._stop()
            self._undo = None
            shutil.rmtree(self.root / "undo", ignore_errors=True)
            if edited is not None:
                _replace(self.root / "live" / "config", self.root / "undo")
                path.write_text(edited)
                self._undo = fix
            elif fix is not Fix.RESTART:
                folder = _folder(fix)
                shutil.move(self.root / "live" / folder, self.root / "undo")
                _replace(self.root / "good" / folder, self.root / "live" / folder)
                self._undo = fix
                self._tidy()
            self.relaunch()

    def undo(self) -> None:
        """Put back the files the last fix replaced, and restart.

        Raises:
            RemoteError: If there is nothing to undo.
        """
        with self._lock:
            if self._undo is None:
                raise RemoteError(409, "the last fix changed no files, so there is nothing to undo")
            self._stop()
            target = self.root / "live" / _folder(self._undo)
            shutil.rmtree(target)
            shutil.move(self.root / "undo", target)
            self._undo = None
            self._tidy()
            self.relaunch()

    def close(self) -> None:
        """Stop the process for good."""
        with self._lock:
            self._stop()


def _folder(fix: Fix) -> str:
    return "data" if fix is Fix.RESTORE_DATA else "config"


def _replace(source: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target)


def _copy_running_database(source: Path, target: Path) -> None:
    """Copy a running PostgreSQL. Copying its files directly could give a broken copy."""
    try:  # its port may be exactly what is wrong, so ask the server which one it uses
        port = (source / "postmaster.pid").read_text().splitlines()[3]
    except (OSError, IndexError) as error:
        raise RemoteError(503, "the running database doesn't say which port it uses") from error
    command = ["pg_basebackup", "-h", "/tmp", "-p", port, "-D", str(target)]
    command += ["-X", "stream", "-c", "fast"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        raise RemoteError(503, "copying the running database took too long") from error
    if done.returncode != 0:
        raise RemoteError(503, f"can't copy the running database: {done.stderr.strip()}")


class _Api(Handler):
    server_state: Server
    read_keys: tuple[str, ...]
    act_key: str
    spare: bool

    max_body = MAX_SNAPSHOT

    def route(self, method: str, path: str, body: bytes) -> bytes:
        reading = method == "GET"
        self.require(*(self.read_keys if reading else (self.act_key,)))
        match method, path:
            case "GET", "/state":
                return json.dumps(self.server_state.state()).encode()
            case "GET", "/snapshot":
                return self.server_state.snapshot()
            case "POST", "/fix":
                wanted = json.loads(body)
                edit = wanted.get("edit")
                self.server_state.fix(
                    Fix(wanted["fix"]),
                    wanted.get("fingerprint"),
                    None if edit is None else Edit.parse(edit),
                )
            case "POST", "/undo":
                self.server_state.undo()
            case "POST", "/load" if self.spare:
                self.server_state.load(body)
            case _:
                raise RemoteError(404, "no such command")
        return b"{}"


def main() -> None:
    """Run a server and its helper until the container is stopped."""
    parser = argparse.ArgumentParser(description="Run one server of the lab and its helper.")
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--spare", action="store_true", help="a server to rehearse fixes on")
    args = parser.parse_args()
    server = Server(KINDS[args.kind], Path("/opt/template") / args.kind)
    server.relaunch()

    act_key = read_key("twin" if args.spare else "act")
    api = type(
        "Api",
        (_Api,),
        {
            "server_state": server,
            "act_key": act_key,
            "read_keys": (read_key("read"), act_key),
            "spare": args.spare,
        },
    )
    http = ThreadingHTTPServer(("0.0.0.0", PORT), api)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    stop = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.set())
    # The lab's fault injector uses this, as an admin would restart a server after a change.
    signal.signal(
        signal.SIGUSR1, lambda *_: threading.Thread(target=server.relaunch, daemon=True).start()
    )
    (RUN / "helper.pid").write_text(str(os.getpid()))
    while not stop.wait(0.2):
        pid = server.pid
        (RUN / "server.pid").write_text("" if pid is None else str(pid))
    server.close()


if __name__ == "__main__":
    main()
