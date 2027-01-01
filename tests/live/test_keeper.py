import sys
import threading
import time
from pathlib import Path

from sentinelops.live.keeper import keep


def _wait_for(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _start(command: list[str], pid_file: Path) -> tuple[threading.Thread, threading.Event, list]:
    stop, result = threading.Event(), []
    thread = threading.Thread(target=lambda: result.append(keep(command, pid_file, stop)))
    thread.start()
    return thread, stop, result


def test_outlives_a_crashed_process_and_does_not_restart_it(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    code = f"open({str(runs)!r}, 'a').write('x'); raise SystemExit(3)"
    thread, stop, result = _start([sys.executable, "-c", code], tmp_path / "pid")
    try:
        _wait_for(lambda: runs.exists() and not (tmp_path / "pid").exists())
        time.sleep(0.5)
        assert thread.is_alive()
        assert runs.read_text() == "x"
    finally:
        stop.set()
        thread.join(20)
    assert result == [3]


def test_stop_ends_a_running_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    thread, stop, result = _start(command, pid_file)
    try:
        _wait_for(lambda: pid_file.exists() and pid_file.read_text().isdigit())
    finally:
        stop.set()
        thread.join(20)
    assert not thread.is_alive()
    assert result == [None]
    assert not pid_file.exists()
