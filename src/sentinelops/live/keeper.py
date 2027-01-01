"""Keep a DNS container running after the DNS process inside it dies.

A container normally stops with its main process, which would make a crashed
DNS process look like a server that is switched off. Running the process under
this small parent keeps the two apart, as on a real server: after a crash the
host still answers, and refuses DNS queries because nothing is listening.

The keeper never restarts the process. Repairing it is the agent's job.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path


def keep(command: Sequence[str], pid_file: Path, stop: threading.Event) -> int | None:
    """Run ``command`` once and wait for ``stop``, even if the command dies first.

    Args:
        command: Program to run, with its arguments.
        pid_file: Where the program's process id is written while it runs.
        stop: Set it to stop the program and return.

    Returns:
        The program's exit code if it ended by itself, or ``None`` if it was
        still running when ``stop`` was set.
    """
    process = subprocess.Popen(command)
    pid_file.write_text(str(process.pid))
    while not stop.wait(0.2):
        code = process.poll()
        if code is not None:
            pid_file.unlink(missing_ok=True)
            print(f"keeper: {command[0]} ended with code {code}", flush=True)
            stop.wait()
            return code
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    pid_file.unlink(missing_ok=True)
    return None


def main() -> None:
    """Run ``keeper PID_FILE COMMAND...`` until the container is stopped."""
    if len(sys.argv) < 3:
        sys.exit("usage: keeper PID_FILE COMMAND...")
    stop = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.set())
    keep(sys.argv[2:], Path(sys.argv[1]), stop)


if __name__ == "__main__":
    main()
