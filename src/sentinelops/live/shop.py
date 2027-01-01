"""The lab's shop backend: a small server that is useless without two others.

For every request it looks its database up in DNS and counts the orders there.
It keeps nothing between requests, so it works again as soon as both do.
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sentinelops.live.traffic import addresses, encode_query

LAB_NETWORK = "10.89.53."


class ShopError(Exception):
    """Something the shop needs doesn't work."""


def parse_config(text: str) -> dict[str, tuple[str, int]]:
    """Read the config: where to listen, and where DNS and the database are.

    Raises:
        ValueError: If a line makes no sense or a setting is missing.
    """
    settings = {}
    for number, line in enumerate(text.splitlines(), 1):
        code = line.split("#")[0].strip()
        if not code:
            continue
        if not (found := re.fullmatch(r"(port|dns|database)\s*=\s*(?:([\w.-]+):)?(\d{1,5})", code)):
            raise ValueError(f"shop.conf:{number}: can't understand {code!r}")
        settings[found[1]] = (found[2] or "", int(found[3]))
    if missing := {"port", "dns", "database"} - set(settings):
        raise ValueError(f"shop.conf: missing {', '.join(sorted(missing))}")
    return settings


def look_up(name: str, server: tuple[str, int]) -> str:
    """Ask the DNS ``server`` for the address of ``name``.

    Raises:
        ShopError: If it gives none.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.5)
            sock.connect(server)
            sock.send(encode_query(1, name))
            found = addresses(sock.recv(4096))
    except OSError as error:
        raise ShopError(f"DNS at {server[0]}:{server[1]} doesn't answer: {error}") from error
    if not found:
        raise ShopError(f"DNS knows no address for {name}")
    # A spare server is on another network, where the same machines have other addresses.
    return found[0].replace(LAB_NETWORK, os.environ.get("LAB_NETWORK", LAB_NETWORK), 1)


def count_orders(host: str, port: int) -> tuple[str, str]:
    """Return how many orders there are and what they add up to.

    Raises:
        ShopError: If the database doesn't say.
    """
    target = f"host={host} port={port} user=app dbname=app"
    query = "SELECT count(*), sum(amount) FROM orders"
    try:
        done = subprocess.run(
            ["psql", target, "--no-psqlrc", "--no-password", "-tAc", query],
            capture_output=True,
            text=True,
            timeout=1.2,
        )
    except subprocess.TimeoutExpired as error:
        raise ShopError(f"the database at {host}:{port} doesn't answer in time") from error
    if done.returncode != 0:
        raise ShopError(f"the database refused: {done.stderr.strip()}")
    count, total = done.stdout.strip().split("|")
    return count, total


class _Shop(BaseHTTPRequestHandler):
    settings: dict[str, tuple[str, int]]
    page: Path

    def do_GET(self) -> None:
        """Show the orders, or say what is wrong."""
        try:
            name, port = self.settings["database"]
            count, total = count_orders(look_up(name, self.settings["dns"]), port)
            status, text = 200, self.page.read_text().format(count=count, total=total)
        except (ShopError, LookupError, ValueError) as error:
            print(f"request failed: {type(error).__name__}: {error}", flush=True)
            status, text = 503, "The shop is out of order.\n"
        self.send_response(status)
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())

    def log_message(self, format: str, *args: object) -> None:
        """Log failures only."""


def main() -> None:
    """Serve the shop until stopped."""
    parser = argparse.ArgumentParser(description="The lab's shop backend.")
    parser.add_argument("config", type=Path)
    parser.add_argument("page", type=Path)
    args = parser.parse_args()
    try:
        settings = parse_config(args.config.read_text())
    except ValueError as error:
        sys.exit(str(error))
    handler = type("Shop", (_Shop,), {"settings": settings, "page": args.page})
    ThreadingHTTPServer(("0.0.0.0", settings["port"][1]), handler).serve_forever()


if __name__ == "__main__":
    main()
