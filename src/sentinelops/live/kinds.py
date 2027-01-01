"""The plug-ins: what SentinelOps has to know about each kind of server.

A kind says how to run a server and which files make up its config and its
data. Everything else (spotting a failure, copying the server, rehearsing
fixes, asking, applying, undoing) is the same for every kind, so supporting a
new one means adding an entry to :data:`KINDS` and a check in
:mod:`sentinelops.live.checks`.

Every server keeps two folders, ``live`` (what it runs on) and ``good`` (a copy
known to work), each with ``config`` and ``data`` inside.
"""

from __future__ import annotations

import signal
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

ROOT = Path("/srv")
"""Where a server keeps its ``live`` and ``good`` folders."""


class Fix(StrEnum):
    """The fixes that exist, from least to most drastic. Nothing else can be asked for."""

    RESTART = "restart"
    """Start the process again. Changes no file."""

    RESTORE_CONFIG = "restore_config"
    """Put back the good config and restart. Can be undone."""

    RESTORE_DATA = "restore_data"
    """Put back the good data and restart. Newer data is lost unless this is undone."""


@dataclass(frozen=True, slots=True)
class Kind:
    """One kind of server.

    Attributes:
        name: Short name, used in the services file.
        command: How to run it in the foreground.
        stop_signal: What asks it to stop at once but cleanly.
        data_is_fixed: Whether its data only changes when someone changes it.
            A database rewrites its files all the time, so a change there says
            nothing.
        leftovers: Files in ``data`` that a killed process leaves behind and that
            must not exist when it starts.
    """

    name: str
    command: tuple[str, ...]
    stop_signal: signal.Signals = signal.SIGTERM
    data_is_fixed: bool = True
    leftovers: tuple[str, ...] = ()


KINDS: Mapping[str, Kind] = MappingProxyType(
    {
        kind.name: kind
        for kind in (
            Kind("dns", ("coredns", "-conf", f"{ROOT}/live/config/Corefile")),
            Kind("web", ("nginx", "-e", "stderr", "-c", f"{ROOT}/live/config/nginx.conf")),
            Kind(
                "db",
                (
                    "postgres",
                    "-D",
                    f"{ROOT}/live/data",
                    "-c",
                    f"config_file={ROOT}/live/config/postgresql.conf",
                ),
                stop_signal=signal.SIGINT,
                data_is_fixed=False,
                leftovers=("postmaster.pid",),
            ),
        )
    }
)
