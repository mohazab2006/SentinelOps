"""Run the rules baseline on the real lab in watch-only mode.

Every second the rules see the lab's metrics, and whatever they would do is
printed as a line of JSON. Nothing is ever done: this program has no way to
change a server. It shows how the rules behave on real metrics before anything
is allowed to act on them.

When the metrics are missing or out of date the rules are not asked, and
``blind`` is printed instead.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable

from sentinelops.baselines.rules_agent import SILENT_SERVED_QPS, WARMUP_TICKS, RuleBasedAgent
from sentinelops.live.observe import BlindError, Prometheus, lab_topology, observe
from sentinelops.sim.actions import Action, ActionKind, ActionStatus, ActionUpdate
from sentinelops.sim.telemetry import Observation
from sentinelops.sim.topology import ServerId

STATUS_TICKS = 10
"""Ticks between two ``status`` lines."""


class Watcher:
    """Asks the rules what they would do and reports it, without doing it.

    A proposed restart stays open until its server answers queries again, which
    the rules are then told counts as done. That way one crash gives one
    proposal, and a later crash gives a new one. Any other proposal is reported
    back as blocked.

    Args:
        prometheus: Where the lab's metrics come from.
        report: Called with each event.
        warmup: Seconds the rules spend measuring normal traffic before they
            propose anything; at most :data:`WARMUP_TICKS`.

    Raises:
        ValueError: If ``warmup`` is out of range.
    """

    def __init__(
        self,
        prometheus: Prometheus,
        report: Callable[[dict[str, object]], None],
        warmup: int = WARMUP_TICKS,
    ) -> None:
        """Prepare the rules; call :meth:`step` once a second."""
        if not 1 <= warmup <= WARMUP_TICKS:
            raise ValueError(f"warmup must be between 1 and {WARMUP_TICKS}, got {warmup}")
        self._prometheus = prometheus
        self._report = report
        self._agent = RuleBasedAgent()
        self._agent.reset(lab_topology())
        self._tick = WARMUP_TICKS - warmup
        self._open: dict[int, Action] = {}
        self._updates: list[ActionUpdate] = []
        self._next_id = 0
        self._blind = False

    def step(self) -> None:
        """Read the lab once and report what the rules would do."""
        try:
            obs = observe(self._prometheus, self._tick)
        except BlindError as error:
            if not self._blind:
                self._report({"event": "blind", "reason": str(error)})
            self._blind = True
            return
        if self._blind:
            self._report({"event": "seeing"})
            self._blind = False

        self._close_answering(obs)
        updates, self._updates = tuple(self._updates), []
        obs = Observation(obs.tick, obs.sites, obs.servers, updates)
        for action in self._agent.act(obs):
            self._propose(action)
        if self._tick % STATUS_TICKS == 0:
            self._report(self._status(obs))
        self._tick += 1

    def _propose(self, action: Action) -> None:
        self._report({"event": "proposal", "action": action.kind.value, "target": action.target})
        if action.kind == ActionKind.RESTART:
            self._open[self._next_id] = action
        else:
            self._updates.append(
                ActionUpdate(self._next_id, action, ActionStatus.BLOCKED, self._tick + 1)
            )
        self._next_id += 1

    def _close_answering(self, obs: Observation) -> None:
        for number, action in list(self._open.items()):
            served = obs.servers[ServerId(action.target)].served_qps
            if served is not None and served >= SILENT_SERVED_QPS:
                del self._open[number]
                self._updates.append(
                    ActionUpdate(number, action, ActionStatus.SUCCEEDED, self._tick)
                )
                self._report({"event": "answering_again", "target": action.target})

    def _status(self, obs: Observation) -> dict[str, object]:
        site = next(iter(obs.sites.values()))
        return {
            "event": "status",
            "warming_up": self._tick < WARMUP_TICKS,
            "qps": _rounded(site.qps),
            "failed_qps": _rounded(site.failed_replies),
            "served_qps": {name: _rounded(s.served_qps) for name, s in obs.servers.items()},
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


def _print(event: dict[str, object]) -> None:
    print(json.dumps({"unix_time": round(time.time(), 3), **event}), flush=True)


def main() -> None:
    """Watch the lab until stopped."""
    parser = argparse.ArgumentParser(description="Report what the rules would do on the lab.")
    parser.add_argument("prometheus", help="address, e.g. http://10.89.53.30:9090")
    parser.add_argument("--warmup", type=int, default=WARMUP_TICKS, help="seconds")
    args = parser.parse_args()
    watcher = Watcher(Prometheus(args.prometheus), _print, args.warmup)
    due = time.monotonic()
    while True:
        watcher.step()
        # Skip seconds that were missed instead of rushing through them.
        now = time.monotonic()
        due = max(due + 1.0, now)
        time.sleep(due - now)


if __name__ == "__main__":
    main()
