import sys

import pytest

from sentinelops.live import watch
from sentinelops.live.observe import BlindError, Prometheus
from sentinelops.live.watch import Watcher


class Lab(Prometheus):
    """Metrics of a lab whose state the test sets."""

    def __init__(self) -> None:
        super().__init__("http://unused")
        self.down: set[str] = set()
        self.reachable = True

    def query(self, expression: str) -> dict[str, float]:
        if not self.reachable:
            raise BlindError("unreachable")
        names = ("dns-1", "dns-2", "dns-3")
        if "server_responses" in expression:
            return {name: 0.0 if name in self.down else 20.0 for name in names}
        if "memory" in expression:
            return dict.fromkeys(names, 0.3)
        if "cpu" in expression:
            return dict.fromkeys(names, 0.1)
        if any(word in expression for word in ("timeouts", "servfail", "no_policy")):
            return {"": 0.0}
        return {"": 1.0 if "up{" in expression else 60.0}


def _watch(lab: Lab) -> tuple[Watcher, list[dict[str, object]]]:
    events: list[dict[str, object]] = []
    return Watcher(lab, events.append, warmup=15), events


def _steps(watcher: Watcher, count: int) -> None:
    for _ in range(count):
        watcher.step()


def _without_status(events: list[dict[str, object]]) -> list[dict[str, object]]:
    return [event for event in events if event["event"] != "status"]


RESTART = {"event": "proposal", "action": "restart", "target": "dns-1"}
ANSWERING = {"event": "answering_again", "target": "dns-1"}


def test_a_healthy_lab_gets_no_proposal() -> None:
    watcher, events = _watch(Lab())
    _steps(watcher, 100)
    assert _without_status(events) == []
    assert events[0]["warming_up"] is True
    assert events[-1]["served_qps"] == {"dns-1": 20.0, "dns-2": 20.0, "dns-3": 20.0}


def test_each_crash_gets_one_proposal() -> None:
    lab = Lab()
    watcher, events = _watch(lab)
    _steps(watcher, 20)
    for _ in range(4):  # more crashes than the rules would restart a server that stays broken
        lab.down = {"dns-1"}
        _steps(watcher, 60)
        lab.down = set()
        _steps(watcher, 30)
    assert _without_status(events) == [RESTART, ANSWERING] * 4


def test_decides_nothing_while_blind() -> None:
    lab = Lab()
    watcher, events = _watch(lab)
    _steps(watcher, 20)
    lab.down, lab.reachable = {"dns-1"}, False
    _steps(watcher, 60)
    assert _without_status(events) == [{"event": "blind", "reason": "unreachable"}]
    lab.reachable = True
    _steps(watcher, 40)
    assert _without_status(events)[1:] == [{"event": "seeing"}, RESTART]


def test_warmup_must_be_in_range() -> None:
    for warmup in (0, 121):
        with pytest.raises(ValueError, match="warmup"):
            Watcher(Lab(), lambda event: None, warmup)


def test_slow_metrics_do_not_end_the_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    class SlowTime:
        now = 0.0

        def monotonic(self) -> float:
            self.now += 3.0  # every look takes longer than the second it has
            return self.now

        def sleep(self, seconds: float) -> None:
            slept.append(seconds)
            if len(slept) == 3:
                raise KeyboardInterrupt

    monkeypatch.setattr(watch, "time", SlowTime())
    monkeypatch.setattr(watch.Watcher, "step", lambda self: None)
    monkeypatch.setattr(sys, "argv", ["watch", "http://unused"])
    with pytest.raises(KeyboardInterrupt):
        watch.main()
    assert slept == [0.0, 0.0, 0.0]
