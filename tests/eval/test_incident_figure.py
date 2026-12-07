"""Tests for the incident figure: one scenario as each agent handled it."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from sentinelops.eval.figures import (
    _Action,
    _actions,
    _label_start,
    _lanes,
    draw_incident,
    incident_table,
)
from sentinelops.eval.incident_data import IncidentSeries, Marker
from sentinelops.sim.topology import SiteId

START, END, ONSET = 100, 400, 160


def series(
    agent: str, markers: tuple[Marker, ...], *, rate: float = 0.01, withdrawn: range = range(0)
) -> IncidentSeries:
    """A synthetic window: a fault at ONSET, a constant failure rate while it lasts."""
    ticks = tuple(range(START, END))
    return IncidentSeries(
        family="hardware",
        seed=100,
        agent=agent,
        site=SiteId("lon"),
        start=START,
        end=END,
        ticks=ticks,
        failure_rate=tuple(rate if t >= ONSET else 0.0 for t in ticks),
        site_qps=MappingProxyType({SiteId("lon"): tuple(1000.0 for _ in ticks)}),
        site_latency=tuple(20.0 for _ in ticks),
        site_announced=tuple(t not in withdrawn for t in ticks),
        markers=(Marker(ONSET, "fault_started", "hardware on lon-2 started"), *markers),
        phases=MappingProxyType({"before": 0.0, "during": rate, "after": None}),
        recovered=None,
    )


NOOP = series("noop", (), rate=0.008)
RULES = series(
    "rules",
    (
        Marker(170, "action_requested", "restart lon-2 requested"),
        Marker(200, "action", "restart lon-2: failed"),
        Marker(210, "action_requested", "withdraw lon requested"),
        Marker(215, "action", "withdraw lon: succeeded"),
        Marker(215, "action_requested", "request_repair lon-2 requested"),
    ),
    rate=0.06,
    withdrawn=range(215, 330),
)
SENTINEL = series(
    "sentinel",
    (
        Marker(177, "action_requested", "request_repair lon-2 requested"),
        Marker(390, "fault_cleared", "hardware on lon-2 cleared"),
        Marker(390, "action", "request_repair lon-2: succeeded"),
    ),
)


def test_actions_pair_each_request_with_its_end() -> None:
    assert [tuple(a) for a in _actions(RULES)] == [
        (170, 200, "restart lon-2", "failed"),
        (210, 215, "withdraw lon", "succeeded"),
        (215, None, "request_repair lon-2", "running"),  # still running at the end
    ]
    assert [tuple(a) for a in _actions(SENTINEL)] == [
        (177, 390, "request_repair lon-2", "succeeded")
    ]
    assert _actions(NOOP) == []


def test_an_action_requested_before_the_window_starts_at_the_window() -> None:
    late = series("rules", (Marker(120, "action", "restart lon-2: succeeded"),))
    assert [tuple(a) for a in _actions(late)] == [(START, 120, "restart lon-2", "succeeded")]


def test_actions_of_the_same_name_pair_in_order() -> None:
    twice = series(
        "rules",
        (
            Marker(170, "action_requested", "restart lon-2 requested"),
            Marker(180, "action", "restart lon-2: failed"),
            Marker(190, "action_requested", "restart lon-2 requested"),
            Marker(200, "action", "restart lon-2: succeeded"),
        ),
    )
    assert [(a.begin, a.end, a.status) for a in _actions(twice)] == [
        (170, 180, "failed"),
        (190, 200, "succeeded"),
    ]


def test_lanes_keep_overlapping_actions_apart() -> None:
    actions = _actions(RULES)
    lanes = _lanes(actions, END - 1, label_ticks=1.0)
    for i, a in enumerate(actions):
        for j, b in enumerate(actions[:i]):
            b_end = b.end if b.end is not None else END - 1
            reach = max(b_end, b.begin + len(b.what))
            if lanes[i] == lanes[j]:
                assert a.begin >= reach  # same lane only once the earlier one is over
    assert _lanes(actions, END - 1, label_ticks=0.0) == [0, 0, 0]  # no labels, no overlap
    assert _lanes([], END - 1, 1.0) == []


def test_a_label_near_the_end_moves_left_and_keeps_its_lane_to_itself() -> None:
    late = _Action(390, 395, "clear_rate_limit par", "succeeded")  # 20 characters
    assert _label_start(late, 399, label_ticks=1.0) == 379.0  # ends at the last tick
    early = _Action(100, 105, "restart lon-1", "succeeded")
    assert _label_start(early, 399, label_ticks=1.0) == 100.0  # room enough: unchanged
    # The moved label starts before 385, where the first action's label ends: new lane.
    first = _Action(372, 373, "restore lon", "succeeded")  # label 372-383, free from 387
    assert _lanes([first, late], 399, label_ticks=1.0) == [0, 1]


def test_the_table_holds_every_number_and_action() -> None:
    table = incident_table([NOOP, RULES, SENTINEL])
    assert table.startswith("incident hardware seed 100, focus site lon, ticks 100-399")
    assert "fault onset at tick 160" in table
    assert "Rules baseline" in table and "6.00%" in table
    assert "  +10 s to +40 s: restart lon-2, failed" in table
    assert "  +55 s still running at the end: request_repair lon-2, running" in table
    assert "  +17 s to +230 s: request_repair lon-2, succeeded" in table
    assert "No agent:\n  no actions" in table
    assert table.rstrip().endswith("faults: +0 s hardware on lon-2 started")  # not cleared
    ended = series("noop", (Marker(300, "fault_ended", "hardware on lon-2 ended"),))
    both = incident_table([SENTINEL, ended])  # the end is known from the second run only
    assert both.rstrip().endswith("+0 s hardware on lon-2 started; +140 s hardware on lon-2 ended")


def test_draw_incident_writes_a_png_a_pdf_and_a_table(tmp_path: Path) -> None:
    paths = draw_incident([NOOP, RULES, SENTINEL], tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        "figures/incident-hardware-100.png",
        "figures/incident-hardware-100.pdf",
        "tables/incident-hardware-100.txt",
    ]
    png, pdf, table = paths
    assert png.read_bytes().startswith(b"\x89PNG")
    assert pdf.read_bytes().startswith(b"%PDF")
    assert table.read_text(encoding="utf-8") == incident_table([NOOP, RULES, SENTINEL]) + "\n"
    again = draw_incident([NOOP, RULES, SENTINEL], tmp_path / "again")
    assert [p.read_bytes() for p in paths] == [p.read_bytes() for p in again]


def test_draw_incident_refuses_nothing_or_different_windows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no incident series"):
        draw_incident([], tmp_path)
    other = series("rules", ())
    other = IncidentSeries(**{**{f: getattr(other, f) for f in other.__slots__}, "seed": 101})
    with pytest.raises(ValueError, match="not the same incident window"):
        draw_incident([NOOP, other], tmp_path)
