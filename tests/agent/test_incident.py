"""Tests for the incident record."""

from __future__ import annotations

import pytest

from sentinelops.agent.incident import FINAL_PHASES, IncidentPhase, IncidentRecord, PhaseChange
from sentinelops.sim.topology import SiteId


def _record() -> IncidentRecord:
    return IncidentRecord(0, SiteId("lon"), opened=100, deadline=700)


def test_a_new_incident_is_detected_and_open() -> None:
    record = _record()
    assert record.phase == IncidentPhase.DETECTED
    assert record.open
    assert record.history == [PhaseChange(100, IncidentPhase.DETECTED, "detector alert")]


def test_moving_records_the_tick_phase_and_reason() -> None:
    record = _record()
    record.move(101, IncidentPhase.DIAGNOSING, "diagnosing")
    record.move(110, IncidentPhase.PLANNING, "crash on lon-1 (99%, confident)")
    assert record.phase == IncidentPhase.PLANNING
    assert record.history[-1] == PhaseChange(
        110, IncidentPhase.PLANNING, "crash on lon-1 (99%, confident)"
    )


def test_a_note_keeps_the_phase() -> None:
    record = _record()
    record.move(101, IncidentPhase.RESTORING, "withdraw lon succeeded")
    record.note(140, "bringing lon back in steps")
    assert record.phase == IncidentPhase.RESTORING
    note = PhaseChange(140, IncidentPhase.RESTORING, "bringing lon back in steps")
    assert record.history[-1] == note


@pytest.mark.parametrize("final", sorted(FINAL_PHASES))
def test_a_final_incident_never_moves_again(final: IncidentPhase) -> None:
    record = _record()
    record.move(120, final, "done")
    assert not record.open
    with pytest.raises(RuntimeError, match="already"):
        record.move(121, IncidentPhase.PLANNING, "again")
