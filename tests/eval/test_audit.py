"""Tests for the explanation audit."""

from __future__ import annotations

from sentinelops.eval.audit import (
    FIXES,
    AuditRun,
    FaultDetection,
    TracedAction,
    format_audit,
    trace_run,
)
from sentinelops.sim.actions import ActionKind


def traced(
    family: str, action: str, *, correct: bool | None, probes: int = 1, reason: str = ""
) -> TracedAction:
    fix = action.split()[0] in {str(kind) for kind in FIXES}
    return TracedAction(
        family, 1, 500, action, fix, True, "crash on lon-1" if fix else None,
        0.99 if fix else None, probes, correct, reason,
    )  # fmt: skip


def test_restore_steps_are_not_fixes() -> None:
    assert ActionKind.RESTORE not in FIXES
    assert ActionKind.CLEAR_RATE_LIMIT not in FIXES
    assert ActionKind.REQUEST_REPAIR in FIXES


def test_format_counts_fixes_with_evidence_and_the_named_fault() -> None:
    actions = (
        traced("crash", "restart lon-1", correct=True, reason="restart lon-1 (saves ~900 failed)"),
        traced("crash", "restart lon-2", correct=False, probes=0, reason="no note of a saving"),
        traced("flood", "rate_limit sin", correct=True, reason="restore rolled back; trying again"),
        traced("flood", "clear_rate_limit sin", correct=None),
    )
    faults = (
        FaultDetection("crash", 1, "crash", 20),
        FaultDetection("crash", 2, "crash", 40),
        FaultDetection("flood", 1, "flood", None),  # never detected while active
    )
    kinds = (("at a fault", 2), ("elsewhere", 0), ("false", 1))
    run = AuditRun(
        actions, faults, (2, 0, 4), kinds, (1.0, 2.0, 30.0), hours=0.5, handoffs=(True, False)
    )
    text = format_audit([run])
    lines = text.splitlines()
    crash = next(line for line in lines if line.startswith("crash "))
    assert crash.split() == ["crash", "2", "2", "2", "1", "1", "50.0%"]
    total = next(line for line in lines if line.startswith("all "))
    assert total.split() == ["all", "4", "4", "3", "2", "2", "66.7%"]
    assert "crash 1 t=500: restart lon-2 on 'crash on lon-1' (99%)" in text
    detection = lines[lines.index("live detection (incident opened while the fault was active)") :]
    assert next(line for line in detection if line.startswith("crash")).split() == [
        "crash", "2", "2", "30", "40",
    ]  # fmt: skip
    assert next(line for line in detection if line.startswith("flood")).split() == [
        "flood", "1", "0", "-", "-",
    ]  # fmt: skip
    assert "incidents 3, probes per incident: mean 2.0, median 2, max 4" in text
    assert "false alarms 1 (2.00 per simulated hour over 0.5 h)" in text
    assert "probes behind each fix: mean 0.7, median 1" in text
    assert "median 2.0 ms, 99th percentile 30.0 ms, max 30 ms" in text
    assert "chosen for: 1 of 3 (restore rollbacks: 1, other: 1)" in text
    assert "escalations 2, handoff reports listing every probe and action" in text
    assert "naming the likeliest fault: 1\n" in text  # one of the two is incomplete


def test_a_hardware_run_is_traced_to_the_right_diagnosis_and_detected() -> None:
    # Tuning seed 100: lon-2's hardware dies and SentinelOps requests a repair.
    run = trace_run(("hardware", 100))
    repair = next(t for t in run.actions if t.action == "request_repair lon-2")
    assert repair.traced and repair.fix
    assert repair.hypothesis == "hardware on lon-2"
    assert repair.confidence is not None and repair.confidence >= 0.99
    assert repair.probes >= 1
    assert repair.correct is True
    assert repair.forecast and "saves ~" in repair.reason  # chosen on its forecast saving
    assert all(t.traced for t in run.actions)
    (fault,) = run.faults
    assert fault.kind == "hardware"
    assert fault.delay is not None and 0 <= fault.delay <= 17  # the repair went out 17 s in
    assert 2 in run.incident_probes  # the repair's incident: two local DNS probes
    kinds = dict(run.incident_kinds)
    assert kinds["at a fault"] >= 1
    assert sum(kinds.values()) == len(run.incident_probes)  # every incident sorted once
    assert len(run.decide_ms) == 1799  # one call per observed tick
    assert run.hours == 0.5
