"""Tests for evidence-based engineer handoff reports."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from sentinelops.agent.handoff import (
    FALLBACK_RECOMMENDATION,
    RECOMMENDATIONS,
    HandoffInput,
    HandoffReport,
    format_duration,
    handoff_report,
)
from sentinelops.baselines import RuleBasedAgent
from sentinelops.scenarios import generate
from sentinelops.sim.actions import Action, ActionKind, ActionStatus, ActionUpdate
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.faults import FaultKind
from sentinelops.sim.probes import ProbeKind, ProbeOutcome, ProbeRequest, ProbeResult
from sentinelops.sim.topology import SiteId, default_topology
from sentinelops.verify import CheckResult, check_site

TOPOLOGY = default_topology()
YYZ = SiteId("yyz")
RESTART = Action(ActionKind.RESTART, "yyz-1")
SECTIONS = [
    "## Summary",
    "## Diagnosis",
    "## Probes",
    "## Actions",
    "## Verification",
    "## Held back by policy",
    "## Recommended next step",
]


def evidence(**changes: Any) -> HandoffInput:
    """A full hand-made incident on Toronto, opened at tick 1000 and reported at 1125."""
    base: dict[str, Any] = {
        "site": YYZ,
        "opened_tick": 1000,
        "tick": 1125,
        "reason": "restart failed twice",
        "hypotheses": {"hardware": 0.874, "crash": 0.1, "exhaustion": 0.021, "flood": 0.005},
        "probes": (
            ProbeResult(
                ProbeRequest(ProbeKind.HW_CHECK, "yyz-1"), 1010, 1040, ProbeOutcome.TIMEOUT
            ),
        ),
        "actions": (
            ActionUpdate(0, RESTART, ActionStatus.RUNNING, 1050),
            ActionUpdate(0, RESTART, ActionStatus.FAILED, 1090),
        ),
        "checks": (
            CheckResult("fail_ratio", 0.27, 0.01, False),
            CheckResult("p95_latency", None, 250.0, None),
            CheckResult("loss", 0.0, 0.05, True),
        ),
        "policy_notes": ((Action(ActionKind.WITHDRAW, "yyz"), "blocked by keep Toronto up"),),
    }
    return HandoffInput(**{**base, **changes})


def section(markdown: str, heading: str) -> str:
    """The text of one section (up to the next ``## `` heading)."""
    return markdown.split(heading + "\n", 1)[1].split("\n## ", 1)[0]


# ------------------------------------------------------------------ title + layout


def test_title_format() -> None:
    report = handoff_report(evidence(), TOPOLOGY)
    assert report.title == "Handoff: Toronto (yyz), likely hardware (87%)"
    assert report.markdown.splitlines()[0] == "# " + report.title


def test_sections_appear_in_order() -> None:
    markdown = handoff_report(evidence(), TOPOLOGY).markdown
    positions = [markdown.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)


def test_policy_section_is_omitted_without_notes() -> None:
    markdown = handoff_report(evidence(policy_notes=()), TOPOLOGY).markdown
    assert "Held back by policy" not in markdown


def test_summary_lists_site_duration_reason_and_top_fault() -> None:
    summary = section(handoff_report(evidence(), TOPOLOGY).markdown, "## Summary")
    assert "Toronto (yyz)" in summary
    assert "02:05" in summary  # 125 ticks open
    assert "restart failed twice" in summary
    assert "hardware (87%)" in summary


def test_policy_notes_show_action_and_reason() -> None:
    held = section(handoff_report(evidence(), TOPOLOGY).markdown, "## Held back by policy")
    assert "withdraw yyz: blocked by keep Toronto up" in held


# ------------------------------------------------------------------ diagnosis table


def test_hypotheses_below_one_percent_are_left_out_and_sorted() -> None:
    diagnosis = section(handoff_report(evidence(), TOPOLOGY).markdown, "## Diagnosis")
    assert "flood" not in diagnosis
    rows = [line for line in diagnosis.splitlines() if line.startswith("| ") and "%" in line]
    assert rows == ["| hardware | 87% |", "| crash | 10% |", "| exhaustion | 2% |"]


def test_equal_probabilities_are_ordered_by_name() -> None:
    report = handoff_report(evidence(hypotheses={"path_loss": 0.5, "crash": 0.5}), TOPOLOGY)
    assert report.title.endswith("likely crash (50%)")
    diagnosis = section(report.markdown, "## Diagnosis")
    assert diagnosis.index("crash") < diagnosis.index("path_loss")


def test_no_hypothesis_above_one_percent_says_so() -> None:
    diagnosis = section(
        handoff_report(evidence(hypotheses={"crash": 0.004}), TOPOLOGY).markdown, "## Diagnosis"
    )
    assert "No hypothesis reached 1%." in diagnosis
    assert "|" not in diagnosis


# ------------------------------------------------------------------ evidence sections


def test_empty_evidence_gives_sentences_not_empty_tables() -> None:
    markdown = handoff_report(evidence(probes=(), actions=(), checks=()), TOPOLOGY).markdown
    for heading, sentence in [
        ("## Probes", "No probes were run."),
        ("## Actions", "No actions were taken."),
        ("## Verification", "No verification checks were run."),
    ]:
        text = section(markdown, heading)
        assert sentence in text
        assert "|" not in text


def test_probes_and_actions_show_times_since_opened() -> None:
    markdown = handoff_report(evidence(), TOPOLOGY).markdown
    assert "| hw_check | yyz-1 | timeout | t+00:40 |" in section(markdown, "## Probes")
    actions = section(markdown, "## Actions")
    assert "| restart yyz-1 | running | t+00:50 |" in actions
    assert "| restart yyz-1 | failed | t+01:30 |" in actions


def test_action_parameters_are_shown() -> None:
    updates = (
        ActionUpdate(1, Action(ActionKind.RATE_LIMIT, "yyz", limit_qps=500.0), "running", 1001),  # type: ignore[arg-type]
        ActionUpdate(2, Action(ActionKind.RESTORE, "yyz", weight=0.25), "running", 1002),  # type: ignore[arg-type]
    )
    actions = section(handoff_report(evidence(actions=updates), TOPOLOGY).markdown, "## Actions")
    assert "rate_limit yyz (limit 500 qps)" in actions
    assert "restore yyz (weight 0.25)" in actions


def test_check_states_ok_failed_unknown() -> None:
    verification = section(handoff_report(evidence(), TOPOLOGY).markdown, "## Verification")
    assert "| fail_ratio | 0.27 | 0.01 | FAILED |" in verification
    assert "| p95_latency | missing | 250 | unknown |" in verification
    assert "| loss | 0 | 0.05 | ok |" in verification


# ------------------------------------------------------------------ recommendations


def test_every_fault_kind_has_a_recommendation() -> None:
    assert set(RECOMMENDATIONS) == {kind.value for kind in FaultKind}
    for kind in FaultKind:
        report = handoff_report(evidence(hypotheses={kind.value: 0.9}), TOPOLOGY)
        assert report.markdown.rstrip().endswith(RECOMMENDATIONS[kind.value])
        assert report.data["recommendation"] == RECOMMENDATIONS[kind.value]


def test_unknown_top_kind_gets_the_fallback() -> None:
    report = handoff_report(evidence(hypotheses={"healthy": 0.8, "crash": 0.2}), TOPOLOGY)
    assert section(report.markdown, "## Recommended next step").strip() == FALLBACK_RECOMMENDATION


def test_recommendations_are_read_only() -> None:
    with pytest.raises(TypeError):
        RECOMMENDATIONS["crash"] = "reboot everything"  # type: ignore[index]


# ------------------------------------------------------------------ formatting + data


@pytest.mark.parametrize(
    ("ticks", "text"), [(0, "00:00"), (59, "00:59"), (60, "01:00"), (125, "02:05"), (3725, "62:05")]
)
def test_duration_format(ticks: int, text: str) -> None:
    assert format_duration(ticks) == text


def test_data_is_json_ready_and_matches_the_markdown() -> None:
    report = handoff_report(evidence(), TOPOLOGY)
    data = json.loads(json.dumps(report.data))
    assert data["site"] == "yyz"
    assert data["site_name"] == "Toronto"
    assert data["reason"] == "restart failed twice"
    assert data["top_hypothesis"] == {"kind": "hardware", "probability": 0.874}
    assert [h["kind"] for h in data["hypotheses"]] == ["hardware", "crash", "exhaustion"]
    assert data["actions"][1]["status"] == "failed"
    assert data["checks"][1] == {"name": "p95_latency", "value": None, "limit": 250.0, "ok": None}
    assert data["probes"][0]["outcome"] == "timeout"
    assert data["policy_notes"] == [
        {"kind": "withdraw", "target": "yyz", "reason": "blocked by keep Toronto up"}
    ]
    assert data["open_for_ticks"] == 125


def test_data_is_strict_json_even_with_an_infinite_check() -> None:
    # The queue check is infinite when a site with no queue has queries waiting.
    checks = (CheckResult("queue", float("inf"), 0.0, False),)
    report = handoff_report(evidence(checks=checks), TOPOLOGY)
    data = json.loads(json.dumps(report.data, allow_nan=False))
    assert data["checks"] == [{"name": "queue", "value": None, "limit": 0.0, "ok": False}]
    assert "| queue | inf | 0 | FAILED |" in section(report.markdown, "## Verification")


def test_events_before_the_incident_opened_read_t_minus() -> None:
    limit = Action(ActionKind.RATE_LIMIT, "yyz", limit_qps=500.0)
    updates = (ActionUpdate(3, limit, ActionStatus.RUNNING, 940),)
    actions = section(handoff_report(evidence(actions=updates), TOPOLOGY).markdown, "## Actions")
    assert "| rate_limit yyz (limit 500 qps) | running | t-01:00 |" in actions


def test_line_breaks_in_reason_and_notes_do_not_break_the_layout() -> None:
    notes = ((Action(ActionKind.WITHDRAW, "yyz"), "blocked by\nkeep Toronto up"),)
    report = handoff_report(evidence(reason="restart failed\ntwice", policy_notes=notes), TOPOLOGY)
    assert "- Reason for handoff: restart failed twice\n" in report.markdown
    assert "- withdraw yyz: blocked by keep Toronto up\n" in report.markdown
    assert report.data["reason"] == "restart failed\ntwice"


def test_same_input_gives_identical_output() -> None:
    first = handoff_report(evidence(), TOPOLOGY)
    second = handoff_report(evidence(), TOPOLOGY)
    assert first.markdown.encode() == second.markdown.encode()
    assert first == second


def test_report_and_input_are_frozen() -> None:
    report = handoff_report(evidence(), TOPOLOGY)
    assert isinstance(report, HandoffReport)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.title = "x"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        evidence().reason = "x"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"site": SiteId("tor")}, "tor"),
        ({"tick": 999}, "before"),
        ({"hypotheses": {}}, "empty"),
        ({"hypotheses": {"crash": 1.2}}, "crash"),
        ({"hypotheses": {"crash": -0.1}}, "crash"),
        ({"hypotheses": {"crash": float("nan")}}, "crash"),
    ],
)
def test_bad_input_is_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        handoff_report(evidence(**changes), TOPOLOGY)


# ------------------------------------------------------------------ real input


def test_real_hardware_incident_with_the_rules_baseline() -> None:
    scenario = generate("hardware", 100, TOPOLOGY)
    fault = scenario.faults[0]
    site = TOPOLOGY.servers[fault.target].site  # type: ignore[index]
    env = DnsEnv(TOPOLOGY, scenario.faults, horizon=fault.onset + 601, seed=100)
    agent = RuleBasedAgent()
    agent.reset(TOPOLOGY)
    obs = env.reset()
    probes: list[ProbeResult] = []
    updates: list[ActionUpdate] = []
    while not env.done:
        obs = env.step(agent.act(obs))
        probes += obs.probe_results
        updates += obs.action_updates
    report = handoff_report(
        HandoffInput(
            site=site,
            opened_tick=fault.onset,
            tick=obs.tick,
            reason="restart failed twice; hardware repair needs an engineer",
            hypotheses={"hardware": 0.87, "crash": 0.09, "exhaustion": 0.04},
            probes=probes,
            actions=updates,
            checks=check_site(obs.sites[site], TOPOLOGY.sites[site].queue_limit),
        ),
        TOPOLOGY,
    )
    actions = section(report.markdown, "## Actions")
    assert f"| restart {fault.target} | failed |" in actions
    assert f"request_repair {fault.target}" in actions
    assert "Request a hardware repair; restarts will not help." in report.markdown
