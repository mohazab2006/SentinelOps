"""Tests for the SentinelOps agent's incident loop, on the real simulator."""

from __future__ import annotations

import dataclasses

import pytest

from sentinelops.agent.base import Agent, PolicyAware
from sentinelops.agent.incident import IncidentPhase, IncidentRecord
from sentinelops.agent.sentinel import (
    UNDIAGNOSED,
    SentinelAgent,
    SentinelConfig,
    SentinelModels,
    describe,
    fit_models,
    handoff_input,
)
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.policy import Preset, ScriptedApprover, build_policy
from sentinelops.policy.rules import RuleSet
from sentinelops.scenarios import Scenario
from sentinelops.sim.actions import Action, ActionKind, ActionStatus, ActionUpdate
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.probes import ProbeKind, ProbeOutcome, ProbeRequest, ProbeResult
from sentinelops.sim.topology import SiteId, default_topology
from sentinelops.verify import CheckResult

TOPO = default_topology()
CRASH = Fault(FaultKind.CRASH, "yyz-1", 300, None, 1.0)


@pytest.fixture(scope="module")
def models() -> SentinelModels:
    """Small but real models: two train seeds per family."""
    return fit_models(TOPO, train_seeds=(0, 1))


def _run(
    models: SentinelModels,
    faults: tuple[Fault, ...],
    *,
    horizon: int = 700,
    policy: RuleSet | None = None,
    approver: ScriptedApprover | None = None,
    config: SentinelConfig | None = None,
) -> tuple[SentinelAgent, DnsEnv]:
    agent = SentinelAgent(models, config)
    scenario = Scenario("test", 0, horizon, faults)
    env = simulate(scenario, agent, TOPO, policy=policy, approver=approver)
    return agent, env


def _on(agent: SentinelAgent, site: str) -> list[IncidentRecord]:
    return [r for r in agent.incidents if r.site == site]


def _reasons(record: IncidentRecord) -> list[str]:
    return [change.reason for change in record.history]


def _phases(record: IncidentRecord) -> list[IncidentPhase]:
    return [change.phase for change in record.history]


def _sent(env: DnsEnv) -> list[tuple[str, str]]:
    """(kind, target) of every action the agent asked for, in order, once each."""
    seen: dict[int, tuple[str, str]] = {}
    for event in env.events.named("action"):
        seen.setdefault(event.data["action_id"], (event.data["kind"], event.data["target"]))
    return list(seen.values())


# ------------------------------------------------------------------ setup


def test_the_agent_is_registered_and_policy_aware() -> None:
    agent = make_agent("sentinel")  # nothing is fitted until reset()
    assert isinstance(agent, SentinelAgent)
    assert isinstance(agent, Agent)
    assert isinstance(agent, PolicyAware)
    assert agent.name == "sentinel"


def test_acting_before_reset_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        SentinelAgent().act(DnsEnv(TOPO, (), 10, seed=0).reset())


def test_models_are_never_fitted_on_tune_or_test_runs() -> None:
    with pytest.raises(ValueError, match=r"\[100\] are not in the train split"):
        fit_models(TOPO, train_seeds=(0, 100))


@pytest.mark.parametrize(
    "changes",
    [
        {"persistence": 0},
        {"quiet_ticks": 0},
        {"replan_ticks": 0},
        {"max_attempts": 0},
        {"max_restores": 0},
        {"restore_after": -1},
        {"restore_backoff": -1},
        {"deadline_ticks": -1},
    ],
)
def test_bad_settings_are_rejected(changes: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=next(iter(changes))):
        SentinelConfig(**changes)  # type: ignore[arg-type]


def test_actions_are_described_briefly() -> None:
    assert describe(Action(ActionKind.RESTART, "yyz-1")) == "restart yyz-1"
    assert describe(Action(ActionKind.REQUEST_REPAIR, "ott")) == "request repair ott"
    assert describe(Action(ActionKind.RESTORE, "lon", weight=0.25)) == "restore lon to 25%"


# ------------------------------------------------------------------ whole incidents


def test_a_crash_is_diagnosed_restarted_and_verified(models: SentinelModels) -> None:
    agent, env = _run(models, (CRASH,))
    (incident,) = _on(agent, "yyz")
    assert _phases(incident) == [
        IncidentPhase.DETECTED,
        IncidentPhase.DIAGNOSING,
        IncidentPhase.PLANNING,
        IncidentPhase.EXECUTING,
        IncidentPhase.VERIFYING,
        IncidentPhase.RESOLVED,
    ]
    assert _reasons(incident)[2].startswith("crash on yyz-1")
    assert _reasons(incident)[3].startswith("restart yyz-1")
    assert ("restart", "yyz-1") in _sent(env)
    statuses = [u.status for u in incident.updates]
    assert statuses == [ActionStatus.RUNNING, ActionStatus.SUCCEEDED]
    assert env.truth.cleared == {0}
    nothing = simulate(Scenario("test", 0, 700, (CRASH,)), make_agent("noop"), TOPO)
    assert env.truth.legit_failure_share() < nothing.truth.legit_failure_share() / 3


def test_a_quiet_run_takes_no_action(models: SentinelModels) -> None:
    agent, env = _run(models, ())
    assert _sent(env) == []
    assert all(r.phase != IncidentPhase.ESCALATED for r in agent.incidents)


def test_a_dead_site_is_withdrawn_repaired_and_restored_in_steps(models: SentinelModels) -> None:
    outage = Fault(FaultKind.SITE_OUTAGE, "ott", 300, None, 1.0)
    agent, env = _run(models, (outage,), horizon=1300)
    (incident,) = _on(agent, "ott")
    assert incident.phase == IncidentPhase.RESOLVED
    assert IncidentPhase.RESTORING in _phases(incident)
    sent = _sent(env)
    assert sent.index(("withdraw", "ott")) < sent.index(("request_repair", "ott"))
    assert [t for k, t in sent if k == "restore"] == ["ott"] * 3  # 25%, 50%, 100%


def test_a_site_that_stays_broken_is_escalated_and_left_alone(models: SentinelModels) -> None:
    loss = Fault(FaultKind.PATH_LOSS, "lon", 300, None, 0.4)
    config = SentinelConfig(max_restores=1)
    agent, env = _run(models, (loss,), horizon=1500, config=config)
    (incident,) = _on(agent, "lon")  # no second incident once a human owns the site
    assert incident.phase == IncidentPhase.ESCALATED
    assert _reasons(incident)[-1] == "1 restores rolled back"
    assert _sent(env)[-1] == ("withdraw", "lon")  # rolled back: the safe state
    report = incident.handoff  # the engineer gets the evidence
    assert report is not None
    assert report.title.startswith("Handoff: London (lon), likely ")
    assert report.data["reason"] == "1 restores rolled back"
    assert "withdraw lon" in report.markdown
    assert len(report.data["probes"]) == len(incident.probe_log) > 0  # type: ignore[arg-type]


# ------------------------------------------------------------------ the policy


def test_an_action_waits_for_approval(models: SentinelModels) -> None:
    policy = build_policy(Preset.CONSERVATIVE, topology=TOPO)
    agent, _ = _run(models, (CRASH,), policy=policy, approver=ScriptedApprover(60))
    (incident,) = _on(agent, "yyz")
    phases = _phases(incident)
    waiting = phases.index(IncidentPhase.AWAITING_APPROVAL)
    assert phases[waiting + 1 :][:2] == [IncidentPhase.EXECUTING, IncidentPhase.VERIFYING]
    assert _reasons(incident)[waiting] == "restart yyz-1 needs approval"
    assert incident.history[waiting + 1].tick - incident.history[waiting].tick == 60


def test_the_agent_does_not_ask_for_blocked_actions(models: SentinelModels) -> None:
    policy = build_policy(Preset.OBSERVE_ONLY, topology=TOPO)
    agent, env = _run(models, (CRASH,), policy=policy)
    assert _sent(env) == []
    (incident,) = _on(agent, "yyz")
    assert _reasons(incident)[-1] == "waiting is best"


def test_a_blocked_action_is_not_asked_for_again(models: SentinelModels) -> None:
    # The environment blocks everything, but the agent was not told the policy.
    agent = SentinelAgent(models)
    env = DnsEnv(TOPO, (CRASH,), 700, seed=0, policy=build_policy(Preset.OBSERVE_ONLY))
    agent.reset(TOPO)
    obs = env.reset()
    while not env.done:
        obs = env.step(agent.act(obs))
    (incident,) = _on(agent, "yyz")
    assert "restart yyz-1 blocked" in _reasons(incident)
    sent = _sent(env)
    assert len(sent) == len(set(sent))  # each action tried once


def test_a_rejected_action_is_not_asked_for_again(models: SentinelModels) -> None:
    policy = build_policy(Preset.CONSERVATIVE, topology=TOPO)
    approver = ScriptedApprover(30, reject=frozenset({ActionKind.RESTART}))
    agent, env = _run(models, (CRASH,), policy=policy, approver=approver)
    (incident,) = _on(agent, "yyz")
    assert "restart yyz-1 rejected" in _reasons(incident)
    assert _sent(env).count(("restart", "yyz-1")) == 1


# ------------------------------------------------------------------ runs


def test_runs_are_deterministic(models: SentinelModels) -> None:
    first, env1 = _run(models, (CRASH,))
    second, env2 = _run(models, (CRASH,))
    assert env1.events.to_jsonl() == env2.events.to_jsonl()
    assert [r.history for r in first.incidents] == [r.history for r in second.incidents]


def test_reset_forgets_the_previous_run(models: SentinelModels) -> None:
    agent, _ = _run(models, (CRASH,))
    assert agent.incidents
    agent.reset(TOPO)
    assert agent.incidents == []


def test_a_flood_is_rate_limited_until_it_is_over(models: SentinelModels) -> None:
    flood = Fault(FaultKind.FLOOD, "eu-west", 300, 200, 0.6)
    agent, env = _run(models, (flood,), horizon=900)
    limited = [r for r in agent.incidents if r.rate_limited]
    assert limited, "some site was rate-limited"
    for incident in limited:
        assert any(reason.endswith("succeeded; watching") for reason in _reasons(incident))
        assert incident.phase == IncidentPhase.RESOLVED
        assert ("clear_rate_limit", incident.site) in _sent(env)  # lifted once quiet


def test_the_same_fault_soon_after_a_fix_gets_a_different_fix(models: SentinelModels) -> None:
    again = Fault(FaultKind.CRASH, "yyz-1", 500, None, 1.0)
    agent, env = _run(models, (CRASH, again), horizon=900)
    first, second = _on(agent, "yyz")[:2]
    assert first.phase == IncidentPhase.RESOLVED
    assert second.previous is first
    assert "same fault soon after a fix; not repeating that fix" in _reasons(second)
    assert _sent(env).count(("restart", "yyz-1")) == 1


# ------------------------------------------------------------------ status updates


def _feed(
    models: SentinelModels,
    record: IncidentRecord,
    status: ActionStatus,
    config: SentinelConfig | None = None,
) -> SentinelAgent:
    """Hand ``record`` to a fresh agent and report one status of its action."""
    assert record.action is not None
    agent = SentinelAgent(models, config)
    agent.reset(TOPO)
    agent.incidents.append(record)
    agent._owners[0] = record  # the action's id, as if the agent had sent it
    obs = DnsEnv(TOPO, (), 10, seed=0).reset()  # warming up: no detection yet
    agent.act(dataclasses.replace(obs, action_updates=(ActionUpdate(0, record.action, status, 5),)))
    return agent


def _incident(phase: IncidentPhase, action: Action) -> IncidentRecord:
    record = IncidentRecord(0, SiteId("yyz"), opened=1, deadline=601)
    record.move(2, phase, "test")
    record.action = action
    return record


def test_a_failed_fix_sends_the_incident_back_to_diagnosis(models: SentinelModels) -> None:
    record = _incident(IncidentPhase.EXECUTING, Action(ActionKind.RESTART, "yyz-1"))
    _feed(models, record, ActionStatus.FAILED)
    assert record.phase == IncidentPhase.DIAGNOSING
    assert (record.attempts, record.probes) == (1, [])
    assert record.history[-1].reason == "restart yyz-1 failed"


def test_fixes_that_keep_failing_are_escalated(models: SentinelModels) -> None:
    record = _incident(IncidentPhase.EXECUTING, Action(ActionKind.RESTART, "yyz-1"))
    agent = _feed(models, record, ActionStatus.FAILED, SentinelConfig(max_attempts=1))
    assert record.phase == IncidentPhase.ESCALATED
    assert record.history[-1].reason == "restart yyz-1 failed; 1 fixes failed"
    assert SiteId("yyz") in agent._human_sites


@pytest.mark.parametrize("status", [ActionStatus.BLOCKED, ActionStatus.REJECTED])
def test_a_refused_restore_is_escalated(models: SentinelModels, status: ActionStatus) -> None:
    record = _incident(IncidentPhase.RESTORING, Action(ActionKind.RESTORE, "yyz", weight=0.25))
    _feed(models, record, status)
    assert record.phase == IncidentPhase.ESCALATED
    assert record.history[-1].reason == f"restore yyz to 25% {status}"
    # Escalated before any diagnosis: the report says so instead of guessing.
    assert record.handoff is not None
    assert record.handoff.data["top_hypothesis"] == {"kind": UNDIAGNOSED, "probability": 1.0}
    assert record.handoff.data["policy_notes"] == [
        {
            "kind": "restore",
            "target": "yyz",
            "reason": "blocked by the operator policy"
            if status == ActionStatus.BLOCKED
            else "rejected by the operator",
        }
    ]


def test_handoff_input_keeps_every_probe_and_the_last_checks() -> None:
    record = IncidentRecord(0, SiteId("yyz"), opened=100, deadline=700)
    hw = ProbeRequest(ProbeKind.HW_CHECK, "yyz-1")
    first = ProbeResult(hw, 110, 140, ProbeOutcome.HARDWARE_FAULT)
    second = ProbeResult(ProbeRequest(ProbeKind.LOCAL_DNS, "yyz-1"), 210, 215, ProbeOutcome.OK)
    record.probe_log += [first, second]
    record.probes = [second]  # the current diagnosis only
    record.checks = (CheckResult("fail_ratio", 0.3, 0.01, False),)
    evidence = handoff_input(record, 400, "2 fixes failed")
    assert evidence.probes == (first, second)
    assert evidence.checks == record.checks
    assert (evidence.opened_tick, evidence.tick, evidence.reason) == (100, 400, "2 fixes failed")


def test_a_fix_that_fails_while_withdrawn_is_not_tried_again(models: SentinelModels) -> None:
    repair = Action(ActionKind.REQUEST_REPAIR, "yyz-1")
    record = _incident(IncidentPhase.RESTORING, repair)
    _feed(models, record, ActionStatus.FAILED)
    assert record.phase == IncidentPhase.RESTORING
    assert (record.attempts, record.tried) == (1, {repair})
    assert record.action == Action(ActionKind.RESTORE, "yyz", weight=0.25)  # nothing to plan with
    record.action = repair
    _feed(models, record, ActionStatus.FAILED, SentinelConfig(max_attempts=2))
    assert record.phase == IncidentPhase.ESCALATED
