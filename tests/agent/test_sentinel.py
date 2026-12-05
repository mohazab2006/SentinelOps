"""Tests for the SentinelOps agent's incident loop, on the real simulator."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from sentinelops.agent.base import Agent, PolicyAware
from sentinelops.agent.incident import IncidentPhase, IncidentRecord
from sentinelops.agent.sentinel import (
    UNDIAGNOSED,
    SentinelAgent,
    SentinelConfig,
    SentinelModels,
    check_servers,
    describe,
    direct_fix,
    fit_models,
    handoff_input,
)
from sentinelops.diagnose.inference import Belief, hypotheses
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.policy import MaintenanceHold, Preset, ScriptedApprover, build_policy
from sentinelops.policy.rules import Decision, Rule, RuleSet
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
        {"confidence": 0.0},
        {"repair_confidence": 1.01},
    ],
)
def test_bad_settings_are_rejected(changes: dict[str, float]) -> None:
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


def test_a_maintenance_hold_is_named_and_releasing_it_lets_the_agent_fix(
    models: SentinelModels,
) -> None:
    held = build_policy(
        Preset.FULL_AUTONOMY, holds=[MaintenanceHold("yyz", reason="rack rebuild")], topology=TOPO
    )
    agent, env = _run(models, (CRASH,), policy=held)
    assert _sent(env) == []
    (incident,) = _on(agent, "yyz")
    assert _reasons(incident)[-1] == "not acting on yyz-1: maintenance hold on yyz: rack rebuild"
    assert incident.belief is not None  # diagnosed, just not acted on

    # The same incident with the hold lifted mid-run: the agent restarts the server.
    agent = SentinelAgent(models)
    env = DnsEnv(TOPO, (CRASH,), 900, seed=0, policy=held)
    agent.use_policy(held)
    agent.reset(TOPO)
    obs = env.reset()
    while not env.done:
        if obs.tick == 500:
            free = build_policy(Preset.FULL_AUTONOMY, topology=TOPO)
            env.policy = free
            agent.use_policy(free)
        obs = env.step(agent.act(obs))
    assert ("restart", "yyz-1") in _sent(env)
    assert env.truth.cleared == {0}


def test_a_server_hold_stops_only_that_servers_fix(models: SentinelModels) -> None:
    def held(server: str) -> RuleSet:
        hold = MaintenanceHold(server, reason="disk swap")
        return build_policy(Preset.FULL_AUTONOMY, holds=[hold], topology=TOPO)

    # The crashed server is the one held: diagnosed, not restarted, and the hold named.
    agent, env = _run(models, (CRASH,), policy=held("yyz-1"))
    assert _sent(env) == []
    (incident,) = _on(agent, "yyz")
    assert _reasons(incident)[-1] == "not acting on yyz-1: maintenance hold on yyz-1: disk swap"

    # Its neighbour is held instead: the crashed server is restarted as usual.
    agent, env = _run(models, (CRASH,), policy=held("yyz-2"))
    assert ("restart", "yyz-1") in _sent(env)
    assert env.truth.cleared == {0}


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


# ------------------------------------------------- false alarms and server checks


def _belief(site: str, weights: dict[str, float]) -> Belief:
    """A belief over ``site``'s hypotheses with the given weights (others 0), normalised."""
    hyps = hypotheses(site, TOPO)
    probs = np.array([weights.get(str(h), 0.0) for h in hyps])
    return Belief(SiteId(site), hyps, probs / probs.sum())


def _probs(belief: Belief) -> dict[str, float]:
    return {
        str(h): round(p, 6)
        for h, p in zip(belief.hypotheses, belief.probs.tolist(), strict=True)
        if p
    }


def test_a_leak_on_a_server_with_normal_memory_is_ruled_out() -> None:
    belief = _belief("lon", {"exhaustion on lon-2": 0.9, "benign_surge": 0.1})
    checked = check_servers(belief, TOPO, {"lon-1": 0.31, "lon-2": 0.33}, {})
    assert _probs(checked) == {"benign_surge": 1.0}
    leaking = check_servers(belief, TOPO, {"lon-2": 0.62}, {})
    assert leaking is belief  # memory shows the leak: nothing changes


def test_a_server_still_answering_is_not_down() -> None:
    belief = _belief("yyz", {"hardware on yyz-1": 0.6, "hardware on yyz-2": 0.3, "flood": 0.1})
    # yyz-2 answers nothing, yyz-1 is the busiest: only yyz-2 can be down
    checked = check_servers(belief, TOPO, {}, {"yyz-1": 2400.0, "yyz-2": 0.0})
    assert _probs(checked) == {"hardware on yyz-2": 0.75, "flood": 0.25}


def test_server_checks_keep_what_they_cannot_judge() -> None:
    belief = _belief("yyz", {"crash on yyz-1": 0.5, "exhaustion on yyz-2": 0.5})
    assert check_servers(belief, TOPO, {}, {}) is belief  # no readings yet
    idle = {"yyz-1": 0.0, "yyz-2": 0.0}
    assert check_servers(belief, TOPO, {}, idle) is belief  # no traffic: nothing to compare
    everything = check_servers(belief, TOPO, {"yyz-2": 0.3}, {"yyz-1": 900.0, "yyz-2": 950.0})
    assert everything is belief  # every hypothesis ruled out: keep the belief as it was


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ({"crash on par-2": 0.96, "flood": 0.04}, Action(ActionKind.RESTART, "par-2")),
        ({"exhaustion on par-1": 0.8, "flood": 0.2}, Action(ActionKind.RESTART, "par-1")),
        ({"hardware on par-2": 0.7, "flood": 0.3}, Action(ActionKind.REQUEST_REPAIR, "par-2")),
        ({"site_outage": 1.0}, Action(ActionKind.REQUEST_REPAIR, "par")),
        ({"path_loss": 0.99, "flood": 0.01}, None),
        ({"crash on par-2": 0.4, "flood": 0.35, "path_loss": 0.25}, None),
    ],
)
def test_a_withdrawn_site_gets_the_fix_for_its_diagnosed_fault(
    weights: dict[str, float], expected: Action | None
) -> None:
    assert direct_fix(_belief("par", weights)) == expected
    assert direct_fix(None) is None


@pytest.mark.parametrize(
    ("weights", "needed"),
    [
        ({"hardware on yyz-1": 0.96, "crash on yyz-1": 0.04}, 0.99),
        ({"site_outage": 0.95, "path_loss": 0.05}, 0.99),
        ({"crash on yyz-1": 0.96, "hardware on yyz-1": 0.04}, 0.9),
        ({"flood": 0.95, "benign_surge": 0.05}, 0.9),
    ],
)
def test_a_diagnosis_that_sends_a_repair_must_be_surer(
    models: SentinelModels, weights: dict[str, float], needed: float
) -> None:
    agent = SentinelAgent(models)
    agent.reset(TOPO)
    assert agent._confidence(_belief("yyz", weights)) == needed


def _diagnose_once(
    models: SentinelModels, belief: Belief, monkeypatch: pytest.MonkeyPatch, config: SentinelConfig
) -> tuple[SentinelAgent, IncidentRecord]:
    """One tick of an incident that is diagnosing with ``belief``."""
    agent = SentinelAgent(models, config)
    agent.reset(TOPO)
    record = IncidentRecord(0, SiteId("yyz"), opened=1, deadline=601)
    record.move(1, IncidentPhase.DIAGNOSING, "diagnosing")
    agent.incidents.append(record)
    monkeypatch.setattr(agent, "_belief", lambda record, faults_only=False: belief)
    agent.act(DnsEnv(TOPO, (), 10, seed=0).reset())
    return agent, record


def test_one_flaked_probe_is_not_enough_to_send_a_crash_to_repair(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A crashed server refuses DNS queries; 2% of probes time out on their own, as
    # dead hardware's do. One such timeout reads as "hardware, 96%".
    flaked = _belief("yyz", {"hardware on yyz-1": 0.96, "crash on yyz-1": 0.04})
    agent, record = _diagnose_once(models, flaked, monkeypatch, SentinelConfig())
    assert record.phase == IncidentPhase.DIAGNOSING
    assert list(agent._probing.values()) == [record]  # it checks again before a long repair

    lax = SentinelConfig(repair_confidence=0.9)  # the old rule: 90% for every fault
    _, record = _diagnose_once(models, flaked, monkeypatch, lax)
    assert record.action == Action(ActionKind.REQUEST_REPAIR, "yyz-1")  # a long, useless repair
    assert _reasons(record)[2].startswith("hardware on yyz-1 (96%")


def test_a_withdrawn_site_is_fixed_before_it_comes_back(models: SentinelModels) -> None:
    outage = Fault(FaultKind.SITE_OUTAGE, "fra", 300, None, 1.0)
    agent, env = _run(models, (outage,), horizon=1300)
    record = _on(agent, "fra")[0]
    assert ("request_repair", "fra") in _sent(env)
    assert ("restart", "fra-1") not in _sent(env) and ("restart", "fra-2") not in _sent(env)
    assert record.phase == IncidentPhase.RESOLVED


def test_a_false_alarm_is_closed_and_its_site_held_quiet(models: SentinelModels) -> None:
    config = SentinelConfig(threshold=0.0)  # every window alerts: only false alarms
    agent, env = _run(models, (), horizon=300, config=config)
    assert agent.incidents and not _sent(env)
    for record in agent.incidents:
        assert record.phase == IncidentPhase.RESOLVED
        assert _reasons(record)[-1].startswith("no fault found")
    for site in TOPO.sites:
        opened = [r.opened for r in _on(agent, site)]
        assert all(b - a >= config.false_alarm_hold for a, b in itertools.pairwise(opened))


def test_a_fault_during_a_false_alarm_hold_is_caught_by_its_symptoms(
    models: SentinelModels,
) -> None:
    # Every window alerting is what very noisy monitoring looks like: each site
    # keeps raising false alarms and is held quiet after each one. A crash that
    # starts while yyz is held must not wait for the hold to end.
    config = SentinelConfig(threshold=0.0)
    agent, env = _run(models, (CRASH,), config=config)
    held = [r for r in _on(agent, "yyz") if r.opened < CRASH.onset]
    assert held and _reasons(held[-1])[-1].startswith("no fault found")
    hold_ends = held[-1].history[-1].tick + config.false_alarm_hold
    (crash,) = [r for r in _on(agent, "yyz") if any("crash on yyz-1" in s for s in _reasons(r))]
    assert CRASH.onset <= crash.opened < hold_ends
    assert ("restart", "yyz-1") in _sent(env)
    assert env.truth.cleared == {0}


def test_a_withdrawn_site_whose_fix_is_blocked_comes_back_unfixed(models: SentinelModels) -> None:
    no_repairs = RuleSet(
        [Rule(Decision.BLOCK, kinds=frozenset({ActionKind.REQUEST_REPAIR}))],
        default=Decision.ALLOW,
    )
    outage = Fault(FaultKind.SITE_OUTAGE, "fra", 300, None, 1.0)
    agent, env = _run(models, (outage,), horizon=700, policy=no_repairs)
    record = _on(agent, "fra")[0]
    assert ("withdraw", "fra") in _sent(env)
    assert not any(kind == "request_repair" for kind, _ in _sent(env))
    assert any(reason.startswith("nothing to fix while out") for reason in _reasons(record))


# ------------------------------------------------------------------ rate-limited incidents

FLOODED = {"flood": 0.92, "benign_surge": 0.08}


def _limited(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch, now: dict[str, float]
) -> tuple[SentinelAgent, IncidentRecord, list[Action | ProbeRequest]]:
    """One planning tick of yyz, rate-limited as a flood, whose readings now say ``now``."""
    agent = SentinelAgent(models)
    agent.reset(TOPO)
    record = IncidentRecord(0, SiteId("yyz"), opened=1, deadline=601)
    record.move(1, IncidentPhase.PLANNING, "rate limit yyz succeeded; watching")
    record.rate_limited = True
    record.belief = _belief("yyz", FLOODED)
    agent.incidents.append(record)
    agent._limits[SiteId("yyz")] = 6000.0
    monkeypatch.setattr(agent, "_belief", lambda record, faults_only=False: _belief("yyz", now))
    sent = list(agent.act(DnsEnv(TOPO, (), 10, seed=0).reset()))
    return agent, record, sent


def test_readings_a_rate_limit_distorts_do_not_send_a_repair(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Under noisy monitoring, the queries a limit drops read like a site outage.
    # Acting on that sends a long repair to a site that only has a flood.
    _, record, sent = _limited(models, monkeypatch, {"site_outage": 0.97, "flood": 0.03})
    assert record.phase == IncidentPhase.DIAGNOSING  # checked with probes first
    assert record.history[-1].reason == "readings point to site_outage while rate-limited; probing"
    assert record.probes == [] and not sent
    assert str(record.belief.best()[0]) == "flood"  # type: ignore[union-attr]


def test_a_rate_limited_incident_keeps_the_diagnosis_behind_its_limit(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, record, _ = _limited(models, monkeypatch, {"benign_surge": 0.9, "flood": 0.1})
    assert record.phase != IncidentPhase.DIAGNOSING
    assert _probs(record.belief) == _probs(_belief("yyz", FLOODED))  # type: ignore[arg-type]


def test_a_rate_limited_incident_follows_readings_of_the_same_fault(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = {"flood": 0.99, "benign_surge": 0.01}
    _, record, _ = _limited(models, monkeypatch, now)
    assert _probs(record.belief) == _probs(_belief("yyz", now))  # type: ignore[arg-type]


def test_a_rate_limit_is_lifted_when_its_incident_proves_a_false_alarm(
    models: SentinelModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = SentinelAgent(models)
    agent.reset(TOPO)
    record = IncidentRecord(0, SiteId("yyz"), opened=1, deadline=601)
    record.move(1, IncidentPhase.DIAGNOSING, "readings point to site_outage while rate-limited")
    record.rate_limited = True
    ok = ProbeRequest(ProbeKind.LOCAL_DNS, "yyz-1")
    record.probes = [ProbeResult(ok, 1, 2, ProbeOutcome.OK)]
    agent.incidents.append(record)
    agent._limits[SiteId("yyz")] = 6000.0
    monkeypatch.setattr(
        agent, "_belief", lambda record, faults_only=False: _belief("yyz", {"healthy": 1.0})
    )
    sent = agent.act(DnsEnv(TOPO, (), 10, seed=0).reset())
    assert record.phase == IncidentPhase.RESOLVED
    assert Action(ActionKind.CLEAR_RATE_LIMIT, "yyz") in sent
