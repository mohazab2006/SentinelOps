"""Tests for before-and-after incident series."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from sentinelops.agent.base import NoOpAgent
from sentinelops.eval.harness import make_agent, simulate, summarize
from sentinelops.eval.incident_data import (
    IncidentSeries,
    Marker,
    Recorder,
    _markers,
    incident_series,
    record_incident,
)
from sentinelops.policy.presets import build_policy
from sentinelops.policy.rules import RuleSet
from sentinelops.scenarios import Scenario, generate
from sentinelops.sim.actions import ROUTING_CONVERGENCE_TICKS, Action, ActionKind
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.events import EventLog
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.telemetry import Observation
from sentinelops.sim.topology import ServerId, SiteId, default_topology

TOPOLOGY = default_topology()
CRASH = generate("crash", 100, TOPOLOGY)  # yyz-1 crashes at 760; rules restarts it at 808
HARDWARE = generate("hardware", 100, TOPOLOGY)  # lon-2 breaks at 415 and stays broken
OUTAGE = generate("site_outage", 100, TOPOLOGY)  # ott goes down at 885; rules withdraws it


def record(scenario: Scenario, agent: str, **kwargs: object) -> IncidentSeries:
    """Run ``agent`` on ``scenario`` through a recorder and cut out its incident."""
    recorder = Recorder(make_agent(agent))
    env = simulate(scenario, recorder, TOPOLOGY)
    return incident_series(scenario, env, recorder.observations, agent, TOPOLOGY, **kwargs)  # type: ignore[arg-type]


def crash_at(onset: int, horizon: int) -> Scenario:
    return Scenario("crash", 7, horizon, (Fault(FaultKind.CRASH, "yyz-1", onset, 300, 0.8),))


@pytest.fixture(scope="module")
def crash_noop() -> IncidentSeries:
    return record(CRASH, "noop")


@pytest.fixture(scope="module")
def crash_rules() -> IncidentSeries:
    return record(CRASH, "rules")


@pytest.fixture(scope="module")
def outage_rules() -> IncidentSeries:
    return record(OUTAGE, "rules")


# ------------------------------------------------------------------ the recorder


def test_recorder_changes_nothing_and_keeps_the_observations() -> None:
    recorder = Recorder(make_agent("rules"))
    recorded = summarize(CRASH, "rules", simulate(CRASH, recorder, TOPOLOGY))
    plain = summarize(CRASH, "rules", simulate(CRASH, make_agent("rules"), TOPOLOGY))
    assert recorded.event_digest == plain.event_digest
    assert recorder.name == "rules"
    # The harness never shows the agent the last tick, so there are horizon - 1 of them.
    assert len(recorder.observations) == CRASH.horizon - 1
    assert [obs.tick for obs in recorder.observations] == list(range(CRASH.horizon - 1))
    recorder.reset(TOPOLOGY)
    assert recorder.observations == []


class PolicyAgent(NoOpAgent):
    """A no-op agent that remembers the policy it was told."""

    def __init__(self) -> None:
        self.policies: list[RuleSet | None] = []

    def use_policy(self, policy: RuleSet | None) -> None:
        self.policies.append(policy)


def test_recorder_forwards_the_policy_to_a_policy_aware_agent() -> None:
    inner = PolicyAgent()
    policy = build_policy("balanced", topology=TOPOLOGY)
    simulate(CRASH, Recorder(inner), TOPOLOGY, policy=policy)
    assert inner.policies == [policy]


def test_recorder_ignores_the_policy_for_other_agents() -> None:
    Recorder(NoOpAgent()).use_policy(build_policy("balanced"))  # nothing to forward to


def test_recorder_returns_the_wrapped_actions_unchanged() -> None:
    restart = Action(ActionKind.RESTART, ServerId("yyz-1"))

    class Fixed(NoOpAgent):
        def act(self, obs: Observation) -> Sequence[Action]:
            return (restart,)

    scenario = crash_at(5, 10)
    source = Recorder(NoOpAgent())
    simulate(scenario, source, TOPOLOGY)
    recorder = Recorder(Fixed())
    assert recorder.act(source.observations[0]) == (restart,)
    assert recorder.observations == [source.observations[0]]


# ------------------------------------------------------------------ the window


def test_window_around_the_onset() -> None:
    series = record(crash_at(400, 1100), "noop", before=120, after=600)
    assert (series.start, series.end) == (280, 1000)
    assert series.ticks == tuple(range(280, 1000))


def test_window_clipped_at_the_start() -> None:
    series = record(crash_at(50, 800), "noop")
    assert (series.start, series.end) == (0, 650)
    assert series.phases["before"] == 0.0  # ticks 0-49, before the crash


def test_window_clipped_at_the_end_and_the_last_tick_is_unobserved() -> None:
    series = record(crash_at(700, 800), "noop")
    assert (series.start, series.end) == (580, 800)
    assert series.site_latency[-1] is None
    assert all(qps[-1] is None for qps in series.site_qps.values())
    assert series.site_latency[-2] is not None
    assert series.site_announced[-1] == series.site_announced[-2]


def test_onset_at_tick_zero_has_no_before_phase() -> None:
    series = record(crash_at(0, 400), "noop", before=0, after=100)
    assert series.phases["before"] is None


def test_every_series_has_the_window_length(crash_rules: IncidentSeries) -> None:
    n = len(crash_rules.ticks)
    assert n == 720
    assert len(crash_rules.failure_rate) == n
    assert len(crash_rules.site_latency) == n
    assert len(crash_rules.site_announced) == n
    assert set(crash_rules.site_qps) == set(TOPOLOGY.sites)
    assert all(len(qps) == n for qps in crash_rules.site_qps.values())
    assert all(0.0 <= rate <= 1.0 for rate in crash_rules.failure_rate)


def test_focus_site_defaults_to_the_fault_site_and_can_be_chosen(
    crash_rules: IncidentSeries,
) -> None:
    assert crash_rules.site == "yyz"
    assert record(CRASH, "noop", site=SiteId("lon")).site == "lon"


# ------------------------------------------------------------------ the story


def test_traffic_moves_away_from_a_withdrawn_site(outage_rules: IncidentSeries) -> None:
    s = outage_rules
    (withdraw,) = [m for m in s.markers if m.label == "withdraw ott: succeeded"]
    moved = withdraw.tick + ROUTING_CONVERGENCE_TICKS + 5
    i_before, i_after = s.ticks.index(s.start), s.ticks.index(moved)
    assert s.site_announced[i_before] is True
    assert s.site_announced[s.ticks.index(withdraw.tick + 1)] is False
    ott = s.site_qps[SiteId("ott")]
    assert ott[i_after] is not None and ott[i_after] < 1.0
    gains = [
        (s.site_qps[site][i_after] or 0.0) - (s.site_qps[site][i_before] or 0.0)
        for site in s.site_qps
        if site != "ott"
    ]
    assert max(gains) > 0.2 * (ott[i_before] or 0.0)  # a neighbour picked up the traffic


def test_different_agents_share_the_window(
    crash_noop: IncidentSeries, crash_rules: IncidentSeries
) -> None:
    assert crash_noop.ticks == crash_rules.ticks
    during_rules, during_noop = crash_rules.phases["during"], crash_noop.phases["during"]
    assert during_rules is not None and during_noop is not None
    assert during_rules < during_noop


def test_markers_hold_faults_action_requests_and_final_statuses(
    crash_rules: IncidentSeries, outage_rules: IncidentSeries
) -> None:
    requested = [m for m in crash_rules.markers if m.kind == "action_requested"]
    assert [m.label for m in requested] == ["restart yyz-1 requested"]
    assert 760 < requested[0].tick < 808
    assert [m for m in crash_rules.markers if m.kind != "action_requested"] == [
        Marker(760, "fault_started", "crash on yyz-1 started"),
        Marker(808, "fault_cleared", "crash on yyz-1 cleared"),
        Marker(808, "action", "restart yyz-1: succeeded"),
    ]
    ticks = [m.tick for m in outage_rules.markers]
    assert ticks == sorted(ticks)
    assert "running" not in " ".join(m.label for m in outage_rules.markers)
    finals = sum(m.kind == "action" for m in outage_rules.markers)
    assert sum(m.kind == "action_requested" for m in outage_rules.markers) == finals


def test_record_incident_runs_and_cuts_in_one_step(crash_rules: IncidentSeries) -> None:
    assert record_incident(CRASH, make_agent("rules"), TOPOLOGY) == crash_rules
    with pytest.raises(ValueError, match="no faults"):
        record_incident(Scenario("crash", 1, 600, ()), NoOpAgent(), TOPOLOGY)


def test_markers_include_a_fault_that_ends_by_itself() -> None:
    series = record(crash_at(100, 600), "noop")
    assert Marker(400, "fault_ended", "crash on yyz-1 ended") in series.markers
    assert series.recovered == 400


def test_phases(crash_rules: IncidentSeries) -> None:
    unfixed = record(HARDWARE, "noop")
    assert unfixed.recovered is None
    assert unfixed.phases["after"] is None
    assert crash_rules.recovered == 808
    for series in (unfixed, crash_rules):
        assert all(share is None or 0.0 <= share <= 1.0 for share in series.phases.values())
    assert crash_rules.phases["after"] is not None


def test_a_fault_still_running_at_the_window_end_means_no_recovery() -> None:
    late = Scenario(
        "mixed",
        3,
        1200,
        (
            Fault(FaultKind.CRASH, "yyz-1", 100, 200, 0.8),  # ends at 300
            Fault(FaultKind.CRASH, "lon-1", 150, 800, 0.8),  # ends at 950, after the window
        ),
    )
    series = record(late, "noop", after=600)  # window ends at 700
    assert series.recovered is None
    assert series.phases["after"] is None


# ------------------------------------------------------------------ data


def test_to_data_is_plain_json_and_reproducible(crash_rules: IncidentSeries) -> None:
    data = crash_rules.to_data()
    text = json.dumps(data)
    assert json.loads(text) == data
    assert data["site"] == "yyz" and data["recovered"] == 808
    assert data["markers"][0] == {  # type: ignore[index]
        "tick": 760,
        "kind": "fault_started",
        "label": "crash on yyz-1 started",
    }
    assert record(CRASH, "rules").to_data() == data


def test_to_data_turns_nan_into_none(crash_rules: IncidentSeries) -> None:
    broken = dataclasses.replace(crash_rules, site_latency=(math.nan,), phases={"during": math.nan})
    data = broken.to_data()
    assert data["site_latency"] == [None]
    assert data["phases"] == {"during": None}


def test_series_is_frozen(crash_rules: IncidentSeries) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        crash_rules.agent = "noop"  # type: ignore[misc]


# ------------------------------------------------------------------ errors


def recorded(scenario: Scenario) -> tuple[Recorder, DnsEnv]:
    recorder = Recorder(NoOpAgent())
    return recorder, simulate(scenario, recorder, TOPOLOGY)


def test_unfinished_run_is_rejected() -> None:
    env = DnsEnv(TOPOLOGY, CRASH.faults, CRASH.horizon, seed=CRASH.seed)
    env.reset()
    with pytest.raises(ValueError, match="finished"):
        incident_series(CRASH, env, [], "noop", TOPOLOGY)


@pytest.mark.parametrize(
    ("kwargs", "drop", "message"),
    [
        ({}, 1, "observations"),
        ({"before": -1}, 0, "before"),
        ({"after": 0}, 0, "after"),
        ({"site": SiteId("tor")}, 0, "tor"),
    ],
)
def test_bad_arguments_are_rejected(kwargs: dict[str, object], drop: int, message: str) -> None:
    scenario = crash_at(50, 200)
    recorder, env = recorded(scenario)
    observations = recorder.observations[drop:]
    with pytest.raises(ValueError, match=message):
        incident_series(scenario, env, observations, "noop", TOPOLOGY, **kwargs)  # type: ignore[arg-type]


def test_scenario_without_faults_is_rejected() -> None:
    empty = Scenario("crash", 1, 50, ())
    recorder, env = recorded(empty)
    with pytest.raises(ValueError, match="no faults"):
        incident_series(empty, env, recorder.observations, "noop", TOPOLOGY)


def test_an_action_open_when_the_window_starts_is_requested_at_the_start() -> None:
    log = EventLog()
    log.append(10, "action", action_id=1, kind="restart", target="yyz-1", status="running")
    log.append(20, "action", action_id=1, kind="restart", target="yyz-1", status="succeeded")
    log.append(30, "action", action_id=2, kind="withdraw", target="yyz", status="pending_approval")
    log.append(70, "action", action_id=2, kind="withdraw", target="yyz", status="approved")
    log.append(70, "action", action_id=2, kind="withdraw", target="yyz", status="running")
    log.append(80, "action", action_id=2, kind="withdraw", target="yyz", status="succeeded")
    log.append(90, "action", action_id=3, kind="restore", target="yyz", status="running")
    env = SimpleNamespace(events=log)
    markers = _markers(CRASH, env, 50, 100)  # type: ignore[arg-type]
    assert markers == (
        Marker(50, "action_requested", "withdraw yyz requested"),  # open at 50, not at 70
        Marker(80, "action", "withdraw yyz: succeeded"),
        Marker(90, "action_requested", "restore yyz requested"),
    )  # the restart ended before the window: nothing of it shows
