"""Tests for the ablations: SentinelOps with one part replaced by a simpler one."""

from __future__ import annotations

import numpy as np
import pytest

from sentinelops.agent.sentinel import SentinelAgent, SentinelConfig, SentinelModels, fit_models
from sentinelops.baselines.ablations import (
    FixedProbeOrderAgent,
    LocalForecastAgent,
    fixed_order_probe,
)
from sentinelops.diagnose.inference import Belief, hypotheses
from sentinelops.diagnose.probing import StopReason, candidate_probes, next_probe
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.plan.ranking import RankingConfig
from sentinelops.scenarios import Scenario
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.topology import SiteId, default_topology

TOPO = default_topology()
ORDER = candidate_probes("yyz", TOPO)


@pytest.fixture(scope="module")
def models() -> SentinelModels:
    """Small but real models: two train seeds per family."""
    return fit_models(TOPO, train_seeds=(0, 1))


def _belief(weights: dict[str, float]) -> Belief:
    hyps = hypotheses("yyz", TOPO)
    probs = np.array([weights.get(str(h), 0.0) for h in hyps])
    return Belief(SiteId("yyz"), hyps, probs / probs.sum())


UNSURE = _belief({"crash on yyz-1": 0.5, "hardware on yyz-1": 0.3, "flood": 0.2})


# ------------------------------------------------------------------ fixed probe order


def test_probes_follow_the_fixed_order() -> None:
    chosen = [
        fixed_order_probe(UNSURE, ORDER, probes_used=n, confidence=0.9).probe for n in range(6)
    ]
    assert chosen == list(ORDER[:6])


def test_the_fixed_order_stops_like_the_full_agent() -> None:
    sure = _belief({"crash on yyz-1": 0.95, "flood": 0.05})
    assert (
        fixed_order_probe(sure, ORDER, probes_used=0, confidence=0.9).stop == StopReason.CONFIDENT
    )
    assert fixed_order_probe(sure, ORDER, probes_used=0, confidence=0.99).probe == ORDER[0]
    spent = fixed_order_probe(UNSURE, ORDER, probes_used=6, confidence=0.9)
    assert (spent.probe, spent.stop) == (None, StopReason.BUDGET)
    short = fixed_order_probe(UNSURE, ORDER[:2], probes_used=2, confidence=0.9)
    assert short.stop == StopReason.BUDGET  # the order is used up before the budget


def test_the_fixed_order_ignores_what_the_belief_needs(models: SentinelModels) -> None:
    # Unsure between a crash and dead hardware on yyz-1, the full agent asks that
    # server; the fixed order starts with the site-wide probes regardless.
    agent = FixedProbeOrderAgent(models)
    agent.reset(TOPO)
    assert agent._next_probe(UNSURE, 0).probe == ORDER[0]
    greedy = next_probe(models.network, UNSURE, TOPO).probe
    assert greedy is not None and greedy.target == "yyz-1"


def test_the_fixed_order_agent_keeps_the_surer_bar_for_repairs(models: SentinelModels) -> None:
    agent = FixedProbeOrderAgent(models)
    agent.reset(TOPO)
    hardware = _belief({"hardware on yyz-1": 0.96, "crash on yyz-1": 0.04})
    assert agent._next_probe(hardware, 1).probe == ORDER[1]  # 96% is not enough for a repair


# ------------------------------------------------------------------ site-local forecast


def test_the_local_agent_counts_only_its_own_site() -> None:
    assert LocalForecastAgent().config.ranking == RankingConfig(local_only=True)
    custom = SentinelConfig(ranking=RankingConfig(disruption_cost=7.0), replan_ticks=5)
    agent = LocalForecastAgent(config=custom)
    assert agent.config.ranking == RankingConfig(disruption_cost=7.0, local_only=True)
    assert agent.config.replan_ticks == 5
    assert SentinelAgent().config.ranking is None  # the full agent is untouched


# ------------------------------------------------------------------ on the simulator


@pytest.mark.parametrize("name", ["fixed_probes", "local_forecast"])
def test_each_ablation_is_registered_and_fixes_a_crash(name: str, models: SentinelModels) -> None:
    assert type(make_agent(name)).name == name
    agent = type(make_agent(name))(models)
    crash = Fault(FaultKind.CRASH, "yyz-1", 300, None, 1.0)
    env = simulate(Scenario("test", 0, 700, (crash,)), agent, TOPO)
    assert env.truth.cleared == {0}
