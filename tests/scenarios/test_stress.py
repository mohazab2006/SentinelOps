"""Tests for stress variants: noise, missing readings and overlapping faults."""

from __future__ import annotations

import dataclasses
import math

import pytest

from sentinelops.agent.base import NoOpAgent
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.scenarios import FAMILIES, Scenario, generate
from sentinelops.scenarios.stress import (
    STRESS_VARIANTS,
    StressedScenario,
    StressVariant,
    stress,
    stress_many,
)
from sentinelops.sim.env import DnsEnv, EnvConfig
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.telemetry import NoiseConfig
from sentinelops.sim.topology import default_topology

TOPOLOGY = default_topology()
TUNE_SEEDS = range(100, 110)
CRASH = generate("crash", 100, TOPOLOGY)


def extra_faults(original: Scenario, stressed: StressedScenario) -> list[Fault]:
    return [f for f in stressed.scenario.faults if f not in original.faults]


# ------------------------------------------------------------------ the variant table


def test_variants_in_order_with_the_table_values() -> None:
    table = {
        name: (v.noise.relative_cv, v.noise.fraction_sd, v.noise.missing_prob, v.extra_faults)
        for name, v in STRESS_VARIANTS.items()
    }
    assert table == {
        "none": (0.03, 0.01, 0.002, 0),
        "noisy": (0.10, 0.03, 0.002, 0),
        "missing": (0.03, 0.01, 0.05, 0),
        "overlap": (0.03, 0.01, 0.002, 1),
        "combined": (0.10, 0.03, 0.05, 1),
    }
    assert list(STRESS_VARIANTS) == ["none", "noisy", "missing", "overlap", "combined"]
    assert all(v.name == name for name, v in STRESS_VARIANTS.items())


def test_variants_mapping_is_read_only() -> None:
    with pytest.raises(TypeError):
        STRESS_VARIANTS["calm"] = StressVariant("calm")  # type: ignore[index]


def test_none_reproduces_the_normal_run() -> None:
    stressed = stress(CRASH, "none", TOPOLOGY)
    assert stressed.scenario == CRASH
    assert stressed.config == EnvConfig(noise=NoiseConfig())
    assert stressed.variant == "none"


@pytest.mark.parametrize("name", ["noisy", "missing", "combined"])
def test_noise_variants_carry_their_noise(name: str) -> None:
    stressed = stress(CRASH, name, TOPOLOGY)
    assert stressed.config == EnvConfig(noise=STRESS_VARIANTS[name].noise)


@pytest.mark.parametrize("name", ["noisy", "missing"])
def test_noise_only_variants_keep_the_faults(name: str) -> None:
    assert stress(CRASH, name, TOPOLOGY).scenario == CRASH


def test_a_variant_object_works_as_well_as_its_name() -> None:
    custom = StressVariant("two_extra", extra_faults=2)
    stressed = stress(CRASH, custom, TOPOLOGY)
    assert stressed.variant == "two_extra"
    assert len(stressed.scenario.faults) == 3
    assert len({f.kind for f in stressed.scenario.faults}) == 3
    assert len({f.target for f in stressed.scenario.faults}) == 3


# ------------------------------------------------------------------ the overlapping fault


def test_overlap_adds_one_new_kind_on_a_new_target_that_overlaps() -> None:
    stressed = stress(CRASH, "overlap", TOPOLOGY)
    (extra,) = extra_faults(CRASH, stressed)
    first = CRASH.faults[0]
    assert extra.kind not in {f.kind for f in CRASH.faults}
    assert extra.target not in {f.target for f in CRASH.faults}
    assert 30 <= extra.onset - first.onset <= 89
    assert first.active_at(extra.onset) and extra.active_at(extra.onset)
    s = stressed.scenario
    assert (s.family, s.seed, s.horizon) == (CRASH.family, CRASH.seed, CRASH.horizon)
    assert [f.onset for f in s.faults] == sorted(f.onset for f in s.faults)


def test_overlap_and_combined_add_the_same_fault() -> None:
    for seed in TUNE_SEEDS:
        scenario = generate("hardware", seed, TOPOLOGY)
        overlap = stress(scenario, "overlap", TOPOLOGY)
        combined = stress(scenario, "combined", TOPOLOGY)
        assert overlap.scenario == combined.scenario
        assert overlap.config != combined.config


def test_deterministic_and_seed_dependent() -> None:
    assert stress(CRASH, "overlap", TOPOLOGY) == stress(CRASH, "overlap", TOPOLOGY)
    extras = {
        extra_faults(s, stress(s, "overlap", TOPOLOGY))[0]
        for s in (generate("crash", seed, TOPOLOGY) for seed in TUNE_SEEDS)
    }
    assert len(extras) == len(TUNE_SEEDS)  # every seed draws a different extra fault


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_and_variant_builds_on_the_tuning_seeds(family: str) -> None:
    for seed in TUNE_SEEDS:
        scenario = generate(family, seed, TOPOLOGY)
        for name in STRESS_VARIANTS:
            stressed = stress(scenario, name, TOPOLOGY)
            added = extra_faults(scenario, stressed)
            assert len(added) == STRESS_VARIANTS[name].extra_faults
            for extra in added:
                assert extra.kind not in {f.kind for f in scenario.faults}  # also for mixed
                assert extra.target not in {f.target for f in scenario.faults}
                if extra.duration is not None:
                    assert extra.onset + extra.duration < scenario.horizon


def test_stress_many_applies_one_variant_to_each() -> None:
    scenarios = [generate("flood", seed, TOPOLOGY) for seed in (100, 101, 102)]
    many = stress_many(scenarios, "combined", TOPOLOGY)
    assert many == [stress(s, "combined", TOPOLOGY) for s in scenarios]


def test_stressed_scenario_and_variant_are_frozen() -> None:
    stressed = stress(CRASH, "noisy", TOPOLOGY)
    with pytest.raises(dataclasses.FrozenInstanceError):
        stressed.variant = "none"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        STRESS_VARIANTS["noisy"].extra_faults = 2  # type: ignore[misc]


# ------------------------------------------------------------------ errors


def test_unknown_variant_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="calm"):
        stress(CRASH, "calm", TOPOLOGY)


@pytest.mark.parametrize("count", [-1, 3])
def test_extra_fault_count_outside_range_is_rejected(count: int) -> None:
    with pytest.raises(ValueError, match="extra_faults"):
        StressVariant("x", extra_faults=count)


def test_scenario_without_faults_is_rejected() -> None:
    empty = Scenario(family="crash", seed=1, horizon=600, faults=())
    with pytest.raises(ValueError, match="without faults"):
        stress(empty, "overlap", TOPOLOGY)


def test_no_target_left_is_rejected() -> None:
    every_target = sorted(TOPOLOGY.servers) + sorted(TOPOLOGY.sites) + sorted(TOPOLOGY.regions)
    crowded = Scenario(
        family="crash",
        seed=1,
        horizon=1800,
        faults=tuple(Fault(FaultKind.CRASH, target, 100, None, 0.5) for target in every_target),
    )
    with pytest.raises(ValueError, match="no target left"):
        stress(crowded, "overlap", TOPOLOGY)


def test_timed_extra_fault_past_the_horizon_is_rejected() -> None:
    # Find a scenario whose extra fault is timed, then cut the horizon just before it ends.
    for seed in range(200):
        scenario = generate("crash", seed, TOPOLOGY)
        (extra,) = extra_faults(scenario, stress(scenario, "overlap", TOPOLOGY))
        if extra.duration is not None:
            break
    else:  # pragma: no cover - the draw makes a timed kind very likely
        pytest.fail("no seed drew a timed extra fault")
    assert extra.duration is not None
    short = dataclasses.replace(scenario, horizon=extra.onset + extra.duration)
    with pytest.raises(ValueError, match="horizon"):
        stress(short, "overlap", TOPOLOGY)


# ------------------------------------------------------------------ real simulator runs


def missing_share(config: EnvConfig, ticks: int = 300) -> float:
    """Share of site and server readings that are ``None`` over a no-op run."""
    env = DnsEnv(TOPOLOGY, (), horizon=ticks + 1, seed=5, config=config)
    agent = NoOpAgent()
    agent.reset(TOPOLOGY)
    obs = env.reset()
    missing = total = 0
    while not env.done:
        obs = env.step(agent.act(obs))
        for reading in [*obs.sites.values(), *obs.servers.values()]:
            for f in dataclasses.fields(reading):
                value = getattr(reading, f.name)
                if f.name in ("announced", "weight"):
                    continue
                total += 1
                missing += value is None
    return missing / total


def test_missing_variant_really_drops_readings() -> None:
    assert 0.035 <= missing_share(stress(CRASH, "missing", TOPOLOGY).config) <= 0.065
    assert missing_share(stress(CRASH, "none", TOPOLOGY).config) < 0.01


@pytest.mark.parametrize("variant", list(STRESS_VARIANTS))
def test_baseline_runs_finish_under_every_variant(variant: str) -> None:
    stressed = stress(generate("crash", 100, TOPOLOGY), variant, TOPOLOGY)
    for name in ("noop", "rules"):
        env = simulate(stressed.scenario, make_agent(name), TOPOLOGY, config=stressed.config)
        share = env.truth.legit_failure_share()
        assert 0.0 <= share <= 1.0
        assert not math.isnan(share)
