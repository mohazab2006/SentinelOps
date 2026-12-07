"""Tests for the report's experiments: episode lists, shared runs, saving and loading."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from sentinelops.eval import experiments, presets
from sentinelops.eval.experiments import (
    EXPERIMENTS,
    Episode,
    ExperimentRun,
    episodes,
    load_runs,
    run_episode,
    run_experiments,
    save_runs,
)
from sentinelops.eval.harness import RunResult, make_agent
from sentinelops.eval.harness import run_episode as harness_episode
from sentinelops.policy.presets import Preset
from sentinelops.scenarios import generate
from sentinelops.sim.topology import default_topology


def _result(episode: Episode) -> RunResult:
    share = 0.01 * (episode.seed % 7) + (0.002 if episode.agent == "rules" else 0.0)
    return RunResult(
        family=episode.family,
        seed=episode.seed,
        agent=episode.agent,
        horizon=1800,
        legit_offered=1000.0,
        legit_failed=1000.0 * share,
        legit_failure_share=share,
        failed_by_cause=MappingProxyType({"overload": 1000.0 * share}),
        actions_issued=2,
        actions_succeeded=2,
        actions_failed=0,
        actions_blocked=0,
        actions_rejected=0,
        approvals_requested=1 if episode.preset else 0,
        event_digest=f"{episode}",
    )


def test_every_experiment_runs_its_agents_on_every_condition_and_scenario() -> None:
    stress = EXPERIMENTS["stress"]
    listed = episodes(stress, ["crash", "flood"], [100, 101])
    assert len(listed) == len(stress.conditions) * 2 * 2 * len(stress.agents)
    assert listed[:4] == [
        Episode("none", "crash", 100, "sentinel"),
        Episode("none", "crash", 100, "rules"),
        Episode("none", "crash", 100, "rules_tuned"),
        Episode("none", "crash", 101, "sentinel"),
    ]
    assert all(e.preset for e in episodes(EXPERIMENTS["presets"], ["crash"], [100]))
    assert EXPERIMENTS["presets"].conditions == tuple(Preset)
    for experiment in EXPERIMENTS.values():  # the first agent is the one compared against
        assert experiment.agents[0] == "sentinel"


def test_shared_episodes_run_once_and_each_experiment_is_reported_when_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches: list[list[Episode]] = []

    def fake_run(
        fn: Callable[[Episode], RunResult],
        jobs: Sequence[Episode],
        agents: Iterable[str],
        **kwargs: Any,
    ) -> list[RunResult]:
        assert fn is run_episode
        assert set(agents) == {job.agent for job in jobs}  # models only for what runs
        batches.append(list(jobs))
        return [_result(job) for job in jobs]

    monkeypatch.setattr(experiments, "run_with_models", fake_run)
    finished: list[str] = []
    out = run_experiments(
        ["headline", "stress", "ablations"],
        ["crash"],
        [100, 101],
        done=lambda name, runs: finished.append(name),
    )
    assert finished == ["headline", "stress", "ablations"]
    assert [len(batch) for batch in batches] == [4, 20, 4]  # "none" runs are reused
    assert {e.agent for e in batches[1] if e.condition == "none"} == {"rules_tuned"}
    assert {e.agent for e in batches[2]} == {"fixed_probes", "local_forecast"}
    batches.clear()
    run_experiments(["headline", "headline"], ["crash"], [100])
    assert [len(batch) for batch in batches] == [2, 0]  # all reused: nothing left to run
    headline = [run.result for run in out["headline"]]
    stress_none = [r.result for r in out["stress"] if r.condition == "none"]
    assert [r for r in stress_none if r.agent != "rules_tuned"] == headline
    sentinel = [r for r in headline if r.agent == "sentinel"]
    assert [run.result for run in out["ablations"] if run.result.agent == "sentinel"] == sentinel
    with pytest.raises(ValueError, match="unknown experiment"):
        run_experiments(["nope"], ["crash"], [100])


def test_progress_is_reported_per_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(fn: Any, jobs: Sequence[Episode], agents: Any, **kwargs: Any) -> list[Any]:
        kwargs["progress"](len(jobs), len(jobs))
        return [_result(job) for job in jobs]

    monkeypatch.setattr(experiments, "run_with_models", fake_run)
    seen: list[tuple[str, int, int]] = []
    run_experiments(["headline"], ["crash"], [100], progress=lambda *p: seen.append(p))
    assert seen == [("headline", 2, 2)]


def test_a_stress_episode_is_the_normal_run_when_unstressed() -> None:
    topology = default_topology()
    scenario = generate("crash", 100, topology)
    expected = harness_episode(scenario, make_agent("rules"), topology)
    assert run_episode(Episode("none", "crash", 100, "rules")) == expected
    combined = run_episode(Episode("combined", "crash", 100, "rules"))  # adds a fault
    assert combined.legit_failed != expected.legit_failed


def test_a_preset_episode_is_the_preset_experiments_run() -> None:
    topology = default_topology()
    scenario = generate("crash", 100, topology)
    job = presets.PresetJob(scenario, "rules", Preset.CONSERVATIVE)
    expected = presets.run_job(job, topology).result
    assert run_episode(Episode("conservative", "crash", 100, "rules", preset=True)) == expected


def test_saved_runs_load_back_equal(tmp_path: Path) -> None:
    runs = [
        ExperimentRun(e.condition, _result(e))
        for e in episodes(EXPERIMENTS["stress"], ["crash"], [100])
    ]
    path = tmp_path / "nested" / "stress.json"
    save_runs(path, "stress", runs)
    name, loaded = load_runs(path)
    assert name == "stress"
    assert loaded == runs
    assert isinstance(loaded[0].result.failed_by_cause, MappingProxyType)
