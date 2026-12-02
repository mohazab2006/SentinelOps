"""Tests for the parallel episode runner."""

from __future__ import annotations

import pickle
from types import MappingProxyType

import pytest

from sentinelops.eval import runner
from sentinelops.eval.harness import make_agent, run_episode
from sentinelops.eval.runner import Job, comparison_jobs, run_jobs, run_parallel
from sentinelops.scenarios import generate
from sentinelops.sim.topology import default_topology

HORIZON = 1601  # the shortest horizon every scenario family accepts


def test_comparison_jobs_go_scenario_by_scenario() -> None:
    topology = default_topology()
    a, b = (generate("crash", seed, topology, HORIZON) for seed in (0, 1))
    jobs = comparison_jobs([a, b], ["rules", "noop"])
    assert [(job.scenario.seed, job.agent) for job in jobs] == [
        (0, "rules"),
        (0, "noop"),
        (1, "rules"),
        (1, "noop"),
    ]
    assert all(job.config is None for job in jobs)


def test_parallel_runs_are_identical_to_serial_runs() -> None:
    topology = default_topology()
    scenarios = [generate(family, 0, topology, HORIZON) for family in ("crash", "flood")]
    jobs = comparison_jobs(scenarios, ["rules", "noop"])
    parallel = run_jobs(jobs, workers=2)
    serial = [run_episode(job.scenario, make_agent(job.agent), topology) for job in jobs]
    assert parallel == serial  # same order, same numbers, same event-log digests


def test_run_parallel_keeps_job_order_and_reports_progress() -> None:
    seen: list[tuple[int, int]] = []
    # the function must be importable by the workers: a builtin is
    assert run_parallel(abs, [-3, 1, -2], workers=2, progress=lambda *p: seen.append(p)) == [
        3,
        1,
        2,
    ]
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert run_parallel(abs, [], workers=4) == []
    with pytest.raises(TypeError):  # a failing job fails the whole run
        run_parallel(abs, [1, "x", 2], workers=2)
    with pytest.raises(ValueError, match="workers"):
        run_parallel(abs, [1], workers=0)


def test_models_are_only_fitted_when_sentinel_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise AssertionError("models fitted for agents that do not need them")

    monkeypatch.setattr(runner, "default_models", fail)
    job = Job(generate("crash", 0, default_topology(), HORIZON), "noop")
    assert run_jobs([job], workers=1)[0].agent == "noop"


def test_read_only_mappings_survive_pickling() -> None:
    topology = default_topology()
    copy = pickle.loads(pickle.dumps(topology))
    assert copy == topology
    assert isinstance(copy.servers, MappingProxyType)
    result = run_episode(generate("crash", 0, topology, HORIZON), make_agent("noop"), topology)
    assert pickle.loads(pickle.dumps(result)) == result


@pytest.mark.parametrize(
    ("agent", "needs"),
    [
        ("noop", False),
        ("rules", False),
        ("sentinel", True),
        ("fixed_probes", True),
        ("local_forecast", True),
    ],
)
def test_sentinelops_and_its_ablations_get_the_shared_models(agent: str, needs: bool) -> None:
    assert runner.uses_models(agent) is needs


def test_an_ablation_runs_with_the_models_sent_to_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = object()
    built: list[object] = []

    class Recorder:
        def __init__(self, models: object) -> None:
            built.append(models)

    monkeypatch.setattr(runner, "_worker_models", sent)
    monkeypatch.setattr(runner, "agent_class", lambda name: Recorder)
    monkeypatch.setattr(runner, "uses_models", lambda name: True)
    monkeypatch.setattr(runner, "simulate", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "summarize", lambda scenario, name, env: name)
    job = Job(generate("crash", 0, default_topology(), HORIZON), "fixed_probes")
    assert runner.run_job(job) == "fixed_probes"  # type: ignore[comparison-overlap]
    assert built == [sent]
