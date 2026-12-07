"""Tests for the console's after-the-fact views: experiment results and agent comparisons."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest
from fastapi.testclient import TestClient

from sentinelops.api import app as app_module
from sentinelops.api.app import create_app
from sentinelops.api.evaluation import compare_agents, evaluation_summary
from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun, episodes, save_runs
from sentinelops.eval.harness import RunResult
from sentinelops.scenarios import Scenario
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.topology import default_topology

TOPO = default_topology()
EXTRA = {
    "sentinel": 0.0,
    "rules": 0.004,
    "rules_tuned": 0.003,
    "fixed_probes": 0.002,
    "local_forecast": 0.001,
}


def synthetic_runs(name: str) -> list[ExperimentRun]:
    """Runs where SentinelOps fails fewer queries than every other agent, on every seed."""
    runs = []
    for e in episodes(EXPERIMENTS[name], ["crash", "flood"], list(range(100, 106))):
        share = 0.001 * (e.seed % 5) + EXTRA[e.agent]
        result = RunResult(
            e.family, e.seed, e.agent, 1800, 1000.0, 1000.0 * share, share,
            MappingProxyType({}), 2, 2, 0, 0, 0, 3 if e.agent == "rules" else 1, "",
        )  # fmt: skip
        runs.append(ExperimentRun(e.condition, result))
    return runs


def _saved(tmp_path: Path, *names: str) -> Path:
    for name in names:
        save_runs(tmp_path / f"{name}.json", name, synthetic_runs(name))
    return tmp_path


def test_summary_has_one_section_per_saved_comparison(tmp_path: Path) -> None:
    summary = evaluation_summary(_saved(tmp_path, "headline", "stress", "ablations", "presets"))
    assert [s.name for s in summary.sections] == ["headline", "stress", "ablations"]
    headline = summary.sections[0]
    assert [r.label for r in headline.rows] == ["crash", "flood", "all"]
    overall = headline.rows[-1]
    assert (overall.candidate, overall.baseline, overall.n) == ("sentinel", "rules", 12)
    assert overall.difference == pytest.approx(-0.004)
    assert overall.better == 12 and overall.worse == 0
    assert [r.label for r in summary.sections[1].rows] == ["none", "noisy", "missing", "combined"]
    assert [r.baseline for r in summary.sections[2].rows] == ["fixed_probes", "local_forecast"]
    assert len(summary.presets) == 10
    rules = next(p for p in summary.presets if p.agent == "rules")
    assert rules.approvals == 3.0


def test_summary_leaves_out_missing_experiments(tmp_path: Path) -> None:
    summary = evaluation_summary(_saved(tmp_path, "ablations"))
    assert [s.name for s in summary.sections] == ["ablations"]
    assert summary.presets == []
    assert evaluation_summary(tmp_path / "nothing").sections == []


def test_compare_agents_draws_every_agent_over_the_same_ticks() -> None:
    crash = Fault(FaultKind.CRASH, "lon-1", 200, None, 1.0)
    scenario = Scenario("crash", 0, 500, (crash,))
    noop, rules = compare_agents(scenario, TOPO, None, agents=("noop", "rules"))
    assert noop["ticks"] == rules["ticks"]
    assert noop["agent"] == "noop" and rules["agent"] == "rules"
    assert rules["phases"]["during"] < noop["phases"]["during"]  # type: ignore[index]


def test_evaluation_endpoint(tmp_path: Path) -> None:
    runs = _saved(tmp_path, "headline")
    body = TestClient(create_app(topology=TOPO, runs_dir=runs)).get("/api/evaluation").json()
    assert body["sections"][0]["rows"][-1]["label"] == "all"
    empty = TestClient(create_app(topology=TOPO)).get("/api/evaluation").json()
    assert empty == {"source": "", "sections": [], "presets": []}


def test_compare_endpoint_checks_the_family_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake(scenario: Scenario, topology: object, models: object) -> list[dict[str, object]]:
        calls.append(scenario.seed)
        return [{"agent": "noop"}]

    monkeypatch.setattr(app_module, "compare_agents", fake)
    client = TestClient(create_app(topology=TOPO, models=object()))  # type: ignore[arg-type]
    assert client.get("/api/compare?family=meteor&seed=1").status_code == 422
    assert client.get("/api/compare?family=crash&seed=1").json() == [{"agent": "noop"}]
    assert client.get("/api/compare?family=crash&seed=1").status_code == 200
    assert calls == [1]
