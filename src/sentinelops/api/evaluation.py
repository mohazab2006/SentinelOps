"""After-the-fact views for the console: experiment results and incident comparisons.

Unlike a live run, these show ground truth (the share of legitimate queries
that failed), the same numbers the report uses. They describe runs that are
already over, so they cannot help an agent.

- :func:`evaluation_summary` reads the runs saved by ``sentinelops experiment``
  and computes the paired comparisons the report's figures show.
- :func:`compare_agents` replays one scenario with several agents and cuts out
  the window around its incident (:mod:`sentinelops.eval.incident_data`), so the
  console can draw the agents' failure rates on the same ticks.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from pathlib import Path

from sentinelops.agent.sentinel import SentinelAgent, SentinelModels
from sentinelops.api.schemas import Evaluation, EvaluationRow, EvaluationSection, PresetRow
from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun, load_runs
from sentinelops.eval.figures import results
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.eval.incident_data import Recorder, incident_series
from sentinelops.eval.stats import PairedDifference, compare
from sentinelops.scenarios import Scenario
from sentinelops.sim.topology import Topology

COMPARED_AGENTS = ("noop", "rules", "sentinel")
"""Agents :func:`compare_agents` replays by default: nobody, the baseline, SentinelOps."""


def _row(label: str, candidate: str, baseline: str, diff: PairedDifference) -> EvaluationRow:
    return EvaluationRow(
        label=label,
        candidate=candidate,
        baseline=baseline,
        n=diff.n,
        candidate_mean=diff.candidate_mean,
        baseline_mean=diff.baseline_mean,
        difference=diff.mean_difference,
        low=diff.low,
        high=diff.high,
        better=diff.better,
        worse=diff.worse,
    )


def _load(runs_dir: Path, name: str) -> list[ExperimentRun] | None:
    path = runs_dir / f"{name}.json"
    return load_runs(path)[1] if path.is_file() else None


def evaluation_summary(runs_dir: Path) -> Evaluation:
    """Summarise the saved experiments in ``runs_dir`` (``results/<split>/runs``).

    Experiments whose runs are missing are left out; with none at all, the
    result has no sections (the console then says how to produce them).
    """
    sections: list[EvaluationSection] = []
    headline = _load(runs_dir, "headline")
    if headline is not None:
        by_family = compare(results(headline, "none"), "sentinel", "rules")
        rows = [_row(key, "sentinel", "rules", diff) for key, diff in by_family.items()]
        sections.append(EvaluationSection(name="headline", title="SentinelOps vs rules", rows=rows))
    stress = _load(runs_dir, "stress")
    if stress is not None:
        rows = [
            _row(
                str(c), "sentinel", "rules", compare(results(stress, c), "sentinel", "rules")["all"]
            )
            for c in EXPERIMENTS["stress"].conditions
        ]
        sections.append(EvaluationSection(name="stress", title="Under stress", rows=rows))
    ablations = _load(runs_dir, "ablations")
    if ablations is not None:
        runs = results(ablations, "none")
        rows = [
            _row(b, "sentinel", b, compare(runs, "sentinel", b)["all"])
            for b in EXPERIMENTS["ablations"].agents
            if b != "sentinel"
        ]
        sections.append(EvaluationSection(name="ablations", title="Ablations", rows=rows))
    presets: list[PresetRow] = []
    preset_runs = _load(runs_dir, "presets")
    if preset_runs is not None:
        for condition in EXPERIMENTS["presets"].conditions:
            for agent in EXPERIMENTS["presets"].agents:
                chosen = [r for r in results(preset_runs, condition) if r.agent == agent]
                if chosen:
                    presets.append(
                        PresetRow(
                            preset=str(condition),
                            agent=agent,
                            failure_share=statistics.fmean(r.legit_failure_share for r in chosen),
                            approvals=statistics.fmean(r.approvals_requested for r in chosen),
                        )
                    )
    return Evaluation(source=str(runs_dir), sections=sections, presets=presets)


def compare_agents(
    scenario: Scenario,
    topology: Topology,
    models: SentinelModels | None,
    agents: Sequence[str] = COMPARED_AGENTS,
) -> list[dict[str, object]]:
    """Replay ``scenario`` with each agent; return each incident window as plain data.

    The window depends on the scenario only, so every agent's series covers the
    same ticks (see :func:`~sentinelops.eval.incident_data.incident_series`).

    Raises:
        ValueError: If the scenario has no faults (nothing to compare).
    """
    out = []
    for name in agents:
        agent = SentinelAgent(models) if name == "sentinel" else make_agent(name)
        recorder = Recorder(agent)
        env = simulate(scenario, recorder, topology)
        series = incident_series(scenario, env, recorder.observations, name, topology)
        out.append(series.to_data())
    return out
