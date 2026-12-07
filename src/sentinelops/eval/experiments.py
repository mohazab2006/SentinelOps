"""The experiments behind the report: run them, save their runs, read them back.

Every experiment runs every scenario family on the same seeds:

* ``headline`` - SentinelOps against the rules baseline, normal conditions.
* ``stress`` - the same two agents under each stress variant: noisy readings,
  missing readings, and both plus an overlapping fault
  (:mod:`sentinelops.scenarios.stress`).
* ``ablations`` - SentinelOps against each of its ablations
  (:mod:`sentinelops.baselines.ablations`).
* ``presets`` - both agents under each autonomy preset, with a scripted
  operator who answers every approval request after two minutes
  (:mod:`sentinelops.eval.presets`).
* ``baseline`` - SentinelOps against the rules baseline with its thresholds
  tuned on the tuning split (:mod:`sentinelops.baselines.tuning`), the
  untuned rules and doing nothing, with how long faults took to clear and
  how many actions each agent took.

An episode is fixed by its condition (a stress variant or a preset), family,
seed and agent, and experiments that need the same episode share one run: the
``none`` runs of ``stress`` and ``ablations`` are the ``headline`` runs. The
runs of each experiment are saved as JSON, so the figures can be drawn again
without running anything.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from sentinelops.eval import presets
from sentinelops.eval.harness import RunResult, simulate, summarize
from sentinelops.eval.runner import new_agent, run_with_models
from sentinelops.policy.presets import Preset
from sentinelops.scenarios import generate
from sentinelops.scenarios.stress import stress
from sentinelops.sim.topology import default_topology


@dataclass(frozen=True, slots=True)
class Experiment:
    """Which agents run under which conditions.

    Attributes:
        name: The experiment's name.
        agents: Agent names; the first is the one the others are compared with.
        conditions: Stress-variant names, or preset names if ``presets``.
        presets: Whether the conditions are autonomy presets.
    """

    name: str
    agents: tuple[str, ...]
    conditions: tuple[str, ...]
    presets: bool = False


EXPERIMENTS: Mapping[str, Experiment] = MappingProxyType(
    {
        "headline": Experiment("headline", ("sentinel", "rules"), ("none",)),
        "stress": Experiment(
            "stress",
            ("sentinel", "rules", "rules_tuned"),
            ("none", "noisy", "missing", "combined"),
        ),
        "ablations": Experiment(
            "ablations", ("sentinel", "fixed_probes", "local_forecast"), ("none",)
        ),
        "presets": Experiment("presets", ("sentinel", "rules"), tuple(Preset), presets=True),
        "baseline": Experiment("baseline", ("sentinel", "rules_tuned", "rules", "noop"), ("none",)),
    }
)
"""The report's experiments, in the order they are run."""


@dataclass(frozen=True, slots=True)
class Episode:
    """One run to do: small, so it is cheap to send to a worker.

    Attributes:
        condition: Stress-variant name, or preset name if ``preset``.
        family: Scenario family.
        seed: Scenario seed.
        agent: Agent name.
        preset: Whether ``condition`` is an autonomy preset.
    """

    condition: str
    family: str
    seed: int
    agent: str
    preset: bool = False


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    """One scored run of an experiment.

    Attributes:
        condition: The stress variant or preset it ran under.
        result: The scored run.
    """

    condition: str
    result: RunResult


def episodes(
    experiment: Experiment, families: Sequence[str], seeds: Sequence[int]
) -> list[Episode]:
    """Every episode of ``experiment``: condition, then scenario, then agent."""
    return [
        Episode(condition, family, seed, agent, experiment.presets)
        for condition in experiment.conditions
        for family in families
        for seed in seeds
        for agent in experiment.agents
    ]


def run_episode(episode: Episode) -> RunResult:
    """Run one episode on the default topology with a fresh agent."""
    topology = default_topology()
    scenario = generate(episode.family, episode.seed, topology)
    agent = new_agent(episode.agent)
    if episode.preset:
        job = presets.PresetJob(scenario, episode.agent, Preset(episode.condition))
        return presets.run_job(job, topology, agent).result
    stressed = stress(scenario, episode.condition, topology)
    env = simulate(stressed.scenario, agent, topology, config=stressed.config)
    return summarize(stressed.scenario, episode.agent, env)


def run_experiments(
    names: Iterable[str],
    families: Sequence[str],
    seeds: Sequence[int],
    *,
    workers: int | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    done: Callable[[str, list[ExperimentRun]], None] | None = None,
) -> dict[str, list[ExperimentRun]]:
    """Run experiments one after the other; an episode already run is not run again.

    Args:
        names: Keys of :data:`EXPERIMENTS`.
        families: Scenario families.
        seeds: Seeds per family.
        workers: Processes (see :func:`~sentinelops.eval.runner.run_parallel`).
        progress: Called with ``(experiment, done, total)`` as its new runs finish.
        done: Called with each experiment's runs as soon as it is complete, e.g.
            to save them before the next experiment starts.

    Returns:
        Each experiment's runs, in :func:`episodes` order.

    Raises:
        ValueError: If an experiment name is unknown.
    """
    chosen = [_experiment(name) for name in names]
    finished: dict[Episode, RunResult] = {}
    out: dict[str, list[ExperimentRun]] = {}
    for experiment in chosen:
        wanted = episodes(experiment, families, seeds)
        todo = list(dict.fromkeys(e for e in wanted if e not in finished))
        report = None if progress is None else _named(progress, experiment.name)
        agents = {e.agent for e in todo}  # nothing left to run fits no models
        results = run_with_models(run_episode, todo, agents, workers=workers, progress=report)
        finished.update(zip(todo, results, strict=True))
        out[experiment.name] = [ExperimentRun(e.condition, finished[e]) for e in wanted]
        if done is not None:
            done(experiment.name, out[experiment.name])
    return out


def _experiment(name: str) -> Experiment:
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}; valid: {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def _named(progress: Callable[[str, int, int], None], name: str) -> Callable[[int, int], None]:
    return lambda finished, total: progress(name, finished, total)


def save_runs(path: Path, experiment: str, runs: Iterable[ExperimentRun]) -> None:
    """Write an experiment's runs to ``path`` as JSON (parent folders are created)."""
    rows = []
    for run in runs:
        row: dict[str, Any] = {"condition": run.condition}
        for field in dataclasses.fields(RunResult):
            value = getattr(run.result, field.name)
            row[field.name] = dict(value) if isinstance(value, Mapping) else value
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"experiment": experiment, "runs": rows}, indent=1) + "\n", encoding="utf-8"
    )


def load_runs(path: Path) -> tuple[str, list[ExperimentRun]]:
    """Read runs written by :func:`save_runs`: the experiment's name and its runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = []
    for row in data["runs"]:
        condition = row.pop("condition")
        row["failed_by_cause"] = MappingProxyType(row["failed_by_cause"])
        runs.append(ExperimentRun(condition, RunResult(**row)))
    return str(data["experiment"]), runs
