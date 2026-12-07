"""Tuning the rules baseline, so SentinelOps is compared with a fair opponent.

SentinelOps' settings were chosen on the tuning seeds. A comparison with a
runbook whose thresholds were never tuned would flatter it, so the runbook gets
the same treatment: :func:`tune` scores threshold settings on the tuning seeds
and keeps the one with the fewest failed legitimate queries. The search is a
one-at-a-time sweep around the defaults (each threshold moved down and up while
the others stay put), followed by one combined setting that takes every move
that helped. The winner is frozen in :data:`TUNED_THRESHOLDS` and run as the
``rules_tuned`` agent on the held-out test split, never tuned there.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from sentinelops.baselines.rules_agent import RuleBasedAgent, RuleThresholds
from sentinelops.eval.harness import simulate, summarize
from sentinelops.eval.runner import run_parallel
from sentinelops.scenarios import Scenario, generate
from sentinelops.sim.topology import default_topology

DEFAULT = RuleThresholds()
"""The runbook's hand-set starting point."""

MOVES: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "fail_ratio": (0.02, 0.10),
        "loss": (0.05, 0.20),
        "qps_factor": (1.5, 4.0),
        "sustain_ticks": (5, 30),
        "restore_after_ticks": (120, 600),
        "max_restarts": (1, 3),
        "mem_high": (0.4, 0.6),
    }
)
"""Each threshold's lower and higher value tried in the sweep."""

TUNED_THRESHOLDS = RuleThresholds(
    fail_ratio=0.02,
    loss=0.2,
    qps_factor=4.0,
    sustain_ticks=30,
    restore_after_ticks=120,
    max_restarts=1,
    mem_high=0.5,
)
"""The runbook's thresholds after :func:`tune` on the whole tuning split (seeds 100-139).

``sentinelops tune-baseline`` picked the combined setting: 1.49% of legitimate
queries failed against 1.79% for the default. Most of the gain is rate-limiting
only well above normal traffic (``qps_factor`` 4.0: -0.24 points alone) and
restoring withdrawn sites sooner (``restore_after_ticks`` 120: -0.18).
"""


def sweep() -> dict[str, RuleThresholds]:
    """The default setting and every one-threshold move of :data:`MOVES`, by name."""
    settings = {"default": DEFAULT}
    for name, values in MOVES.items():
        for value in values:
            kind = type(getattr(DEFAULT, name))
            settings[f"{name}={value}"] = dataclasses.replace(DEFAULT, **{name: kind(value)})
    return settings


@dataclass(frozen=True, slots=True)
class TuningJob:
    """One runbook setting on one scenario (picklable, for a worker process)."""

    scenario: Scenario
    thresholds: RuleThresholds


def run_tuning_job(job: TuningJob) -> float:
    """The share of legitimate queries the runbook fails on the job's scenario."""
    agent = RuleBasedAgent(job.thresholds)
    env = simulate(job.scenario, agent, default_topology())
    return summarize(job.scenario, agent.name, env).legit_failure_share


@dataclass(frozen=True, slots=True)
class TuningRow:
    """One scored setting.

    Attributes:
        name: ``"default"``, ``"threshold=value"`` or ``"combined"``.
        thresholds: The setting.
        mean_share: Mean share of legitimate queries failed over the scenarios.
    """

    name: str
    thresholds: RuleThresholds
    mean_share: float


def _score(
    settings: Mapping[str, RuleThresholds],
    scenarios: Sequence[Scenario],
    workers: int | None,
    progress: Callable[[int, int], None] | None,
) -> list[TuningRow]:
    jobs = [TuningJob(s, t) for t in settings.values() for s in scenarios]
    shares = run_parallel(run_tuning_job, jobs, workers=workers, progress=progress)
    n = len(scenarios)
    return [
        TuningRow(name, thresholds, sum(shares[i * n : (i + 1) * n]) / n)
        for i, (name, thresholds) in enumerate(settings.items())
    ]


def combine(rows: Sequence[TuningRow]) -> RuleThresholds:
    """The default with every one-threshold move that beat it, the best move per threshold."""
    baseline = next(r for r in rows if r.name == "default").mean_share
    best: dict[str, tuple[float, Any]] = {}  # threshold -> (mean share, its value)
    for row in rows:
        name, _, _ = row.name.partition("=")
        better = name in MOVES and row.mean_share < baseline
        if better and (name not in best or row.mean_share < best[name][0]):
            best[name] = (row.mean_share, getattr(row.thresholds, name))
    return dataclasses.replace(DEFAULT, **{name: value for name, (_, value) in best.items()})


def tune(
    families: Sequence[str],
    seeds: Sequence[int],
    *,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[TuningRow]:
    """Score the sweep and the combined setting on every (family, seed); best first.

    Args:
        families: Scenario families.
        seeds: Seeds per family (the tuning split, never the test split).
        workers: Processes (see :func:`~sentinelops.eval.runner.run_parallel`).
        progress: Called with ``(done, total)`` as runs finish, per round.

    Returns:
        Every scored setting, lowest mean failure share first.
    """
    topology = default_topology()
    scenarios = [generate(f, s, topology) for f in families for s in seeds]
    rows = _score(sweep(), scenarios, workers, progress)
    combined = combine(rows)
    if combined != DEFAULT:
        rows += _score({"combined": combined}, scenarios, workers, progress)
    return sorted(rows, key=lambda r: r.mean_share)


def format_tuning(rows: Sequence[TuningRow]) -> str:
    """A table of the scored settings and the change from the default, best first."""
    default = next(r for r in rows if r.name == "default").mean_share
    lines = [f"{'setting':<28}{'mean failed':>12}{'vs default':>12}", "-" * 52]
    for row in rows:
        lines.append(
            f"{row.name:<28}{row.mean_share:>11.2%}{(row.mean_share - default) * 100:>+11.2f}"
        )
    lines.append(f"best: {rows[0].name} -> {rows[0].thresholds}")
    return "\n".join(lines)


class TunedRuleAgent(RuleBasedAgent):
    """The rules baseline with its tuned thresholds (:data:`TUNED_THRESHOLDS`)."""

    name = "rules_tuned"

    def __init__(self) -> None:
        """Create the agent with :data:`TUNED_THRESHOLDS`."""
        super().__init__(TUNED_THRESHOLDS)
