"""Paired comparison of two agents with bootstrap confidence intervals.

Both agents run on the same scenarios (same family and seed, so the same
fault, demand and monitoring noise). The fair comparison is therefore
*paired*: for each scenario, take the candidate's value minus the baseline's,
and ask how large the mean of those differences is.

The uncertainty of that mean is estimated with the percentile bootstrap:
resample the scenarios with replacement many times, recompute the mean
difference each time, and read the 2.5th and 97.5th percentiles. This makes no
assumption about the shape of the differences, which matters here: most
scenarios differ by almost nothing and a few by a lot. An interval that does
not contain 0 means the difference is unlikely to be luck of the seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from sentinelops.eval.harness import RunResult

DEFAULT_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95

ALL_FAMILIES = "all"
"""Label of the comparison over every scenario together."""

METRICS: Mapping[str, Callable[[RunResult], float]] = MappingProxyType(
    {
        "failure_share": lambda r: r.legit_failure_share,
        "failed_queries": lambda r: r.legit_failed,
        "actions_issued": lambda r: float(r.actions_issued),
        "actions_failed": lambda r: float(r.actions_failed),
        "approvals": lambda r: float(r.approvals_requested),
    }
)
"""Per-run metrics that can be compared, by name; lower is better for all of them."""


@dataclass(frozen=True, slots=True)
class PairedDifference:
    """Mean of ``candidate - baseline`` over paired runs, with its confidence interval.

    Attributes:
        n: Pairs compared.
        candidate_mean: Mean of the candidate's values.
        baseline_mean: Mean of the baseline's values.
        mean_difference: ``candidate_mean - baseline_mean`` (negative: the
            candidate is lower).
        low: Lower end of the bootstrap confidence interval of the difference.
        high: Upper end.
        better: Pairs where the candidate is lower.
        worse: Pairs where the candidate is higher.
    """

    n: int
    candidate_mean: float
    baseline_mean: float
    mean_difference: float
    low: float
    high: float
    better: int
    worse: int

    @property
    def significant(self) -> bool:
        """Whether the interval excludes 0."""
        return self.low > 0.0 or self.high < 0.0


def paired_bootstrap(
    candidate: npt.ArrayLike,
    baseline: npt.ArrayLike,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> PairedDifference:
    """Percentile-bootstrap interval of the mean paired difference.

    Args:
        candidate: One value per scenario.
        baseline: The value on the same scenarios, in the same order.
        resamples: Bootstrap resamples.
        confidence: Coverage of the interval, in (0, 1).
        seed: Seed of the resampling, so the interval is reproducible.

    Raises:
        ValueError: If the inputs are empty, differ in length, or a setting is
            out of range.
    """
    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"candidate and baseline must be 1-D of equal length: {a.shape} {b.shape}")
    if a.size == 0:
        raise ValueError("nothing to compare")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    diff = a - b
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(resamples, diff.size))].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return PairedDifference(
        n=int(diff.size),
        candidate_mean=float(a.mean()),
        baseline_mean=float(b.mean()),
        mean_difference=float(diff.mean()),
        low=float(low),
        high=float(high),
        better=int((diff < 0).sum()),
        worse=int((diff > 0).sum()),
    )


def compare(
    results: Iterable[RunResult],
    candidate: str,
    baseline: str,
    metric: str = "failure_share",
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> dict[str, PairedDifference]:
    """Compare two agents on every scenario both of them ran.

    Runs are paired by (family, seed). Scenarios only one agent ran are left out.

    Args:
        results: Runs of both agents (others are ignored).
        candidate: Name of the agent being judged.
        baseline: Name of the agent it is judged against.
        metric: A key of :data:`METRICS`.
        resamples: Bootstrap resamples.
        confidence: Coverage of the intervals.
        seed: Seed of the resampling.

    Returns:
        One difference per family (in the order families first appear), then
        :data:`ALL_FAMILIES` over every pair.

    Raises:
        ValueError: If the two agents are the same, the metric is unknown,
            they share no scenario, or an agent ran the same scenario twice.
    """
    if candidate == baseline:
        raise ValueError("the candidate and the baseline must be different agents")
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; valid metrics: {', '.join(METRICS)}")
    value = METRICS[metric]
    runs: dict[str, dict[tuple[str, int], float]] = {candidate: {}, baseline: {}}
    for result in results:
        if result.agent in runs:
            key = (result.family, result.seed)
            if key in runs[result.agent]:
                raise ValueError(f"{result.agent} ran {result.family} seed {result.seed} twice")
            runs[result.agent][key] = value(result)
    keys = [key for key in runs[candidate] if key in runs[baseline]]
    if not keys:
        raise ValueError(f"{candidate} and {baseline} share no scenario")
    groups: dict[str, list[tuple[str, int]]] = {}
    for key in keys:
        groups.setdefault(key[0], []).append(key)
    groups[ALL_FAMILIES] = keys

    def paired(group: Sequence[tuple[str, int]]) -> PairedDifference:
        return paired_bootstrap(
            [runs[candidate][key] for key in group],
            [runs[baseline][key] for key in group],
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )

    return {family: paired(group) for family, group in groups.items()}


def format_comparison(
    differences: Mapping[str, PairedDifference],
    candidate: str,
    baseline: str,
    *,
    percent: bool = True,
) -> str:
    """Fixed-width table of :func:`compare`'s result, one row per family.

    Args:
        differences: The result of :func:`compare`.
        candidate: Name of the candidate (column title).
        baseline: Name of the baseline (column title).
        percent: Show values as percentages (for shares); otherwise as numbers.
    """

    def show(x: float, signed: bool = False) -> str:
        sign = "+" if signed else ""
        return f"{x:{sign}.2%}" if percent else f"{x:{sign}.2f}"

    rows = {
        family: (
            show(d.candidate_mean),
            show(d.baseline_mean),
            show(d.mean_difference, True),
            f"[{show(d.low, True)}, {show(d.high, True)}]",
        )
        for family, d in differences.items()
    }
    width = max(len("family"), *(len(family) for family in rows))
    names = (candidate, baseline, "difference", "interval")
    cols = [max(len(name), *(len(row[i]) for row in rows.values())) for i, name in enumerate(names)]
    cells = "  ".join(f"{name:>{col}}" for name, col in zip(names, cols, strict=True))
    title = f"{'family':<{width}}  {'n':>4}  {cells}  better/worse"
    lines = [title, "-" * len(title)]
    for family, d in differences.items():
        cells = "  ".join(f"{cell:>{col}}" for cell, col in zip(rows[family], cols, strict=True))
        mark = "*" if d.significant else " "
        lines.append(f"{family:<{width}}  {d.n:>4}  {cells}{mark} {d.better:>4}/{d.worse:<4}")
    lines.append("* the interval excludes 0: the difference is unlikely to be luck of the seeds")
    return "\n".join(lines)
