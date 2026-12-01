"""Tests for the paired bootstrap comparison."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

from sentinelops.eval.harness import RunResult
from sentinelops.eval.stats import (
    ALL_FAMILIES,
    PairedDifference,
    compare,
    format_comparison,
    paired_bootstrap,
)


def result(agent: str, family: str, seed: int, share: float, actions: int = 0) -> RunResult:
    return RunResult(
        family=family,
        seed=seed,
        agent=agent,
        horizon=100,
        legit_offered=1000.0,
        legit_failed=1000.0 * share,
        legit_failure_share=share,
        failed_by_cause=MappingProxyType({}),
        actions_issued=actions,
        actions_succeeded=actions,
        actions_failed=0,
        actions_blocked=0,
        actions_rejected=0,
        approvals_requested=0,
        event_digest="",
    )


def test_a_constant_difference_has_a_zero_width_interval() -> None:
    d = paired_bootstrap([0.1, 0.2, 0.3], [0.3, 0.4, 0.5])
    assert d == PairedDifference(
        n=3,
        candidate_mean=pytest.approx(0.2),
        baseline_mean=pytest.approx(0.4),
        mean_difference=pytest.approx(-0.2),
        low=pytest.approx(-0.2),
        high=pytest.approx(-0.2),
        better=3,
        worse=0,
    )
    assert d.significant


def test_the_interval_is_reproducible_and_brackets_the_mean() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.0, 1.0, 40), rng.normal(0.0, 1.0, 40)
    d = paired_bootstrap(a, b, seed=3)
    assert d == paired_bootstrap(a, b, seed=3)
    assert d.low < d.mean_difference < d.high
    assert d.better + d.worse == 40
    narrow = paired_bootstrap(a, b, seed=3, confidence=0.5)
    assert d.low < narrow.low < narrow.high < d.high


def test_a_clear_shift_is_significant_and_noise_is_not() -> None:
    rng = np.random.default_rng(2)
    base = rng.normal(0.0, 1.0, 50)
    assert paired_bootstrap(base - 1.0 + rng.normal(0, 0.1, 50), base).significant
    assert not paired_bootstrap(base + rng.normal(0, 0.1, 50), base).significant


@pytest.mark.parametrize(
    ("a", "b", "settings", "message"),
    [
        ([], [], {}, "nothing to compare"),
        ([1.0], [1.0, 2.0], {}, "equal length"),
        ([1.0], [1.0], {"resamples": 0}, "resamples"),
        ([1.0], [1.0], {"confidence": 1.0}, "confidence"),
    ],
)
def test_paired_bootstrap_rejects_bad_input(
    a: list[float], b: list[float], settings: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        paired_bootstrap(a, b, **settings)  # type: ignore[arg-type]


def test_compare_pairs_runs_by_scenario_per_family_and_overall() -> None:
    runs = [
        result("sentinel", "crash", 1, 0.01, actions=2),
        result("rules", "crash", 1, 0.03, actions=1),
        result("rules", "flood", 5, 0.05),  # baseline order differs from the candidate's
        result("sentinel", "flood", 5, 0.02),
        result("sentinel", "crash", 2, 0.02),  # only the candidate ran it: left out
        result("noop", "crash", 1, 0.09),  # another agent: ignored
    ]
    differences = compare(runs, "sentinel", "rules")
    assert list(differences) == ["crash", "flood", ALL_FAMILIES]
    assert differences["crash"].n == 1
    assert differences["crash"].mean_difference == pytest.approx(-0.02)
    assert differences["flood"].mean_difference == pytest.approx(-0.03)
    assert differences[ALL_FAMILIES].n == 2
    assert differences[ALL_FAMILIES].mean_difference == pytest.approx(-0.025)
    actions = compare(runs, "sentinel", "rules", "actions_issued")
    assert actions["crash"].mean_difference == 1.0


def test_compare_rejects_unusable_runs() -> None:
    runs = [result("sentinel", "crash", 1, 0.01), result("rules", "crash", 2, 0.01)]
    with pytest.raises(ValueError, match="share no scenario"):
        compare(runs, "sentinel", "rules")
    with pytest.raises(ValueError, match="unknown metric"):
        compare(runs, "sentinel", "rules", "speed")
    with pytest.raises(ValueError, match="different agents"):
        compare(runs, "rules", "rules")
    with pytest.raises(ValueError, match="twice"):
        compare([*runs, result("rules", "crash", 2, 0.02)], "sentinel", "rules")


def test_format_comparison_marks_significant_rows() -> None:
    runs = [
        *(result("sentinel", "crash", seed, 0.01) for seed in range(5)),
        *(result("rules", "crash", seed, 0.03) for seed in range(5)),
    ]
    lines = format_comparison(compare(runs, "sentinel", "rules"), "sentinel", "rules").splitlines()
    assert "sentinel" in lines[0] and "rules" in lines[0]
    crash = next(line for line in lines if line.startswith("crash"))
    assert "1.00%" in crash and "3.00%" in crash and "-2.00%" in crash and "*" in crash
    assert lines[-1].startswith("*")
    assert len(lines) == 2 + 2 + 1  # title, rule, crash, all, footnote
