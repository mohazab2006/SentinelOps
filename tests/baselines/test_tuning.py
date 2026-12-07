"""Tests for tuning the rules baseline: the sweep, combining moves, and the tuned agent."""

from __future__ import annotations

import dataclasses

import pytest

from sentinelops.baselines.rules_agent import RuleBasedAgent, RuleThresholds
from sentinelops.baselines.tuning import (
    DEFAULT,
    MOVES,
    TUNED_THRESHOLDS,
    TunedRuleAgent,
    TuningJob,
    TuningRow,
    combine,
    format_tuning,
    run_tuning_job,
    sweep,
    tune,
)
from sentinelops.eval.harness import make_agent, run_episode
from sentinelops.scenarios import generate
from sentinelops.sim.topology import default_topology


def test_the_sweep_moves_one_threshold_at_a_time_from_the_default() -> None:
    settings = sweep()
    assert settings["default"] == DEFAULT == RuleThresholds()
    assert len(settings) == 1 + 2 * len(MOVES)
    for name, setting in settings.items():
        if name == "default":
            continue
        field, _, value = name.partition("=")
        changed = [
            f.name
            for f in dataclasses.fields(RuleThresholds)
            if getattr(setting, f.name) != getattr(DEFAULT, f.name)
        ]
        assert changed == [field]
        assert getattr(setting, field) == pytest.approx(float(value))
        assert type(getattr(setting, field)) is type(getattr(DEFAULT, field))


def _row(name: str, share: float) -> TuningRow:
    return TuningRow(name, sweep()[name], share)


def test_combine_keeps_only_the_best_move_that_beat_the_default_per_threshold() -> None:
    rows = [
        _row("default", 0.020),
        _row("loss=0.05", 0.025),  # worse: ignored
        _row("loss=0.2", 0.018),  # better
        _row("sustain_ticks=5", 0.019),  # better
        _row("sustain_ticks=30", 0.017),  # better still: wins for sustain_ticks
    ]
    combined = combine(rows)
    assert combined == dataclasses.replace(DEFAULT, loss=0.2, sustain_ticks=30)


def test_combine_is_the_default_when_no_move_helps() -> None:
    rows = [_row("default", 0.01), _row("loss=0.05", 0.02), _row("mem_high=0.4", 0.03)]
    assert combine(rows) == DEFAULT


def test_a_tuning_job_scores_exactly_what_the_runbook_does() -> None:
    topology = default_topology()
    scenario = generate("crash", 100, topology)
    setting = sweep()["sustain_ticks=5"]
    expected = run_episode(scenario, RuleBasedAgent(setting), topology).legit_failure_share
    assert run_tuning_job(TuningJob(scenario, setting)) == expected


def test_tune_scores_every_setting_and_puts_the_best_first() -> None:
    rows = tune(["crash"], [100], workers=1)
    names = {row.name for row in rows}
    assert set(sweep()) <= names <= set(sweep()) | {"combined"}
    shares = [row.mean_share for row in rows]
    assert shares == sorted(shares)
    table = format_tuning(rows)
    assert table.splitlines()[0].startswith("setting")
    assert f"best: {rows[0].name}" in table


def test_the_tuned_agent_runs_the_frozen_thresholds_under_its_own_name() -> None:
    agent = make_agent("rules_tuned")
    assert isinstance(agent, TunedRuleAgent)
    assert agent.name == "rules_tuned"
    assert agent.thresholds == TUNED_THRESHOLDS
