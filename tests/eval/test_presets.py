"""Tests for the autonomy-preset comparison experiment."""

from __future__ import annotations

import dataclasses
import statistics
from types import MappingProxyType

import pytest

from sentinelops.agent.base import NoOpAgent
from sentinelops.eval.harness import RunResult, make_agent, simulate
from sentinelops.eval.presets import (
    DEFAULT_APPROVAL_DELAY,
    PresetJob,
    PresetRun,
    PresetSummary,
    delay_sweep_jobs,
    format_presets,
    preset_jobs,
    run_job,
    run_jobs,
    summarize_presets,
)
from sentinelops.policy.presets import Preset
from sentinelops.scenarios import generate
from sentinelops.sim.topology import default_topology

TOPOLOGY = default_topology()
CRASH = generate("crash", 100, TOPOLOGY)  # the rules agent restarts the crashed server once
HARDWARE = generate("hardware", 102, TOPOLOGY)


@pytest.fixture(scope="module")
def crash_runs() -> dict[Preset, PresetRun]:
    """The rules agent on the crash scenario under every preset (runs once per module)."""
    runs = run_jobs(preset_jobs([CRASH], agents=("rules",)), TOPOLOGY)
    return {run.preset: run for run in runs}


def fake_run(agent: str, preset: Preset, share: float, **counts: int) -> PresetRun:
    """A hand-made run with the given failure share and action counts."""
    numbers = {
        "actions_issued": 0,
        "actions_succeeded": 0,
        "actions_failed": 0,
        "actions_blocked": 0,
        "actions_rejected": 0,
        "approvals_requested": 0,
        **counts,
    }
    result = RunResult(
        family="crash",
        seed=1,
        agent=agent,
        horizon=10,
        legit_offered=100.0,
        legit_failed=100.0 * share,
        legit_failure_share=share,
        failed_by_cause=MappingProxyType({}),
        event_digest="x",
        **numbers,
    )
    return PresetRun(preset, DEFAULT_APPROVAL_DELAY, result)


# ------------------------------------------------------------------ jobs


def test_preset_jobs_order() -> None:
    other = generate("crash", 101, TOPOLOGY)
    jobs = preset_jobs([CRASH, other], agents=("rules",))
    assert len(jobs) == 10
    assert [(j.scenario.seed, j.preset) for j in jobs] == [
        (seed, preset) for seed in (100, 101) for preset in Preset
    ]
    assert all(j.agent == "rules" and j.approval_delay == DEFAULT_APPROVAL_DELAY for j in jobs)


def test_preset_jobs_agent_before_preset_and_names_converted() -> None:
    jobs = preset_jobs([CRASH], agents=("rules", "noop"), presets=["lenient", "observe_only"])
    assert [(j.agent, j.preset) for j in jobs] == [
        ("rules", Preset.OBSERVE_ONLY),
        ("rules", Preset.LENIENT),
        ("noop", Preset.OBSERVE_ONLY),
        ("noop", Preset.LENIENT),
    ]
    assert all(type(j.preset) is Preset for j in jobs)


def test_delay_sweep_jobs_order() -> None:
    other = generate("crash", 101, TOPOLOGY)
    jobs = delay_sweep_jobs([CRASH, other], "rules", "conservative")
    assert [(j.scenario.seed, j.approval_delay) for j in jobs] == [
        (seed, delay) for seed in (100, 101) for delay in (0, 60, 120, 300, 600)
    ]
    assert {j.preset for j in jobs} == {Preset.CONSERVATIVE}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"agents": ("robot",)}, "robot"),
        ({"presets": ("yolo",)}, "yolo"),
        ({"approval_delay": -1}, "approval_delay"),
    ],
)
def test_preset_jobs_rejects_bad_input(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        preset_jobs([CRASH], **kwargs)  # type: ignore[arg-type]


def test_delay_sweep_rejects_a_negative_delay() -> None:
    with pytest.raises(ValueError, match="approval_delay"):
        delay_sweep_jobs([CRASH], "rules", "balanced", delays=(0, -5))


def test_job_is_frozen() -> None:
    job = PresetJob(CRASH, "rules", Preset.BALANCED)
    with pytest.raises(dataclasses.FrozenInstanceError):
        job.agent = "noop"  # type: ignore[misc]


# ------------------------------------------------------------------ what each preset does


def test_observe_only_blocks_every_action(crash_runs: dict[Preset, PresetRun]) -> None:
    result = crash_runs[Preset.OBSERVE_ONLY].result
    assert result.actions_succeeded == 0
    assert result.actions_blocked > 0
    assert result.approvals_requested == 0


def test_full_autonomy_behaves_like_no_policy(crash_runs: dict[Preset, PresetRun]) -> None:
    result = crash_runs[Preset.FULL_AUTONOMY].result
    assert result.approvals_requested == 0
    no_policy = simulate(CRASH, make_agent("rules"), TOPOLOGY)
    assert result.legit_failure_share == no_policy.truth.legit_failure_share()


def test_conservative_makes_every_action_wait(crash_runs: dict[Preset, PresetRun]) -> None:
    result = crash_runs[Preset.CONSERVATIVE].result
    assert result.actions_issued > 0
    assert result.approvals_requested == result.actions_issued


def test_runs_are_scored_under_the_job_agent_name(crash_runs: dict[Preset, PresetRun]) -> None:
    assert {run.result.agent for run in crash_runs.values()} == {"rules"}
    assert all(run.approval_delay == DEFAULT_APPROVAL_DELAY for run in crash_runs.values())


def test_run_job_reuses_a_given_agent() -> None:
    job = PresetJob(CRASH, "rules", Preset.BALANCED)
    run = run_job(job, TOPOLOGY, agent=NoOpAgent())  # a no-op agent stands in for "rules"
    assert run.result.agent == "rules"
    assert run.result.actions_issued == 0


# ------------------------------------------------------------------ the operator's delay


def test_slower_operator_never_needs_fewer_approvals_on_crash() -> None:
    # On crash the rules agent restarts the crashed server once, whatever the delay, so
    # the approvals stay equal. This does not hold everywhere: on hardware a slower
    # operator can mean *fewer* approvals (seed 100: 7, 7, 7, 5, 4), because the agent
    # issues no follow-up actions while it waits for an answer.
    runs = run_jobs(delay_sweep_jobs([CRASH], "rules", "conservative"), TOPOLOGY)
    approvals = [run.result.approvals_requested for run in runs]
    assert approvals[0] > 0
    assert approvals == sorted(approvals)
    shares = [run.result.legit_failure_share for run in runs]
    assert shares == sorted(shares)  # every minute of waiting costs queries here


def test_slow_operator_fails_more_queries_on_hardware() -> None:
    # Seed 102: the rules agent's actions help here. On seeds 100 and 101 they hurt
    # (restarts cannot fix a hardware fault and withdrawals overload the neighbours),
    # so there a 10-minute delay fails *fewer* queries than an instant answer.
    fast, slow = run_jobs(delay_sweep_jobs([HARDWARE], "rules", "conservative", (0, 600)), TOPOLOGY)
    assert fast.result.actions_succeeded > 0
    assert slow.result.legit_failure_share > fast.result.legit_failure_share


# ------------------------------------------------------------------ summary and table


def test_summarize_presets_by_hand() -> None:
    runs = [
        fake_run("rules", Preset.BALANCED, 0.01, approvals_requested=2, actions_issued=4),
        fake_run("rules", Preset.BALANCED, 0.04, actions_blocked=3, actions_issued=3),
        fake_run("rules", Preset.BALANCED, 0.02, actions_rejected=1, actions_issued=2),
    ]
    (summary,) = summarize_presets(runs)
    assert summary.agent == "rules"
    assert summary.preset == Preset.BALANCED
    assert summary.runs == 3
    assert summary.mean_failure_share == pytest.approx(0.07 / 3)
    assert summary.median_failure_share == 0.02
    assert summary.approvals_per_run == pytest.approx(2 / 3)
    assert summary.blocked_per_run == pytest.approx(1.0)
    assert summary.rejected_per_run == pytest.approx(1 / 3)
    assert summary.actions_per_run == pytest.approx(3.0)


def test_median_of_an_even_number_of_runs() -> None:
    runs = [fake_run("rules", Preset.LENIENT, share) for share in (0.01, 0.03)]
    assert summarize_presets(runs)[0].median_failure_share == statistics.median([0.01, 0.03])


def test_summaries_ordered_by_agent_appearance_then_preset() -> None:
    runs = [
        fake_run("sentinel", Preset.FULL_AUTONOMY, 0.0),
        fake_run("rules", Preset.LENIENT, 0.0),
        fake_run("sentinel", Preset.OBSERVE_ONLY, 0.0),
        fake_run("rules", Preset.CONSERVATIVE, 0.0),
    ]
    order = [(s.agent, s.preset) for s in summarize_presets(runs)]
    assert order == [
        ("sentinel", Preset.OBSERVE_ONLY),
        ("sentinel", Preset.FULL_AUTONOMY),
        ("rules", Preset.CONSERVATIVE),
        ("rules", Preset.LENIENT),
    ]


def test_summarize_presets_rejects_no_runs() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarize_presets([])


def test_format_presets_table() -> None:
    summaries = [
        PresetSummary("rules", Preset.OBSERVE_ONLY, 5, 0.0123, 0.01, 0.0, 120.4, 0.0, 120.4),
        PresetSummary("rules", Preset.CONSERVATIVE, 5, 0.004, 0.00456, 2.4, 0.0, 0.5, 2.4),
    ]
    lines = format_presets(summaries).splitlines()
    assert len(lines) == 3
    assert lines[0].split() == [
        "agent", "preset", "runs", "mean", "fail", "median", "fail",
        "approvals", "blocked", "rejected", "actions",
    ]  # fmt: skip
    assert lines[1].split() == [
        "rules", "observe_only", "5", "1.23%", "1.00%", "0.0", "120.4", "0.0", "120.4",
    ]  # fmt: skip
    assert lines[2].split() == [
        "rules", "conservative", "5", "0.40%", "0.46%", "2.4", "0.0", "0.5", "2.4",
    ]  # fmt: skip
    assert len({len(line) for line in lines}) == 1  # fixed width
