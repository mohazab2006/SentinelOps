"""The autonomy-preset experiment: what does each step of autonomy cost or save?

The same scenarios are run under each autonomy preset (from ``observe_only``
to ``full_autonomy``), with a scripted operator who answers every approval
request after a fixed delay. For each agent and preset the experiment reports
the share of legitimate queries that failed and the human work it took:
approvals, blocked actions and rejected actions.

A run is described by a plain :class:`PresetJob` value (scenario, agent name,
preset, approval delay). :func:`run_jobs` runs a list of them one after the
other; because jobs are plain values, a parallel runner can run the same list.

Every job goes through the harness (:func:`~sentinelops.eval.harness.simulate`
and :func:`~sentinelops.eval.harness.summarize`), so the environment enforces
the policy the same way for every agent, and every agent and preset meets the
same operator with the same reaction time.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sentinelops.agent.base import Agent
from sentinelops.eval.harness import AGENTS, RunResult, make_agent, simulate, summarize
from sentinelops.policy.approvals import ScriptedApprover
from sentinelops.policy.presets import Preset, build_policy
from sentinelops.scenarios import Scenario
from sentinelops.sim.topology import Topology

DEFAULT_APPROVAL_DELAY = 120
"""Ticks (seconds) the scripted operator takes to answer a request: 2 minutes."""

DEFAULT_SWEEP_DELAYS = (0, 60, 120, 300, 600)
"""Operator delays of the delay sweep: instant, 1, 2, 5 and 10 minutes."""


@dataclass(frozen=True, slots=True)
class PresetJob:
    """One run to do.

    Attributes:
        scenario: The scenario to run.
        agent: Name of the agent, a key of :data:`~sentinelops.eval.harness.AGENTS`.
        preset: The autonomy preset the environment enforces (a name is
            converted to :class:`Preset`).
        approval_delay: Ticks the scripted operator waits before answering.
    """

    scenario: Scenario
    agent: str
    preset: Preset
    approval_delay: int = DEFAULT_APPROVAL_DELAY

    def __post_init__(self) -> None:
        """Check the agent, the preset and the delay.

        Raises:
            ValueError: If the agent or preset is unknown, or the delay is negative.
        """
        if self.agent not in AGENTS:
            raise ValueError(f"unknown agent {self.agent!r}; valid agents: {', '.join(AGENTS)}")
        object.__setattr__(self, "preset", Preset(self.preset))
        if self.approval_delay < 0:
            raise ValueError(f"approval_delay must be >= 0, got {self.approval_delay}")


@dataclass(frozen=True, slots=True)
class PresetRun:
    """The outcome of one job.

    Attributes:
        preset: The preset the run used.
        approval_delay: The operator's delay in the run.
        result: The harness's scored result (``result.agent`` is the job's agent name).
    """

    preset: Preset
    approval_delay: int
    result: RunResult


@dataclass(frozen=True, slots=True)
class PresetSummary:
    """All runs of one agent under one preset.

    Attributes:
        agent: Name of the agent.
        preset: The preset.
        runs: Number of runs summarised.
        mean_failure_share: Mean share of legitimate queries that failed.
        median_failure_share: Median of the same.
        approvals_per_run: Actions that had to wait for the operator, per run.
        blocked_per_run: Actions the policy blocked, per run.
        rejected_per_run: Actions the operator rejected, per run.
        actions_per_run: Actions the agent asked for, per run.
    """

    agent: str
    preset: Preset
    runs: int
    mean_failure_share: float
    median_failure_share: float
    approvals_per_run: float
    blocked_per_run: float
    rejected_per_run: float
    actions_per_run: float


def preset_jobs(
    scenarios: Iterable[Scenario],
    agents: Sequence[str] = ("rules", "sentinel"),
    presets: Sequence[Preset | str] = tuple(Preset),
    approval_delay: int = DEFAULT_APPROVAL_DELAY,
) -> list[PresetJob]:
    """List the jobs that compare presets: every scenario, agent and preset.

    Args:
        scenarios: The scenarios to run.
        agents: Agent names.
        presets: Presets (or their names) to compare.
        approval_delay: The operator's delay for every job.

    Returns:
        The jobs scenario by scenario, then agent, then preset in
        :class:`Preset` order (``observe_only`` first).

    Raises:
        ValueError: If an agent or preset is unknown, or the delay is negative.
    """
    ordered = sorted((Preset(preset) for preset in presets), key=list(Preset).index)
    return [
        PresetJob(scenario, agent, preset, approval_delay)
        for scenario in scenarios
        for agent in agents
        for preset in ordered
    ]


def delay_sweep_jobs(
    scenarios: Iterable[Scenario],
    agent: str,
    preset: Preset | str,
    delays: Sequence[int] = DEFAULT_SWEEP_DELAYS,
) -> list[PresetJob]:
    """List the jobs that run one preset with operators of different speeds.

    Args:
        scenarios: The scenarios to run.
        agent: The agent name.
        preset: The preset (or its name).
        delays: Operator delays in ticks.

    Returns:
        One job per (scenario, delay), scenario by scenario.

    Raises:
        ValueError: If the agent or preset is unknown, or a delay is negative.
    """
    return [
        PresetJob(scenario, agent, Preset(preset), delay)
        for scenario in scenarios
        for delay in delays
    ]


def run_job(job: PresetJob, topology: Topology, agent: Agent | None = None) -> PresetRun:
    """Run one job through the harness with its preset and scripted operator.

    Args:
        job: The job.
        topology: The network.
        agent: An agent instance to reuse; ``None`` creates one from ``job.agent``.

    Returns:
        The run, scored under the job's agent name.
    """
    env = simulate(
        job.scenario,
        agent if agent is not None else make_agent(job.agent),
        topology,
        policy=build_policy(job.preset, topology=topology),
        approver=ScriptedApprover(delay_ticks=job.approval_delay),
    )
    return PresetRun(job.preset, job.approval_delay, summarize(job.scenario, job.agent, env))


def run_jobs(jobs: Iterable[PresetJob], topology: Topology) -> list[PresetRun]:
    """Run jobs one after the other, in order.

    Each job gets a fresh agent, so runs never influence one another.
    """
    return [run_job(job, topology) for job in jobs]


def summarize_presets(runs: Sequence[PresetRun]) -> list[PresetSummary]:
    """Summarise runs per (agent, preset).

    Args:
        runs: Runs to summarise.

    Returns:
        One summary per (agent, preset) that has runs, ordered by the agent's
        first appearance in ``runs``, then by :class:`Preset` order.

    Raises:
        ValueError: If ``runs`` is empty.
    """
    if not runs:
        raise ValueError("cannot summarise an empty list of runs")
    groups: dict[tuple[str, Preset], list[RunResult]] = {}
    for run in runs:
        groups.setdefault((run.result.agent, run.preset), []).append(run.result)
    agent_order = list(dict.fromkeys(run.result.agent for run in runs))
    keys = sorted(groups, key=lambda key: (agent_order.index(key[0]), list(Preset).index(key[1])))
    summaries = []
    for agent, preset in keys:
        results = groups[(agent, preset)]
        shares = [r.legit_failure_share for r in results]
        n = len(results)
        summaries.append(
            PresetSummary(
                agent=agent,
                preset=preset,
                runs=n,
                mean_failure_share=statistics.fmean(shares),
                median_failure_share=statistics.median(shares),
                approvals_per_run=sum(r.approvals_requested for r in results) / n,
                blocked_per_run=sum(r.actions_blocked for r in results) / n,
                rejected_per_run=sum(r.actions_rejected for r in results) / n,
                actions_per_run=sum(r.actions_issued for r in results) / n,
            )
        )
    return summaries


_HEADER = (
    f"{'agent':<10} {'preset':<14} {'runs':>5} {'mean fail':>10} {'median fail':>12} "
    f"{'approvals':>10} {'blocked':>8} {'rejected':>9} {'actions':>8}"
)


def format_presets(summaries: Sequence[PresetSummary]) -> str:
    """Format summaries as a fixed-width text table for printing.

    Failure shares are percentages with 2 decimals; the per-run counts have 1
    decimal.

    Returns:
        A header line, then one line per summary, joined by newlines.
    """
    lines = [_HEADER]
    for s in summaries:
        lines.append(
            f"{s.agent:<10} {s.preset:<14} {s.runs:>5} "
            f"{s.mean_failure_share:>10.2%} {s.median_failure_share:>12.2%} "
            f"{s.approvals_per_run:>10.1f} {s.blocked_per_run:>8.1f} "
            f"{s.rejected_per_run:>9.1f} {s.actions_per_run:>8.1f}"
        )
    return "\n".join(lines)
