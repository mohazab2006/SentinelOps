"""Run agents against seeded scenarios and measure failed legitimate queries.

This is the single place where an agent meets the simulator. Every experiment,
the command line and the tests go through :func:`simulate`, so all agents are
driven by exactly the same loop::

    obs = env.reset()
    while not env.done:
        obs = env.step(agent.act(obs))

The primary metric is the share of legitimate queries that failed (lost,
rejected by a rate limit, overflowed a queue, timed out or found no announcing
site), computed from the simulator's ground truth, which agents never see.

An operator policy and a scripted approver can be passed to :func:`simulate`;
the environment then enforces them on every agent alike (allowed actions
start, blocked ones never run, the rest wait for approval).

Agents are looked up by name in :data:`AGENTS` and imported only when used, so
an agent that is not installed yet does not break the others.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from sentinelops.agent.base import Agent, PolicyAware
from sentinelops.policy.approvals import ScriptedApprover
from sentinelops.policy.rules import RuleSet
from sentinelops.scenarios import Scenario
from sentinelops.sim.actions import ActionStatus
from sentinelops.sim.env import FAILURE_CAUSES, DnsEnv, EnvConfig
from sentinelops.sim.topology import Topology

AGENTS: Mapping[str, str] = MappingProxyType(
    {
        "noop": "sentinelops.agent.base:NoOpAgent",
        "rules": "sentinelops.baselines.rules_agent:RuleBasedAgent",
        "rules_tuned": "sentinelops.baselines.tuning:TunedRuleAgent",
        "sentinel": "sentinelops.agent.sentinel:SentinelAgent",
        "fixed_probes": "sentinelops.baselines.ablations:FixedProbeOrderAgent",
        "local_forecast": "sentinelops.baselines.ablations:LocalForecastAgent",
    }
)
"""Agents available by name, as ``"module:Class"``; each class takes no arguments."""


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of one agent on one scenario.

    Attributes:
        family: Scenario family.
        seed: Scenario seed (also the simulator seed).
        agent: Name of the agent.
        horizon: Ticks simulated.
        legit_offered: Legitimate queries sent by clients over the run.
        legit_failed: Legitimate queries that failed over the run.
        legit_failure_share: ``legit_failed / legit_offered`` (0.0 if nothing
            was offered) — the primary metric.
        failed_by_cause: Legitimate failures per cause, in
            :data:`~sentinelops.sim.env.FAILURE_CAUSES` order.
        actions_issued: Actions the agent asked for.
        actions_succeeded: Actions that completed successfully.
        actions_failed: Actions that failed (conflicts, or a restart that
            could not fix a hardware fault).
        actions_blocked: Actions the policy blocked.
        actions_rejected: Actions the approver rejected.
        approvals_requested: Actions that had to wait for approval, however
            the wait ended (approved, rejected, or still waiting at the end).
        event_digest: SHA-256 of the event log; equal digests mean the two
            runs were identical event by event.
        time_to_clear: Ticks from the first fault's onset until every fault
            had ended or been cleared; ``None`` if one was still active at the
            end of the run or there was no fault (and in runs saved before
            this was recorded).
    """

    family: str
    seed: int
    agent: str
    horizon: int
    legit_offered: float
    legit_failed: float
    legit_failure_share: float
    failed_by_cause: Mapping[str, float] = field(hash=False)
    actions_issued: int
    actions_succeeded: int
    actions_failed: int
    actions_blocked: int
    actions_rejected: int
    approvals_requested: int
    event_digest: str
    time_to_clear: int | None = None


def agent_class(name: str) -> type:
    """The class of the agent called ``name``, imported on first use.

    Args:
        name: A key of :data:`AGENTS`.

    Raises:
        ValueError: If the name is unknown or the agent is not part of this
            installation yet.
    """
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; valid agents: {', '.join(AGENTS)}")
    module_name, _, class_name = AGENTS[name].partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        missing = error.name or ""
        if module_name != missing and not module_name.startswith(missing + "."):
            raise  # the agent module exists but one of its own imports is missing
        raise ValueError(f"agent {name!r} is not available ({module_name} not found)") from error
    found = getattr(module, class_name, None)
    if not isinstance(found, type):
        raise ValueError(f"agent {name!r} is not available ({module_name} has no {class_name})")
    return found


def make_agent(name: str) -> Agent:
    """Create a fresh agent by name.

    Args:
        name: A key of :data:`AGENTS`.

    Returns:
        A new instance of the agent.

    Raises:
        ValueError: If the name is unknown, the agent is not part of this
            installation yet, it cannot be created without arguments, or it
            does not implement :class:`Agent`.
    """
    cls = agent_class(name)
    try:
        agent = cls()
    except TypeError as error:
        raise ValueError(f"agent {name!r} cannot be created without arguments: {error}") from error
    if not isinstance(agent, Agent):
        raise ValueError(f"{AGENTS[name]} does not implement the Agent protocol")
    return agent


def simulate(
    scenario: Scenario,
    agent: Agent,
    topology: Topology,
    *,
    policy: RuleSet | None = None,
    approver: ScriptedApprover | None = None,
    config: EnvConfig | None = None,
) -> DnsEnv:
    """Run ``agent`` on ``scenario`` from the first tick to the last.

    The simulator is seeded with the scenario's seed, so every agent faces the
    same demand, noise and faults for a given scenario.

    Args:
        scenario: The scenario to run.
        agent: The agent to run it with.
        topology: The network.
        policy: Operator policy the environment enforces; ``None`` allows
            every action.
        approver: Answers approval requests; ``None`` leaves them pending.
        config: Realism settings of the simulation, such as monitoring noise
            and missing readings (for stress tests); ``None`` uses the
            defaults.

    Returns:
        The finished environment, for its event log and ground truth.

    Raises:
        ValueError: If an approver is given without a policy.
    """
    env = DnsEnv(
        topology,
        scenario.faults,
        scenario.horizon,
        seed=scenario.seed,
        config=config,
        policy=policy,
        approver=approver,
    )
    if isinstance(agent, PolicyAware):
        agent.use_policy(policy)
    agent.reset(topology)
    obs = env.reset()
    while not env.done:
        obs = env.step(agent.act(obs))
    return env


def summarize(scenario: Scenario, agent_name: str, env: DnsEnv) -> RunResult:
    """Score a finished run.

    Args:
        scenario: The scenario that was run.
        agent_name: Name of the agent that ran it.
        env: The finished environment returned by :func:`simulate`.

    Raises:
        ValueError: If the run has not finished, or ``env`` was not built from
            ``scenario``.
    """
    if not env.done:
        raise ValueError("the run has not finished")
    if (env.seed, env.horizon, env.faults) != (scenario.seed, scenario.horizon, scenario.faults):
        raise ValueError("env was not run from this scenario")
    truth = env.truth
    final_status: dict[object, str] = {}
    waited: set[object] = set()
    for event in env.events.named("action"):
        final_status[event.data["action_id"]] = str(event.data["status"])
        if event.data["status"] == ActionStatus.PENDING_APPROVAL:
            waited.add(event.data["action_id"])
    statuses = list(final_status.values())
    return RunResult(
        family=scenario.family,
        seed=scenario.seed,
        agent=agent_name,
        horizon=env.horizon,
        legit_offered=float(truth.legit_offered.sum()),
        legit_failed=float(truth.legit_failed.sum()),
        legit_failure_share=truth.legit_failure_share(),
        failed_by_cause=MappingProxyType(
            {cause: float(truth.legit_failed_by_cause[cause].sum()) for cause in FAILURE_CAUSES}
        ),
        actions_issued=len(statuses),
        actions_succeeded=statuses.count(ActionStatus.SUCCEEDED),
        actions_failed=statuses.count(ActionStatus.FAILED),
        actions_blocked=statuses.count(ActionStatus.BLOCKED),
        actions_rejected=statuses.count(ActionStatus.REJECTED),
        approvals_requested=len(waited),
        event_digest=hashlib.sha256(env.events.to_jsonl().encode()).hexdigest(),
        time_to_clear=time_to_clear(scenario, env),
    )


def time_to_clear(scenario: Scenario, env: DnsEnv) -> int | None:
    """Ticks from the first fault's onset until the last one ended or was cleared.

    ``None`` if the scenario has no fault or one was still active when the run
    ended: a crash nobody restarts is never cleared.
    """
    if not scenario.faults:
        return None
    stopped: dict[int, int] = {}
    for event in env.events:
        if event.name in ("fault_ended", "fault_cleared"):
            stopped.setdefault(int(event.data["fault"]), event.tick)  # type: ignore[arg-type]
    if len(stopped) < len(scenario.faults):
        return None
    return max(stopped.values()) - min(f.onset for f in scenario.faults)


def run_episode(scenario: Scenario, agent: Agent, topology: Topology) -> RunResult:
    """Run ``agent`` on ``scenario`` and return its scored result."""
    return summarize(scenario, agent.name, simulate(scenario, agent, topology))
