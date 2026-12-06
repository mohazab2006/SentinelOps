"""Before-and-after series of one incident, for report figures and the console replay.

A percentage says how much an agent helped; a figure shows *how*: failures rise
when the fault hits, traffic moves away from a withdrawn site, and things
recover. This module records a run tick by tick and cuts out the window around
its incident as JSON-ready series.

**Recording.** The harness does not keep observations, so :class:`Recorder`
wraps any agent: it passes every call through unchanged and keeps a copy of
each observation. Run it through the harness as usual::

    recorder = Recorder(make_agent("rules"))
    env = simulate(scenario, recorder, topology)
    series = incident_series(scenario, env, recorder.observations, "rules", topology)

:func:`record_incident` does both steps with the default window.

The harness hands the agent the observations of ticks ``0 … horizon - 2``; the
last tick's observation is never passed to ``act``, so a recorded run has
``horizon - 1`` observations. If the window reaches the last tick, the observed
series have ``None`` there (announcement repeats the tick before); ground-truth
series and markers are complete.

**The window** depends on the scenario only: from ``before`` ticks before the
first fault's onset to ``after`` ticks after it, clipped to the run. Different
agents on the same scenario are therefore drawn over exactly the same ticks.

The failure rate and the phase shares come from the run's ground truth, which
scoring and figures may use but agents never see; site traffic and latency are
the agent's own noisy observations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from sentinelops.agent.base import Agent, PolicyAware
from sentinelops.eval.dataset import affected_sites
from sentinelops.eval.harness import simulate
from sentinelops.policy.rules import RuleSet
from sentinelops.scenarios import Scenario
from sentinelops.sim.actions import Action, ActionStatus
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.probes import ProbeRequest
from sentinelops.sim.telemetry import Observation
from sentinelops.sim.topology import SiteId, Topology

FINAL_STATUSES = frozenset(
    {ActionStatus.SUCCEEDED, ActionStatus.FAILED, ActionStatus.BLOCKED, ActionStatus.REJECTED}
)
"""Action statuses that end an action; these become ``action`` markers."""


class Recorder:
    """Wraps an agent and keeps a copy of every observation it is shown.

    It passes every call through unchanged, so a recorded run is identical
    to an unrecorded one.

    Args:
        agent: The agent to wrap.

    Attributes:
        name: The wrapped agent's name.
        observations: Observations seen since the last :meth:`reset`, in order.
    """

    def __init__(self, agent: Agent) -> None:
        """Wrap ``agent``."""
        self._agent = agent
        self.name = agent.name
        self.observations: list[Observation] = []

    def reset(self, topology: Topology) -> None:
        """Clear the recorded observations and reset the wrapped agent."""
        self.observations = []
        self._agent.reset(topology)

    def act(self, obs: Observation) -> Sequence[Action | ProbeRequest]:
        """Record ``obs`` and return the wrapped agent's actions unchanged."""
        self.observations.append(obs)
        return self._agent.act(obs)

    def use_policy(self, policy: RuleSet | None) -> None:
        """Tell the wrapped agent the policy if it plans with one; otherwise do nothing."""
        if isinstance(self._agent, PolicyAware):
            self._agent.use_policy(policy)


@dataclass(frozen=True, slots=True)
class Marker:
    """Something to draw as a labelled vertical line.

    Attributes:
        tick: When it happened.
        kind: ``fault_started``, ``fault_ended``, ``fault_cleared``,
            ``action_requested`` (the action's first event) or ``action``
            (its final status).
        label: Short readable text, e.g. ``"restart yyz-1: succeeded"``.
    """

    tick: int
    kind: str
    label: str


@dataclass(frozen=True, slots=True)
class IncidentSeries:
    """The window around one incident of one run, one value per tick.

    Attributes:
        family: Scenario family.
        seed: Scenario seed.
        agent: Name of the agent.
        site: The focus site (the incident's site).
        start: First tick of the window.
        end: Tick after the last one of the window.
        ticks: ``start … end - 1``.
        failure_rate: Legitimate failed / offered per tick (ground truth;
            0.0 when nothing was offered).
        site_qps: Observed queries per second of every site.
        site_latency: Observed p95 latency at the focus site, in ms.
        site_announced: Whether the focus site is announced.
        markers: Fault events, action requests and final action statuses
            in the window, sorted by tick.
        phases: Failure share ``"before"`` the onset, ``"during"`` the
            incident and ``"after"`` recovery; ``None`` for a phase with no ticks.
        recovered: Tick when the last fault in the window ended or was
            cleared; ``None`` if that did not happen inside the window.
    """

    family: str
    seed: int
    agent: str
    site: SiteId
    start: int
    end: int
    ticks: tuple[int, ...]
    failure_rate: tuple[float, ...]
    site_qps: Mapping[SiteId, tuple[float | None, ...]]
    site_latency: tuple[float | None, ...]
    site_announced: tuple[bool, ...]
    markers: tuple[Marker, ...]
    phases: Mapping[str, float | None]
    recovered: int | None

    def to_data(self) -> dict[str, object]:
        """Return the series as plain JSON-ready data (``NaN`` becomes ``None``)."""
        return {
            "family": self.family,
            "seed": self.seed,
            "agent": self.agent,
            "site": str(self.site),
            "start": self.start,
            "end": self.end,
            "ticks": list(self.ticks),
            "failure_rate": [_clean(v) for v in self.failure_rate],
            "site_qps": {str(s): [_clean(v) for v in qps] for s, qps in self.site_qps.items()},
            "site_latency": [_clean(v) for v in self.site_latency],
            "site_announced": list(self.site_announced),
            "markers": [{"tick": m.tick, "kind": m.kind, "label": m.label} for m in self.markers],
            "phases": {name: _clean(share) for name, share in self.phases.items()},
            "recovered": self.recovered,
        }


def record_incident(scenario: Scenario, agent: Agent, topology: Topology) -> IncidentSeries:
    """Run ``agent`` on ``scenario`` and cut out its incident with the default window.

    Raises:
        ValueError: If the scenario has no faults.
    """
    if not scenario.faults:
        raise ValueError("the scenario has no faults")
    recorder = Recorder(agent)
    env = simulate(scenario, recorder, topology)
    return incident_series(scenario, env, recorder.observations, agent.name, topology)


def _clean(value: float | None) -> float | None:
    """A float for JSON: ``NaN`` becomes ``None``."""
    if value is None or math.isnan(value):
        return None
    return float(value)


def _markers(scenario: Scenario, env: DnsEnv, start: int, end: int) -> tuple[Marker, ...]:
    """Fault events, action requests and final action statuses in ``[start, end)``, in log order."""
    ended: dict[object, int] = {}  # action id -> tick of its final status
    for event in env.events:
        if event.name == "action" and event.data["status"] in FINAL_STATUSES:
            ended.setdefault(event.data["action_id"], event.tick)
    markers = []
    requested: set[object] = set()  # actions whose first event has been seen
    for event in env.events:
        if event.tick >= end:
            continue
        data = event.data
        if event.name == "action" and data["action_id"] not in requested:
            requested.add(data["action_id"])
            # One still open when the window starts is drawn as requested at the start.
            if ended.get(data["action_id"], end) >= start:
                label = f"{data['kind']} {data['target']} requested"
                markers.append(Marker(max(event.tick, start), "action_requested", label))
        if event.tick < start:
            continue
        if event.name in ("fault_started", "fault_ended", "fault_cleared"):
            fault = scenario.faults[int(data["fault"])]  # type: ignore[arg-type]
            what = f"{fault.kind} on {fault.target}"
            verb = event.name.removeprefix("fault_")
            markers.append(Marker(event.tick, event.name, f"{what} {verb}"))
        elif event.name == "action" and data["status"] in FINAL_STATUSES:
            label = f"{data['kind']} {data['target']}: {data['status']}"
            markers.append(Marker(event.tick, "action", label))
    return tuple(sorted(markers, key=lambda m: m.tick))  # sorted() keeps log order on ties


def _recovered(scenario: Scenario, env: DnsEnv, end: int) -> int | None:
    """Tick when the last fault that started before ``end`` stopped, if inside the window."""
    stopped: dict[int, int] = {}
    for event in env.events:
        if event.name in ("fault_ended", "fault_cleared"):
            index = int(event.data["fault"])  # type: ignore[arg-type]
            stopped.setdefault(index, event.tick)
    in_window = [i for i, fault in enumerate(scenario.faults) if fault.onset < end]
    ticks = [stopped.get(i) for i in in_window]
    if any(tick is None or tick >= end for tick in ticks):
        return None
    return max(tick for tick in ticks if tick is not None)


def incident_series(
    scenario: Scenario,
    env: DnsEnv,
    observations: Sequence[Observation],
    agent: str,
    topology: Topology,
    *,
    before: int = 120,
    after: int = 600,
    site: SiteId | None = None,
) -> IncidentSeries:
    """Cut the window around the scenario's incident out of a recorded run.

    Args:
        scenario: The scenario that was run (with at least one fault).
        env: The finished environment returned by ``simulate``.
        observations: The recorder's observations (``env.horizon - 1`` of them,
            observation ``i`` describing tick ``i``).
        agent: Name of the agent, for the result.
        topology: The network.
        before: Ticks to include before the first fault's onset.
        after: Ticks to include from the onset on.
        site: Focus site; ``None`` picks the smallest site id the first fault
            affects.

    Returns:
        The series over ``[max(0, onset - before), min(horizon, onset + after))``.

    Raises:
        ValueError: If the run has not finished, the number of observations is
            not ``env.horizon - 1``, ``before < 0`` or ``after <= 0``, the
            scenario has no faults, or ``site`` is not in the topology.
    """
    if not env.done:
        raise ValueError("the run has not finished")
    if len(observations) != env.horizon - 1:
        raise ValueError(
            f"expected {env.horizon - 1} observations (horizon - 1), got {len(observations)}"
        )
    if before < 0 or after <= 0:
        raise ValueError(f"need before >= 0 and after > 0, got before={before}, after={after}")
    if not scenario.faults:
        raise ValueError("the scenario has no faults")
    first = min(scenario.faults, key=lambda fault: fault.onset)
    if site is None:
        site = min(affected_sites(first, topology))
    elif site not in topology.sites:
        raise ValueError(f"unknown site {site!r}")

    start = max(0, first.onset - before)
    end = min(env.horizon, first.onset + after)
    ticks = tuple(range(start, end))
    truth = env.truth
    failed = truth.legit_failed
    failure_rate = tuple(
        float(failed[t] / truth.legit_offered[t]) if truth.legit_offered[t] > 0 else 0.0
        for t in ticks
    )

    def seen(t: int) -> Observation | None:
        return observations[t] if t < len(observations) else None

    def observed(t: int, s: SiteId, field: str) -> float | None:
        obs = seen(t)
        return None if obs is None else getattr(obs.sites[s], field)

    site_qps = MappingProxyType(
        {s: tuple(observed(t, s, "qps") for t in ticks) for s in sorted(topology.sites)}
    )
    latency = tuple(observed(t, site, "p95_latency_ms") for t in ticks)
    # The last tick has no observation: its announcement is that of the tick before.
    last = len(observations) - 1
    announced = tuple(observations[min(t, last)].sites[site].announced for t in ticks)

    recovered = _recovered(scenario, env, end)
    onset = first.onset

    def share(a: int, b: int) -> float | None:
        return truth.legit_failure_share(a, b) if a < b else None

    phases = MappingProxyType(
        {
            "before": share(start, onset),
            "during": share(onset, recovered if recovered is not None else end),
            "after": share(recovered, end) if recovered is not None else None,
        }
    )
    return IncidentSeries(
        family=scenario.family,
        seed=scenario.seed,
        agent=agent,
        site=site,
        start=start,
        end=end,
        ticks=ticks,
        failure_rate=failure_rate,
        site_qps=site_qps,
        site_latency=latency,
        site_announced=announced,
        markers=_markers(scenario, env, start, end),
        phases=phases,
        recovered=recovered,
    )
