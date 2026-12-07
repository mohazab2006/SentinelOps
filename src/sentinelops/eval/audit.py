"""Explanation audit: is every SentinelOps action traceable, and does its evidence name the fault?

Objective O3 asks that every action be traceable to its evidence. Showing a few
replays proves it can be; this module measures it over whole runs. It wraps
the agent (passing every call through unchanged, so the run is the same) and,
each time the agent sends an action, reads the agent's own incident records at
that moment, so what it reads is the evidence the planner acted on:

* **Traced** - the action belongs to an incident record when it is sent: the
  record holds it as its current action, or notes it at that tick with its
  reason (the record the console, the replay and the handoff report show).
* **Evidence** - for a fix (restart, rate limit, withdraw, repair), the
  incident holds a diagnosis and at least one finished probe at that moment.
  Restore steps are explained by the restore rule instead, so they count only
  as traced.
* **Names the fault** - for a fix, the diagnosis's most probable hypothesis
  matches a fault injected into the scenario that is active at that tick and
  affects the incident's site (same kind and, for a server fault, the same
  server). The scenario is ground truth the agent never sees; the check asks
  whether the explanation an operator reads is the true one.

The same runs also measure the live agent's detection, which the offline,
per-window detection report cannot: for every injected fault, whether an
incident was opened at a site it affects while it was active, and how long
after its onset; every incident opened, sorted into those at a faulty site,
those elsewhere while legitimate queries were failing (moved traffic
overloading a neighbour, a flood's spill-over) and false alarms (no fault at
the site and not one failed legitimate query in the network over the
:data:`QUIET_TICKS` before); and how long the agent takes to decide each tick.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sentinelops.agent.base import PolicyAware
from sentinelops.agent.incident import IncidentRecord
from sentinelops.agent.sentinel import SentinelAgent
from sentinelops.eval.dataset import affected_sites
from sentinelops.eval.harness import make_agent, simulate
from sentinelops.eval.runner import run_parallel
from sentinelops.policy.rules import RuleSet
from sentinelops.scenarios import Scenario, generate
from sentinelops.sim.actions import Action, ActionKind
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.probes import ProbeRequest
from sentinelops.sim.telemetry import Observation
from sentinelops.sim.topology import Topology, default_topology

FIXES = frozenset(
    {ActionKind.RESTART, ActionKind.RATE_LIMIT, ActionKind.WITHDRAW, ActionKind.REQUEST_REPAIR}
)
"""Actions chosen from a diagnosis; the rest are restore steps."""

QUIET_TICKS = 30
"""An incident opened elsewhere after this many ticks without one failed
legitimate query anywhere is a false alarm."""


@dataclass(frozen=True, slots=True)
class TracedAction:
    """One action SentinelOps sent, and what its incident record said about it.

    Attributes:
        family: Scenario family.
        seed: Scenario seed.
        tick: When it was sent.
        action: ``"restart lon-1"`` and the like.
        fix: Whether it is a fix (see :data:`FIXES`) rather than a restore step.
        traced: An incident record holds or notes it at ``tick``.
        hypothesis: The diagnosis's most probable hypothesis then, if any.
        confidence: Its probability, if any.
        probes: Finished probes of the incident's current diagnosis.
        correct: For a fix with a diagnosis, whether the hypothesis names an
            injected fault active then (see the module docstring); ``None``
            otherwise.
        reason: The incident record's note for the action at ``tick``: for a
            fix the planner chose, it names the forecast saving (``"saves
            ~N failed queries"``); a rolled-back restore that withdraws the site
            again says so instead. Empty if there is no note.
    """

    family: str
    seed: int
    tick: int
    action: str
    fix: bool
    traced: bool
    hypothesis: str | None
    confidence: float | None
    probes: int
    correct: bool | None
    reason: str = ""

    @property
    def forecast(self) -> bool:
        """Whether the record notes the forecast saving the action was chosen for."""
        return "saves ~" in self.reason


@dataclass(frozen=True, slots=True)
class FaultDetection:
    """Whether and how fast the live agent opened an incident for one injected fault.

    Attributes:
        family: Scenario family.
        seed: Scenario seed.
        kind: The fault's kind.
        delay: Ticks from the fault's onset to the first incident opened at a
            site it affects while it was active; ``None`` if there was none.
    """

    family: str
    seed: int
    kind: str
    delay: int | None


@dataclass(frozen=True, slots=True)
class AuditRun:
    """Everything the audit records about one run.

    Attributes:
        actions: Every action sent, in order.
        faults: Detection of every injected fault, in scenario order.
        incident_probes: Probes finished in each incident, across its diagnoses.
        incident_kinds: Count of incidents ``"at a fault"``, ``"elsewhere"`` (no
            fault at the site, queries failing in the network) and ``"false"``.
        decide_ms: Wall-clock time of each call to the agent, in milliseconds.
        hours: Simulated hours of the run.
        handoffs: Per escalated incident, whether its handoff report lists
            every probe and every action update of the incident and leads with
            the incident's most likely fault kind.
    """

    actions: tuple[TracedAction, ...]
    faults: tuple[FaultDetection, ...]
    incident_probes: tuple[int, ...]
    incident_kinds: tuple[tuple[str, int], ...]
    decide_ms: tuple[float, ...]
    hours: float
    handoffs: tuple[bool, ...] = ()


class Tracer:
    """Wraps a :class:`SentinelAgent` and records a :class:`TracedAction` per action sent.

    Every call is passed through unchanged, so a traced run is identical to
    an untraced one.
    """

    def __init__(self, agent: SentinelAgent, scenario: Scenario, topology: Topology) -> None:
        """Trace ``agent`` on ``scenario``."""
        self._agent = agent
        self._scenario = scenario
        self._topology = topology
        self.name = agent.name
        self.traced: list[TracedAction] = []
        self.decide_ms: list[float] = []

    def reset(self, topology: Topology) -> None:
        """Clear the trace and reset the wrapped agent."""
        self.traced = []
        self.decide_ms = []
        self._agent.reset(topology)

    def use_policy(self, policy: RuleSet | None) -> None:
        """Pass the policy on to the wrapped agent."""
        if isinstance(self._agent, PolicyAware):
            self._agent.use_policy(policy)

    def act(self, obs: Observation) -> Sequence[Action | ProbeRequest]:
        """Return the wrapped agent's requests unchanged, tracing each action."""
        start = time.perf_counter()
        requests = self._agent.act(obs)
        self.decide_ms.append(1000 * (time.perf_counter() - start))
        for request in requests:
            if isinstance(request, Action):
                self.traced.append(self._trace(request, obs.tick))
        return requests

    def detections(self, horizon: int) -> tuple[FaultDetection, ...]:
        """How fast an incident was opened for each injected fault (call after the run)."""
        out = []
        for fault in self._scenario.faults:
            end = horizon if fault.duration is None else fault.onset + fault.duration
            sites = affected_sites(fault, self._topology)
            opened = [
                r.opened
                for r in self._agent.incidents
                if r.site in sites and fault.onset <= r.opened < end
            ]
            delay = min(opened) - fault.onset if opened else None
            scenario = self._scenario
            out.append(FaultDetection(scenario.family, scenario.seed, fault.kind, delay))
        return tuple(out)

    def incident_kinds(self, env: DnsEnv) -> tuple[tuple[str, int], ...]:
        """Incidents at a faulty site, elsewhere while queries failed, and false alarms."""
        failed = env.truth.legit_failed
        counts = {"at a fault": 0, "elsewhere": 0, "false": 0}
        for record in self._agent.incidents:
            at_fault = any(
                fault.active_at(record.opened)
                and record.site in affected_sites(fault, self._topology)
                for fault in self._scenario.faults
            )
            quiet = failed[max(0, record.opened - QUIET_TICKS) : record.opened + 1].sum() == 0
            kind = "at a fault" if at_fault else "false" if quiet else "elsewhere"
            counts[kind] += 1
        return tuple(counts.items())

    def incident_probes(self) -> tuple[int, ...]:
        """Probes finished in each incident (call after the run)."""
        return tuple(len(r.probe_log) for r in self._agent.incidents)

    def handoffs(self) -> tuple[bool, ...]:
        """Per escalated incident, whether its handoff report is complete (call after the run).

        Complete: the report lists as many probes as the incident finished and
        as many action updates as it had received when the report was written
        (an action sent at that very tick reports its first status a tick
        later), and its title names the fault kind the incident's diagnosis
        found most likely.
        """
        out = []
        for record in self._agent.incidents:
            if record.handoff is None:
                continue
            data = record.handoff.data
            probes = data.get("probes")
            actions = data.get("actions")
            written = data.get("tick")
            received = [u for u in record.updates if isinstance(written, int) and u.tick <= written]
            complete = (
                isinstance(probes, list)
                and isinstance(actions, list)
                and len(probes) == len(record.probe_log)
                and len(actions) == len(received)
            )
            if record.belief is not None:
                kinds = record.belief.kinds()
                top = max(kinds, key=kinds.__getitem__)
                complete = complete and f"likely {top}" in record.handoff.title
            out.append(complete)
        return tuple(out)

    def _trace(self, action: Action, tick: int) -> TracedAction:
        noted = [
            record
            for record in self._agent.incidents
            if record.action == action
            or (
                record.site == action.target
                and any(change.tick == tick for change in record.history)
            )
        ]
        record = noted[-1] if noted else None
        fix = action.kind in FIXES
        belief = record.belief if record is not None else None
        best = belief.best() if belief is not None else None
        correct = None
        if fix and record is not None and best is not None:
            hypothesis = best[0]
            correct = any(
                fault.kind == hypothesis.kind
                and fault.active_at(tick)
                and record.site in affected_sites(fault, self._topology)
                and (hypothesis.server is None or fault.target == hypothesis.server)
                for fault in self._scenario.faults
            )
        return TracedAction(
            family=self._scenario.family,
            seed=self._scenario.seed,
            tick=tick,
            action=f"{action.kind} {action.target}",
            fix=fix,
            traced=record is not None,
            hypothesis=str(best[0]) if best is not None else None,
            confidence=best[1] if best is not None else None,
            probes=len(record.probes) if record is not None else 0,
            correct=correct,
            reason=_note(record, tick) if record is not None else "",
        )


def _note(record: IncidentRecord, tick: int) -> str:
    """The record's note at ``tick``: the one naming a forecast saving if any, else the last."""
    notes = [c.reason for c in record.history if c.tick == tick and c.reason]
    return next((n for n in notes if "saves ~" in n), notes[-1] if notes else "")


def trace_run(job: tuple[str, int]) -> AuditRun:
    """Run SentinelOps on one (family, seed) and return what the audit records."""
    family, seed = job
    topology = default_topology()
    scenario = generate(family, seed, topology)
    agent = make_agent("sentinel")
    assert isinstance(agent, SentinelAgent)
    tracer = Tracer(agent, scenario, topology)
    env = simulate(scenario, tracer, topology)
    return AuditRun(
        actions=tuple(tracer.traced),
        faults=tracer.detections(env.horizon),
        incident_probes=tracer.incident_probes(),
        incident_kinds=tracer.incident_kinds(env),
        decide_ms=tuple(tracer.decide_ms),
        hours=env.horizon / 3600,
        handoffs=tracer.handoffs(),
    )


def audit(
    families: Sequence[str],
    seeds: Sequence[int],
    *,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[AuditRun]:
    """Audit SentinelOps on every (family, seed), in job order."""
    jobs = [(family, seed) for family in families for seed in seeds]
    return run_parallel(trace_run, jobs, workers=workers, progress=progress)


def format_audit(runs: Sequence[AuditRun]) -> str:
    """The audit as text: actions per family, the misses, then live detection per fault kind."""
    traced = [t for run in runs for t in run.actions]

    def line(name: str, rows: Sequence[TracedAction]) -> str:
        fixes = [t for t in rows if t.fix]
        evidence = [t for t in fixes if t.hypothesis is not None and t.probes > 0]
        named = [t for t in fixes if t.correct]
        return (
            f"{name:<14}{len(rows):>8}{sum(t.traced for t in rows):>8}{len(fixes):>7}"
            f"{len(evidence):>10}{len(named):>8}  {_share(len(named), len(fixes))}"
        )

    header = f"{'family':<14}{'actions':>8}{'traced':>8}{'fixes':>7}{'evidence':>10}{'named':>8}"
    families = sorted({t.family for t in traced})
    lines = [header, "-" * len(header)]
    lines += [line(f, [t for t in traced if t.family == f]) for f in families]
    lines.append(line("all", traced))
    wrong = [t for t in traced if t.correct is False]
    if wrong:
        lines.append("fixes whose top hypothesis named no injected fault active then:")
        lines += [
            f"  {t.family} {t.seed} t={t.tick}: {t.action} on '{t.hypothesis}' ({t.confidence:.0%})"
            for t in wrong
        ]
    lines += ["", _format_detection([f for run in runs for f in run.faults])]
    probes = [n for run in runs for n in run.incident_probes]
    if probes:
        lines.append(
            f"incidents {len(probes)}, probes per incident: mean {statistics.fmean(probes):.1f},"
            f" median {statistics.median(probes):g}, max {max(probes)}"
        )
        kinds = {
            k: sum(dict(run.incident_kinds).get(k, 0) for run in runs)
            for k in ("at a fault", "elsewhere", "false")
        }
        hours = sum(run.hours for run in runs)
        lines.append(
            f"  at a faulty site {kinds['at a fault']}, elsewhere while queries failed "
            f"{kinds['elsewhere']}, false alarms {kinds['false']} "
            f"({kinds['false'] / hours:.2f} per simulated hour over {hours:g} h)"
        )
    fixes = [t for t in traced if t.fix]
    if fixes:
        fix_probes = [t.probes for t in fixes]
        lines.append(
            f"probes behind each fix: mean {statistics.fmean(fix_probes):.1f}, "
            f"median {statistics.median(fix_probes):g}"
        )
        forecast = sum(t.forecast for t in fixes)
        rollback = sum("rolled back" in t.reason for t in fixes if not t.forecast)
        lines.append(
            f"fixes noting the forecast saving they were chosen for: {forecast} of {len(fixes)}"
            f" (restore rollbacks: {rollback}, other: {len(fixes) - forecast - rollback})"
        )
    handoffs = [ok for run in runs for ok in run.handoffs]
    lines.append(
        f"escalations {len(handoffs)}, handoff reports listing every probe and action "
        f"and naming the likeliest fault: {sum(handoffs)}"
    )
    times = sorted(ms for run in runs for ms in run.decide_ms)
    if times:
        p99 = times[min(len(times) - 1, int(0.99 * len(times)))]
        lines.append(
            f"agent decision time per tick: median {statistics.median(times):.1f} ms, "
            f"99th percentile {p99:.1f} ms, max {times[-1]:.0f} ms"
        )
    return "\n".join(lines)


def _format_detection(faults: Sequence[FaultDetection]) -> str:
    """Per fault kind: faults, detected while active, median and 90th-percentile delay."""
    header = f"{'fault kind':<14}{'faults':>7}{'detected':>10}{'median s':>10}{'p90 s':>8}"
    lines = ["live detection (incident opened while the fault was active)", header]

    def row(name: str, group: Sequence[FaultDetection]) -> str:
        delays = sorted(f.delay for f in group if f.delay is not None)
        median = f"{statistics.median(delays):g}" if delays else "-"
        p90 = f"{delays[min(len(delays) - 1, int(0.9 * len(delays)))]}" if delays else "-"
        return f"{name:<14}{len(group):>7}{len(delays):>10}{median:>10}{p90:>8}"

    for kind in sorted({f.kind for f in faults}):
        lines.append(row(kind, [f for f in faults if f.kind == kind]))
    lines.append(row("all", faults))
    return "\n".join(lines)


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "-"
