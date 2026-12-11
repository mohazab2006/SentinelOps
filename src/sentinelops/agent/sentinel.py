"""The SentinelOps agent: detection, diagnosis, planning and recovery in one loop.

Every tick the agent

1. reads its actions' status updates and finished probes;
2. scores every site with the anomaly detector and opens an incident on a site
   that alerts :data:`ALERT_PERSISTENCE` ticks
   in a row;
3. advances each open incident (see :mod:`sentinelops.agent.incident`):

   * **diagnosing** - Bayesian-network posterior from the site's latest
     window plus the incident's probes; it asks for the probe with the most
     information per second until it is confident or probing stops paying;
   * **planning** - every incident that is due is planned together
     (:func:`~sentinelops.plan.ranking.plan_incidents`), using the policy at
     the simulated time, and the best action not already tried is sent;
     waiting is a valid choice, and the incident is planned again later;
   * **awaiting approval / executing** - follows the action's status;
     a failed action sends the incident back to diagnosis (a failed restart
     is itself a clue), a blocked or rejected one back to planning;
   * **verifying** - the recovery checklist watches the site after a fix;
   * **restoring** - a withdrawn site is repaired if the plan says so, then
     brought back by a gradual restore that rolls back if it is still broken.

The environment enforces the policy (it blocks actions and holds them for
approval), so the agent only uses the policy to plan well: it does not rank
actions that would be blocked and counts the approval delay in their cost.
Everything the agent did and why is kept in :attr:`SentinelAgent.incidents`.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sentinelops.agent.handoff import HandoffInput, handoff_report
from sentinelops.agent.incident import FINAL_PHASES, IncidentPhase, IncidentRecord
from sentinelops.detect.features import WindowFeaturizer, to_matrix
from sentinelops.detect.isolation import IsolationDetector, healthy_windows
from sentinelops.diagnose.bn import DiagnosisNetwork, IntArray, fit_network
from sentinelops.diagnose.inference import Belief, posterior
from sentinelops.diagnose.probing import DEFAULT_CONFIDENCE, ProbeChoice, next_probe
from sentinelops.eval.dataset import HEALTHY, build_dataset
from sentinelops.eval.splits import Split, split_of
from sentinelops.plan.forecast import (
    DEFAULT_RESTORE_AFTER,
    ForecastConfig,
    NetworkEstimate,
    RunningAction,
)
from sentinelops.plan.ranking import (
    DEFAULT_DEADLINE_TICKS,
    Incident,
    IncidentPlan,
    RankingConfig,
    plan_incidents,
)
from sentinelops.policy.presets import HOLD_PREFIX
from sentinelops.policy.rules import Decision, RuleSet
from sentinelops.scenarios import FAMILIES, generate
from sentinelops.sim.actions import (
    ROUTING_CONVERGENCE_TICKS,
    Action,
    ActionKind,
    ActionStatus,
    ActionUpdate,
)
from sentinelops.sim.faults import FaultKind
from sentinelops.sim.probes import ProbeRequest
from sentinelops.sim.telemetry import Observation
from sentinelops.sim.topology import SiteId, Topology, default_topology
from sentinelops.verify.checklist import SiteVerifier, VerifyStatus
from sentinelops.verify.restore import GradualRestore, RestorePhase

ALERT_THRESHOLD = 0.5523
"""Detector score at which a site alerts: the best-F1 threshold that
``sentinelops report-detection`` tunes on tune seeds 100-105 with the default
detector (seed 0, healthy seeds 0-4). Frozen before any test-split run."""

ALERT_PERSISTENCE = 10
"""Consecutive above-threshold ticks before a site alerts (opens an incident).

One window over the threshold is often noise: measured on tune seeds 100-101
of every single-fault family, 1.24% of healthy site-ticks cross it. Requiring
10 in a row cuts that to 0.02%, misses no faulty site, and delays detection by
a median of 9 ticks (90th percentile 83).
"""

HEALTHY_SEEDS = range(5)
"""Fault-free runs the default detector is fitted on."""

TRAIN_SEEDS = range(10)
"""Train-split seeds per family the default diagnosis network is fitted on."""

_FAILED = frozenset({ActionStatus.FAILED, ActionStatus.BLOCKED, ActionStatus.REJECTED})
_FINAL = _FAILED | {ActionStatus.SUCCEEDED}
_ROUTING = frozenset({ActionKind.WITHDRAW, ActionKind.RESTORE})
_REPAIRS = frozenset({ActionKind.RESTART, ActionKind.REQUEST_REPAIR})


def _kind(action: Action | None) -> ActionKind | None:
    return None if action is None else action.kind


@dataclass(frozen=True, slots=True)
class SentinelModels:
    """The two learned models the agent runs on.

    Attributes:
        detector: Fitted anomaly detector (scores site windows).
        network: Fitted diagnosis network.
    """

    detector: IsolationDetector
    network: DiagnosisNetwork


def fit_models(
    topology: Topology,
    *,
    healthy_seeds: Iterable[int] = HEALTHY_SEEDS,
    train_seeds: Iterable[int] = TRAIN_SEEDS,
    families: Sequence[str] = FAMILIES,
) -> SentinelModels:
    """Fit the detector on fault-free runs and the network on labelled train runs.

    Args:
        topology: The network.
        healthy_seeds: Fault-free runs for the detector.
        train_seeds: Train-split seeds, per family, for the network.
        families: Scenario families the network learns from.

    Raises:
        ValueError: If a train seed is outside the train split (the tune and
            test runs must never be learned from).
    """
    seeds = list(train_seeds)
    outside = [seed for seed in seeds if split_of(seed) is not Split.TRAIN]
    if outside:
        raise ValueError(f"seeds {outside} are not in the train split")
    detector = IsolationDetector(seed=0).fit(healthy_windows(topology, healthy_seeds))
    scenarios = [generate(family, seed, topology) for family in families for seed in seeds]
    return SentinelModels(detector, fit_network(build_dataset(scenarios, topology)))


@functools.cache
def default_models() -> SentinelModels:
    """The default models for the default topology, fitted once per process (a few minutes)."""
    return fit_models(default_topology())


@dataclass(frozen=True, slots=True)
class SentinelConfig:
    """Settings of the agent's loop.

    Attributes:
        threshold: Detector score at which a site alerts.
        persistence: Alerting ticks in a row that open an incident.
        quiet_ticks: A diagnosing or waiting incident whose site has not
            alerted for this long is resolved (a false alarm, or a fault that
            passed by itself).
        replan_ticks: How long to wait before planning again after choosing to wait.
        max_attempts: Failed fixes (failed actions or failed verifications)
            before the incident is escalated to a human.
        restore_after: Ticks to wait, once nothing is left to fix on a
            withdrawn site, before bringing it back.
        false_alarm_hold: After an incident closes because the probes found
            nothing wrong, its site opens no new incident for this long while
            the diagnosis network, from the site's readings alone, still finds
            it healthy. Noisy monitoring can keep a healthy site above the
            alert threshold, so a fault starting during the hold is caught by
            its symptoms, not left waiting for the hold to end.
        recurrence_ticks: An incident that opens on a site this soon after the
            previous one there was resolved, and is diagnosed as the same fault,
            does not repeat the restarts and repairs that resolved it: they did
            not hold.
        restore_backoff: Wait after the first rolled-back restore; it doubles
            after each later one.
        max_restores: Rolled-back restores before the incident is escalated.
        deadline_ticks: Time an incident is given, for prioritisation.
        confidence: Probability of the likeliest hypothesis at which the agent
            stops probing and acts.
        repair_confidence: The same, when the likeliest fault is cleared by a
            repair (hardware or a site outage). A repair takes hundreds of ticks
            and a wrong one fixes nothing, while a probe takes 2-15, so a
            diagnosis that sends one must be surer: a crashed server's DNS
            probe times out 2% of the time, as dead hardware's does, and one
            such timeout alone reads as "hardware, 96%".
        ranking: Action-ranking settings; defaults if ``None``.
        forecast: Forecast settings; defaults if ``None``.

    Raises:
        ValueError: If a count is below 1, a wait is negative or a
            confidence is outside (0, 1].
    """

    threshold: float = ALERT_THRESHOLD
    persistence: int = ALERT_PERSISTENCE
    quiet_ticks: int = 30
    replan_ticks: int = 30
    max_attempts: int = 3
    restore_after: int = DEFAULT_RESTORE_AFTER
    false_alarm_hold: int = 60
    recurrence_ticks: int = 300
    restore_backoff: int = 120
    max_restores: int = 3
    deadline_ticks: int = DEFAULT_DEADLINE_TICKS
    confidence: float = DEFAULT_CONFIDENCE
    repair_confidence: float = 0.99
    ranking: RankingConfig | None = None
    forecast: ForecastConfig | None = None

    def __post_init__(self) -> None:
        """Check the counts and waits."""
        for name in ("persistence", "quiet_ticks", "replan_ticks", "max_attempts", "max_restores"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in (
            "restore_after",
            "false_alarm_hold",
            "recurrence_ticks",
            "restore_backoff",
            "deadline_ticks",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in ("confidence", "repair_confidence"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {getattr(self, name)}")


DIRECT_FIX_CONFIDENCE = 0.5
"""Probability a fault needs before a withdrawn site gets the fix that clears it."""

_DIRECT_FIXES = {
    str(FaultKind.CRASH): ActionKind.RESTART,
    str(FaultKind.EXHAUSTION): ActionKind.RESTART,
    str(FaultKind.HARDWARE): ActionKind.REQUEST_REPAIR,
    str(FaultKind.SITE_OUTAGE): ActionKind.REQUEST_REPAIR,
}

LEAK_MEMORY = 0.5
"""Memory use a leaking server shows: above every healthy reading (at most 0.44 on the
train split, the same line the rules baseline uses, D-029)."""

DOWN_SHARE = 0.5
"""A crashed or broken server answers nothing; one that answers at least this share of
what the site's busiest server answers is not down."""

_DOWN_KINDS = frozenset({str(FaultKind.CRASH), str(FaultKind.HARDWARE)})


def check_servers(
    belief: Belief,
    topology: Topology,
    memory: Mapping[str, float],
    served: Mapping[str, float],
) -> Belief:
    """Drop server faults that the server's own readings rule out.

    The network sees a site's servers only through site-level symptoms, so a
    site overloaded by a flood or by traffic rerouted from a withdrawn
    neighbour can look like a fault on one of its servers. Each server's own
    readings settle it:

    * a leak (exhaustion) always fills the server's memory, so a server
      reading below :data:`LEAK_MEMORY` is not leaking;
    * a crash or hardware fault takes the server down, so a server answering at
      least :data:`DOWN_SHARE` of what the site's busiest server answers is not
      down.

    Servers with no reading yet keep their probability. If nothing would be
    left, the belief is returned unchanged.
    """
    site_servers = topology.sites[belief.site].servers

    def ruled_out(kind: str, server: str | None) -> bool:
        if server is None:
            return False
        if kind == FaultKind.EXHAUSTION:
            return memory.get(server, 1.0) < LEAK_MEMORY
        if kind in _DOWN_KINDS and server in served:
            busiest = max(served.get(s, 0.0) for s in site_servers)
            return busiest > 0.0 and served[server] >= DOWN_SHARE * busiest
        return False

    keep = np.array([not ruled_out(h.kind, h.server) for h in belief.hypotheses])
    probs = np.where(keep, belief.probs, 0.0)
    total = float(probs.sum())
    if keep.all() or total <= 0.0:
        return belief
    probs = probs / total
    probs.flags.writeable = False
    return Belief(belief.site, belief.hypotheses, probs)


def direct_fix(belief: Belief | None) -> Action | None:
    """The fix that clears the most likely fault: restart or repair its server, or repair the site.

    ``None`` when there is no belief, the best hypothesis has no such fix (path
    loss, floods and surges pass by themselves), or it is less likely than
    :data:`DIRECT_FIX_CONFIDENCE`.
    """
    if belief is None:
        return None
    hypothesis, prob = belief.best()
    kind = _DIRECT_FIXES.get(hypothesis.kind)
    if kind is None or prob < DIRECT_FIX_CONFIDENCE:
        return None
    return Action(kind, hypothesis.server or belief.site)


def describe(action: Action) -> str:
    """A short label such as ``"restart yyz-1"`` or ``"restore lon to 50%"``."""
    label = f"{action.kind.replace('_', ' ')} {action.target}"
    if action.kind == ActionKind.RESTORE and action.weight is not None:
        return f"{label} to {action.weight:.0%}"
    return label


_HELD_BACK = {
    ActionStatus.BLOCKED: "blocked by the operator policy",
    ActionStatus.REJECTED: "rejected by the operator",
}

UNDIAGNOSED = "undiagnosed"
"""Hypothesis named in a handoff for an incident escalated before any diagnosis."""


def handoff_input(record: IncidentRecord, tick: int, reason: str) -> HandoffInput:
    """Collect an incident's evidence for the engineer handoff.

    Every probe of the incident, every update of its actions, the latest
    recovery checks and the actions the policy held back go in as they are;
    the diagnosis is the latest belief (``{UNDIAGNOSED: 1.0}`` if there is none).

    Args:
        record: The incident.
        tick: When the report is written.
        reason: Why the agent hands over.
    """
    hypotheses = dict(record.belief.kinds()) if record.belief else {UNDIAGNOSED: 1.0}
    held = [(u.action, _HELD_BACK[u.status]) for u in record.updates if u.status in _HELD_BACK]
    return HandoffInput(
        site=record.site,
        opened_tick=record.opened,
        tick=tick,
        reason=reason,
        hypotheses=hypotheses,
        probes=tuple(record.probe_log),
        actions=tuple(record.updates),
        checks=record.checks,
        policy_notes=tuple(held),
    )


class SentinelAgent:
    """Detects, diagnoses, plans and recovers incidents (the agent being evaluated).

    Args:
        models: Fitted detector and network; ``None`` uses :func:`default_models`
            (fitted on first use, for the default topology).
        config: Loop settings; defaults if ``None``.
        policy: The operator policy, used for planning only (the environment
            enforces it). :func:`~sentinelops.eval.harness.simulate` passes it
            through :meth:`use_policy`.

    Attributes:
        incidents: Every incident of the run, in the order opened.
    """

    name = "sentinel"

    def __init__(
        self,
        models: SentinelModels | None = None,
        config: SentinelConfig | None = None,
        *,
        policy: RuleSet | None = None,
    ) -> None:
        """Store the settings; call :meth:`reset` before acting."""
        self._models = models
        self.config = config or SentinelConfig()
        self.policy = policy
        self._topology: Topology | None = None
        self.incidents: list[IncidentRecord] = []

    def use_policy(self, policy: RuleSet | None) -> None:
        """Plan with ``policy`` from now on."""
        self.policy = policy

    def reset(self, topology: Topology) -> None:
        """Forget the previous run and prepare for ``topology``."""
        models = self._models or default_models()
        self._detector = models.detector
        self._network = models.network
        self._topology = topology
        self._featurizer = WindowFeaturizer(topology)
        self._streak = dict.fromkeys(topology.sites, 0)
        self._quiet = dict.fromkeys(topology.sites, 0)
        self._hold_until = dict.fromkeys(topology.sites, 0)
        self._mem: dict[str, float] = {}
        self._served: dict[str, float] = {}
        self._levels: dict[SiteId, IntArray] = {}
        self.incidents = []
        self._by_site: dict[SiteId, IncidentRecord] = {}
        self._human_sites: set[SiteId] = set()  # escalated: left to an engineer
        self._probing: dict[ProbeRequest, IncidentRecord] = {}
        self._sent: dict[Action, IncidentRecord] = {}  # sent, no status seen yet
        self._owners: dict[int, IncidentRecord] = {}  # action id -> incident
        self._running: dict[int, RunningAction] = {}
        self._limits: dict[SiteId, float] = {}
        self._estimate: NetworkEstimate | None = None

    # ------------------------------------------------------------------ the loop

    def act(self, obs: Observation) -> Sequence[Action | ProbeRequest]:
        """Advance every incident by one tick and return the actions and probes to send.

        Raises:
            RuntimeError: If called before :meth:`reset`.
        """
        if self._topology is None:
            raise RuntimeError("call reset(topology) before act()")
        tick = obs.tick
        for server, telemetry in obs.servers.items():
            if telemetry.mem is not None:
                self._mem[server] = telemetry.mem
            if telemetry.served_qps is not None:
                self._served[server] = telemetry.served_qps
        for update in obs.action_updates:
            self._absorb_update(update)
        for result in obs.probe_results:
            owner = self._probing.pop(result.request, None)
            if owner is not None and owner.phase == IncidentPhase.DIAGNOSING:
                owner.probes.append(result)
                owner.probe_log.append(result)
        self._estimate = NetworkEstimate.from_observation(
            obs,
            self._topology,
            limits=self._limits,
            running=tuple(self._running.values()),
            previous=self._estimate,
        )
        self._detect(obs)

        requests: list[Action | ProbeRequest] = []
        due: list[IncidentRecord] = []
        for record in self._open():
            if record.phase == IncidentPhase.DETECTED:
                record.move(tick, IncidentPhase.DIAGNOSING, "diagnosing")
            if record.phase == IncidentPhase.DIAGNOSING:
                self._diagnose(record, tick, requests)
            elif record.phase == IncidentPhase.VERIFYING:
                self._verify(record, obs)
            elif record.phase == IncidentPhase.RESTORING:
                self._restore(record, obs, requests, due)
            if record.phase == IncidentPhase.PLANNING:
                self._watch(record, tick, requests)
                if record.open and tick >= record.wait_until:
                    due.append(record)
        if due:
            self._plan(due, obs, requests)
        return requests

    def _open(self) -> list[IncidentRecord]:
        return [r for r in self.incidents if r.open]

    def _send(
        self, record: IncidentRecord, action: Action, requests: list[Action | ProbeRequest]
    ) -> None:
        record.action = action
        self._sent[action] = record
        requests.append(action)

    # ------------------------------------------------------------------ detection

    def _detect(self, obs: Observation) -> None:
        vectors = self._featurizer.update(obs)
        if not vectors:
            return  # still warming up
        scores = self._detector.score(to_matrix(list(vectors.values())))
        levels = self._network.levels(to_matrix(list(vectors.values())))
        for row, (site, score) in enumerate(zip(vectors, scores.tolist(), strict=True)):
            self._levels[site] = levels[row]
            above = score >= self.config.threshold
            self._streak[site] = self._streak[site] + 1 if above else 0
            self._quiet[site] = 0 if above else self._quiet[site] + 1
            if self._streak[site] < self.config.persistence:
                continue
            if obs.tick < self._hold_until[site] and self._looks_healthy(site):
                continue
            current = self._by_site.get(site)
            if site in self._human_sites or (current is not None and current.open):
                continue
            record = IncidentRecord(
                len(self.incidents), site, obs.tick, obs.tick + self.config.deadline_ticks
            )
            if current is not None and self._recurred(current, obs.tick):
                record.previous = current
            self.incidents.append(record)
            self._by_site[site] = record

    def _looks_healthy(self, site: SiteId) -> bool:
        """Whether the network, from ``site``'s latest window alone, finds nothing wrong."""
        assert self._topology is not None
        belief = posterior(self._network, site, self._topology, levels=self._levels.get(site))
        return belief.best()[0].kind == HEALTHY

    def _belief(self, record: IncidentRecord, *, faults_only: bool = False) -> Belief:
        """The posterior for ``record``'s site, checked against each server's own readings."""
        assert self._topology is not None
        belief = posterior(
            self._network,
            record.site,
            self._topology,
            levels=self._levels.get(record.site),
            probes=record.probes,
            exclude_healthy=faults_only,
        )
        return check_servers(belief, self._topology, self._mem, self._served)

    def _recurred(self, previous: IncidentRecord, tick: int) -> bool:
        """Whether a new incident on ``previous``'s site means its fix did not hold."""
        resolved = previous.history[-1]
        return (
            resolved.phase == IncidentPhase.RESOLVED
            and bool(previous.fixes)
            and tick - resolved.tick <= self.config.recurrence_ticks
        )

    # ------------------------------------------------------------------ phases

    def _diagnose(
        self, record: IncidentRecord, tick: int, requests: list[Action | ProbeRequest]
    ) -> None:
        if record in self._probing.values():
            return  # one probe at a time; the next choice depends on its outcome
        if self._quiet[record.site] >= self.config.quiet_ticks:
            record.move(tick, IncidentPhase.RESOLVED, "site stopped alerting")
            return
        assert self._topology is not None
        belief = self._belief(record)
        record.working = belief
        choice = self._next_probe(belief, len(record.probes))
        if choice.probe is None and not record.probes and belief.best()[0].kind == HEALTHY:
            # "No fault found" must rest on a test: probe for the likeliest faults first.
            faults = self._belief(record, faults_only=True)
            choice = self._next_probe(faults, 0)
        if choice.probe is not None:
            self._probing[choice.probe] = record
            requests.append(choice.probe)
            return
        record.belief = belief
        hypothesis, prob = belief.best()
        if hypothesis.kind == HEALTHY:  # the probes found nothing wrong: a false alarm
            self._lift_limit(record, tick, requests)
            record.move(tick, IncidentPhase.RESOLVED, f"no fault found ({prob:.0%} healthy)")
            self._hold_until[record.site] = tick + self.config.false_alarm_hold
            return
        record.wait_until = tick
        record.move(tick, IncidentPhase.PLANNING, f"{hypothesis} ({prob:.0%}, {choice.stop})")
        previous = record.previous
        same_cause = (
            previous is not None
            and previous.belief is not None
            and previous.belief.best()[0] == hypothesis
        )
        if previous is not None and same_cause:  # the same fault again: its fix did not hold
            record.tried |= previous.fixes
            record.note(tick, "same fault soon after a fix; not repeating that fix")

    def _next_probe(self, belief: Belief, probes_used: int) -> ProbeChoice:
        """Choose the next probe for ``belief``, or why probing stops.

        The most information per second of waiting, until the agent is sure
        enough to act (:meth:`_confidence`) or the probe budget is spent.
        """
        assert self._topology is not None
        return next_probe(
            self._network,
            belief,
            self._topology,
            probes_used=probes_used,
            confidence=self._confidence(belief),
        )

    def _confidence(self, belief: Belief) -> float:
        """How sure the agent must be of ``belief``'s likeliest hypothesis to act on it."""
        if _DIRECT_FIXES.get(belief.best()[0].kind) == ActionKind.REQUEST_REPAIR:
            return self.config.repair_confidence
        return self.config.confidence

    def _watch(
        self, record: IncidentRecord, tick: int, requests: list[Action | ProbeRequest]
    ) -> None:
        """While planning or waiting, resolve the incident once its site goes quiet.

        A rate limit set for the incident is lifted then: the attack is over.
        """
        if record.action is not None or self._quiet[record.site] < self.config.quiet_ticks:
            return
        self._lift_limit(record, tick, requests)
        record.move(tick, IncidentPhase.RESOLVED, "site stopped alerting")

    def _lift_limit(
        self, record: IncidentRecord, tick: int, requests: list[Action | ProbeRequest]
    ) -> None:
        """Lift the rate limit ``record`` set on its site, if it is still in place."""
        if not (record.rate_limited and record.site in self._limits):
            return
        lift = Action(ActionKind.CLEAR_RATE_LIMIT, record.site)
        self._sent[lift] = record
        requests.append(lift)
        record.note(tick, describe(lift))

    def _verify(self, record: IncidentRecord, obs: Observation) -> None:
        assert record.verifier is not None
        status = record.verifier.update(obs.tick, obs.sites[record.site])
        record.checks = record.verifier.last_checks
        if status == VerifyStatus.PASSED:
            record.move(obs.tick, IncidentPhase.RESOLVED, "recovery checklist passed")
        elif status == VerifyStatus.FAILED:
            record.verifier = None
            self._failed_fix(record, obs.tick, "recovery checklist failed")

    def _restore(
        self,
        record: IncidentRecord,
        obs: Observation,
        requests: list[Action | ProbeRequest],
        due: list[IncidentRecord],
    ) -> None:
        tick = obs.tick
        if record.action is not None:
            return  # a fix, restore step or rollback is still under way
        if record.restore is not None:
            step = record.restore.update(tick, obs.sites[record.site])
            if step.phase == RestorePhase.DONE:
                record.move(tick, IncidentPhase.RESOLVED, "site fully restored and verified")
            elif step.phase == RestorePhase.ROLLED_BACK:
                assert step.action is not None
                self._send(record, step.action, requests)  # withdraw it again
                record.restore = None
                record.restores += 1
                if record.restores >= self.config.max_restores:
                    self._escalate(record, tick, f"{record.restores} restores rolled back")
                else:
                    backoff = self.config.restore_backoff * 2 ** (record.restores - 1)
                    record.wait_until = tick + backoff
                    record.note(tick, f"restore rolled back; trying again in {backoff} ticks")
            elif step.action is not None:
                self._send(record, step.action, requests)
            return
        if tick < record.wait_until:
            return
        if record.ready_to_restore or record.restores or record.belief is None:
            self._start_restore(record, tick, requests)
        else:
            due.append(record)  # planned with the others: fix it while out, or bring it back

    def _plan(
        self,
        due: list[IncidentRecord],
        obs: Observation,
        requests: list[Action | ProbeRequest],
    ) -> None:
        assert self._topology is not None and self._estimate is not None
        for record in due:
            if record.phase == IncidentPhase.PLANNING:
                self._refresh_belief(record, obs.tick)
        due = [r for r in due if r.phase != IncidentPhase.DIAGNOSING]  # sent back to probe
        if not due:
            return
        planned = [r for r in self._open() if r.belief is not None]
        plans = plan_incidents(
            self._estimate,
            [Incident(r.belief, r.deadline) for r in planned if r.belief is not None],
            self._topology,
            policy=self.policy,
            when=obs.calendar,
            config=self.config.ranking,
            forecast=self.config.forecast,
        )
        by_site = {plan.incident.site: plan for plan in plans}
        for record in due:
            self._choose(record, by_site[record.site], obs, requests)

    def _refresh_belief(self, record: IncidentRecord, tick: int) -> None:
        """Update a planning incident's diagnosis from the site's latest windows.

        A rate limit the incident set changes the very readings the network
        reads: the queries it drops look like an outage or a broken server. So
        while the limit holds, the diagnosis that justified it stands. If the
        readings come to point to a fault with a direct fix (a restart or a
        repair), that is checked with probes before anything is done, since a
        limit can mimic the symptoms but not the probe results.
        """
        belief = self._belief(record)
        new = belief.best()[0]
        held = record.belief
        if not record.rate_limited or held is None or new.kind == held.best()[0].kind:
            record.belief = belief
        elif new.kind in _DIRECT_FIXES:
            record.probes.clear()
            record.working = None
            reason = f"readings point to {new} while rate-limited; probing"
            record.move(tick, IncidentPhase.DIAGNOSING, reason)

    def _choose(
        self,
        record: IncidentRecord,
        plan: IncidentPlan,
        obs: Observation,
        requests: list[Action | ProbeRequest],
    ) -> None:
        tick = obs.tick
        withdrawn = record.phase == IncidentPhase.RESTORING
        # A fix must beat waiting (score 0) and, for a withdrawn site, also
        # bringing it back as it is (the agent restores it soon either way).
        baseline = 0.0
        direct = None
        if withdrawn:
            back = [r.score for r in plan.ranking.ranked if _kind(r.action) == ActionKind.RESTORE]
            baseline = max([0.0, *back])
            direct = direct_fix(record.belief)
        # While the site is out, the fix for its diagnosed fault comes first: it
        # moves no traffic, and bringing the site back with the fault fails again.
        # (Blocked actions are never ranked, so a blocked fix is simply absent.)
        ranking = sorted(plan.ranking.ranked, key=lambda r: direct is None or r.action != direct)
        for ranked in ranking:  # best first, after the direct fix
            action = ranked.action
            if ranked.score <= baseline and (direct is None or action != direct):
                break
            if action is None or action in record.tried or (withdrawn and action.kind in _ROUTING):
                continue
            self._send(record, action, requests)
            reason = f"{describe(action)} (saves ~{ranked.reduction:,.0f} failed queries)"
            if withdrawn:
                record.note(tick, f"while withdrawn: {reason}")
            else:
                record.move(tick, IncidentPhase.EXECUTING, reason)
            return
        if withdrawn:
            record.ready_to_restore = True
            record.wait_until = tick + self.config.restore_after
            record.note(
                tick, f"nothing to fix while out; restoring in {self.config.restore_after} ticks"
            )
            return
        record.wait_until = tick + self.config.replan_ticks
        hold = self._hold_on(record, obs)
        reason = "waiting is best" if hold is None else hold
        if record.history[-1].reason != reason:
            record.move(tick, IncidentPhase.PLANNING, reason)

    def _hold_on(self, record: IncidentRecord, obs: Observation) -> str | None:
        """Why a maintenance hold keeps the agent from fixing ``record``, if one does.

        A hold on the site blocks every action there; a hold on one server
        blocks only actions on that server, such as restarting it. The fix the
        diagnosis calls for is checked first, then the site itself, so the
        incident names the hold that stops it (``"not acting on lon-1:
        maintenance hold on lon-1: disk swap"``) and the operator sees why.
        """
        if self.policy is None:
            return None
        fix = direct_fix(record.belief)
        candidates = [Action(ActionKind.WITHDRAW, record.site)]
        if fix is not None:
            candidates.insert(0, fix)
        weekday, hour = obs.calendar.weekday, obs.calendar.hour
        for action in candidates:
            decision, rule = self.policy.explain(action, weekday, hour)
            if (
                decision == Decision.BLOCK
                and rule is not None
                and rule.name.startswith(HOLD_PREFIX)
            ):
                return f"not acting on {action.target}: {rule.name}"
        return None

    def _start_restore(
        self, record: IncidentRecord, tick: int, requests: list[Action | ProbeRequest]
    ) -> None:
        assert self._topology is not None
        record.restore = GradualRestore(record.site, self._topology)
        first = record.restore.start(tick).action
        assert first is not None
        self._send(record, first, requests)
        record.note(tick, f"bringing {record.site} back in steps")

    # ------------------------------------------------------------------ action updates

    def _absorb_update(self, update: ActionUpdate) -> None:
        record = self._owners.get(update.action_id)
        if record is None:
            record = self._sent.pop(update.action, None)
            if record is None:
                return
            self._owners[update.action_id] = record
        record.updates.append(update)
        self._track(update)
        if record.phase in FINAL_PHASES or update.action != record.action:
            return
        tick, status = update.tick, update.status
        if record.phase == IncidentPhase.RESTORING:
            self._restoring_update(record, update)
        elif status == ActionStatus.PENDING_APPROVAL:
            if record.phase != IncidentPhase.AWAITING_APPROVAL:
                record.move(
                    tick,
                    IncidentPhase.AWAITING_APPROVAL,
                    f"{describe(update.action)} needs approval",
                )
        elif status == ActionStatus.APPROVED:
            record.move(tick, IncidentPhase.EXECUTING, "approved")
        elif status == ActionStatus.SUCCEEDED:
            record.action = None
            if update.action.kind in _REPAIRS:
                record.fixes.add(update.action)
            label = f"{describe(update.action)} succeeded"
            if update.action.kind == ActionKind.WITHDRAW:
                record.wait_until = tick  # plan any fix while it is out right away
                record.move(tick, IncidentPhase.RESTORING, label)
            elif update.action.kind == ActionKind.RATE_LIMIT:
                # A mitigation, not a fix: the attack goes on, so the checklist
                # can't pass. Keep the limit and watch until the site is quiet.
                record.rate_limited = True
                record.tried.add(Action(ActionKind.CLEAR_RATE_LIMIT, record.site))
                record.wait_until = tick + self.config.replan_ticks
                record.move(tick, IncidentPhase.PLANNING, f"{label}; watching")
            else:
                assert self._topology is not None
                record.verifier = SiteVerifier(record.site, self._topology, tick + 1)
                record.move(tick, IncidentPhase.VERIFYING, label)
        elif status in _FAILED:
            record.action = None
            record.tried.add(update.action)
            label = f"{describe(update.action)} {status.replace('_', ' ')}"
            if status == ActionStatus.FAILED:
                self._failed_fix(record, tick, label)
            else:
                record.wait_until = tick
                record.move(tick, IncidentPhase.PLANNING, label)

    def _restoring_update(self, record: IncidentRecord, update: ActionUpdate) -> None:
        """A fix, restore step or rollback of a withdrawn site changed status."""
        status, tick = update.status, update.tick
        if status not in _FINAL:
            return
        record.action = None
        if status == ActionStatus.SUCCEEDED:
            if update.action.kind not in _ROUTING:
                record.ready_to_restore = True
                record.wait_until = tick + self.config.restore_after
            return
        if update.action.kind in _ROUTING:
            # The site can't be moved (restore or rollback refused): a human must look.
            self._escalate(record, tick, f"{describe(update.action)} {status.replace('_', ' ')}")
            return
        record.tried.add(update.action)
        record.attempts += int(status == ActionStatus.FAILED)
        if record.attempts >= self.config.max_attempts:
            self._escalate(record, tick, f"{record.attempts} fixes failed")

    def _track(self, update: ActionUpdate) -> None:
        """Keep the running actions and rate limits the planner's estimate needs."""
        action = update.action
        if update.status == ActionStatus.RUNNING:
            self._running[update.action_id] = RunningAction(
                action, update.tick + self._duration(action)
            )
        elif update.status in _FINAL:
            self._running.pop(update.action_id, None)
        if update.status == ActionStatus.SUCCEEDED:
            site = SiteId(action.target)
            if action.kind == ActionKind.RATE_LIMIT and action.limit_qps is not None:
                self._limits[site] = action.limit_qps
            elif action.kind == ActionKind.CLEAR_RATE_LIMIT:
                self._limits.pop(site, None)

    def _duration(self, action: Action) -> int:
        forecast = self.config.forecast or ForecastConfig()
        if action.kind == ActionKind.RESTART:
            return forecast.restart_ticks
        if action.kind == ActionKind.REQUEST_REPAIR:
            return forecast.repair_ticks
        if action.kind in _ROUTING:
            return ROUTING_CONVERGENCE_TICKS
        return 0

    def _failed_fix(self, record: IncidentRecord, tick: int, reason: str) -> None:
        record.attempts += 1
        if record.attempts >= self.config.max_attempts:
            self._escalate(record, tick, f"{reason}; {record.attempts} fixes failed")
            return
        record.probes.clear()  # the site has changed: diagnose afresh
        record.working = None
        record.move(tick, IncidentPhase.DIAGNOSING, reason)

    def _escalate(self, record: IncidentRecord, tick: int, reason: str) -> None:
        record.action = None
        record.move(tick, IncidentPhase.ESCALATED, reason)
        self._human_sites.add(record.site)
        assert self._topology is not None
        record.handoff = handoff_report(handoff_input(record, tick, reason), self._topology)
