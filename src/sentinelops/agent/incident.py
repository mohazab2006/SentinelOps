"""The lifecycle of one incident: what the agent knows and is doing about a site.

An incident is opened when the detector keeps alerting on a site and moves
through these phases::

    DIAGNOSING -> PLANNING -> AWAITING_APPROVAL -> EXECUTING -> VERIFYING -> RESOLVED
                     ^            (if needed)                       |
                     +------------ failed, blocked or rejected -----+
    EXECUTING (a withdrawal) -> RESTORING -> RESOLVED
    any phase -> ESCALATED (attempts used up, or a restore rolled back for good)

DETECTED is the phase an incident has on the tick it opens. PLANNING may
choose to wait (a harmless surge, or a fault that is cheaper to ride out); the
incident then stays in PLANNING, is planned again later and is resolved once
the site stops alerting. RESOLVED and ESCALATED are final: an escalated
incident belongs to a human, so the agent leaves its site alone.

Every phase change is kept in :attr:`IncidentRecord.history` with the tick and
a short reason, so the console and the engineer handoff can show exactly what
the agent did and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from sentinelops.agent.handoff import HandoffReport
from sentinelops.diagnose.inference import Belief
from sentinelops.sim.actions import Action, ActionUpdate
from sentinelops.sim.probes import ProbeResult
from sentinelops.sim.topology import SiteId
from sentinelops.verify.checklist import CheckResult, SiteVerifier
from sentinelops.verify.restore import GradualRestore


class IncidentPhase(StrEnum):
    """Where an incident stands."""

    DETECTED = "detected"
    DIAGNOSING = "diagnosing"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RESTORING = "restoring"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


FINAL_PHASES = frozenset({IncidentPhase.RESOLVED, IncidentPhase.ESCALATED})
"""Phases an incident never leaves."""


@dataclass(frozen=True, slots=True)
class PhaseChange:
    """One step of an incident's history.

    Attributes:
        tick: When it happened.
        phase: The phase entered.
        reason: Why, in a few words (e.g. ``"restart yyz-1 succeeded"``).
    """

    tick: int
    phase: IncidentPhase
    reason: str


@dataclass(eq=False, slots=True)
class IncidentRecord:
    """Everything the agent tracks about one incident.

    Attributes:
        incident_id: 0, 1, 2, ... in the order incidents were opened.
        site: The alerting site.
        opened: Tick the incident was opened.
        deadline: Tick by which it should be fixed (for prioritisation).
        phase: The current phase.
        history: Every phase change, oldest first.
        probes: Finished probes of the current diagnosis.
        probe_log: Every finished probe of the incident, across diagnoses (the
            current diagnosis starts afresh after a failed fix; the handoff
            still shows them all).
        updates: Every status update of the incident's actions, oldest first
            (the evidence for the engineer handoff).
        belief: The latest diagnosis, or ``None`` before the first.
        working: The belief while tests are still running, for display only (the
            console shows it during DIAGNOSING; decisions use ``belief``).
        action: The action being authorised, run or verified, if any.
        attempts: Fixes tried so far (each failed one counts).
        tried: Actions that failed, were blocked or were rejected; not chosen again.
        fixes: Actions that succeeded for this incident.
        verifier: Checks the site after a fix, while VERIFYING.
        restore: Brings a withdrawn site back, while RESTORING.
        restores: Gradual restores rolled back so far.
        rate_limited: The agent rate-limited the site for this incident; the
            limit stays until the site goes quiet.
        ready_to_restore: Nothing is left to fix while the site is withdrawn
            (a fix succeeded, or the plan has none), so the next step is to
            bring it back.
        wait_until: In PLANNING or RESTORING, the first tick to act again.
        checks: The latest recovery checks, kept after verification ends.
        handoff: The engineer handoff report, once the incident is escalated.
    """

    incident_id: int
    site: SiteId
    opened: int
    deadline: int
    phase: IncidentPhase = IncidentPhase.DETECTED
    history: list[PhaseChange] = field(default_factory=list)
    probes: list[ProbeResult] = field(default_factory=list)
    probe_log: list[ProbeResult] = field(default_factory=list)
    updates: list[ActionUpdate] = field(default_factory=list)
    belief: Belief | None = None
    working: Belief | None = None
    action: Action | None = None
    attempts: int = 0
    tried: set[Action] = field(default_factory=set)
    fixes: set[Action] = field(default_factory=set)
    previous: IncidentRecord | None = None
    verifier: SiteVerifier | None = None
    restore: GradualRestore | None = None
    restores: int = 0
    rate_limited: bool = False
    ready_to_restore: bool = False
    wait_until: int = 0
    checks: tuple[CheckResult, ...] = ()
    handoff: HandoffReport | None = None

    def __post_init__(self) -> None:
        """Record the opening phase."""
        self.history.append(PhaseChange(self.opened, self.phase, "detector alert"))

    @property
    def open(self) -> bool:
        """Whether the incident still needs the agent."""
        return self.phase not in FINAL_PHASES

    def move(self, tick: int, phase: IncidentPhase, reason: str) -> None:
        """Enter ``phase`` at ``tick`` and record why.

        Raises:
            RuntimeError: If the incident is already resolved or escalated.
        """
        if not self.open:
            raise RuntimeError(f"incident {self.incident_id} is already {self.phase}")
        self.phase = phase
        self.history.append(PhaseChange(tick, phase, reason))

    def note(self, tick: int, reason: str) -> None:
        """Record a step taken without changing phase (e.g. a repair while withdrawn)."""
        self.history.append(PhaseChange(tick, self.phase, reason))
