"""Messages of the console API, as typed models (their JSON is the wire format).

Every message the server sends carries only what an operator could know:
telemetry, the detector's verdict, the agent's own actions, probes and
incidents, and the approval requests. Ground truth (which fault was injected,
and when) never leaves the server, so the console cannot show more than the
agent sees. The console sends :data:`ConsoleMessage` values back: a
:class:`Decision` on an approval request, a maintenance hold or its release, a
chaos injection, and pause/speed changes. Faults the operator injects are shown
back to the console (the operator knows them); scheduled faults never are.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["warmup", "ok", "watch", "alert"]

ServerStatus = Literal["ok", "busy", "down", "idle", "unknown"]
"""A site's state on the globe (see :class:`SiteState`)."""


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True)


class SiteInfo(_Message):
    """A site of the network, for placing it on the globe."""

    id: str
    name: str
    lat: float
    lon: float
    servers: list[str]


class RegionInfo(_Message):
    """A client region (where queries come from) and its anycast site order, best first."""

    id: str
    name: str
    lat: float
    lon: float
    preferences: list[str] = []


class TopologyInfo(_Message):
    """The static network: sites and client regions."""

    sites: list[SiteInfo]
    regions: list[RegionInfo]


class ChaosKind(_Message):
    """A fault the operator can inject, and what it can target."""

    kind: str
    target_type: Literal["server", "site", "region"]
    targets: list[str]


class Options(_Message):
    """What a live run can be started with (``calm`` is a run with no scheduled faults)."""

    families: list[str]
    agents: list[str]
    presets: list[str]
    horizon: int
    alert_threshold: float
    chaos: list[ChaosKind] = []
    max_reason_length: int = 60


class SiteState(_Message):
    """One site at one tick, as monitoring and the detector see it.

    Telemetry readings are ``None`` when missing. ``score`` is ``None`` during
    the detector's warm-up, before the first full window. ``status`` is
    ``"warmup"`` then; ``"watch"`` when this tick's score reaches the alert
    threshold; ``"alert"`` once it has done so for ``ALERT_PERSISTENCE``
    ticks in a row; otherwise ``"ok"``.
    """

    qps: float | None
    p95_latency_ms: float | None
    loss: float | None
    fail_ratio: float | None
    announced: bool
    weight: float
    score: float | None
    status: Status


class ServerState(_Message):
    """One server at one tick, as monitoring sees it (never ground truth).

    ``served_qps`` comes from the site's load balancer; ``cpu`` and ``mem``
    from the host, ``None`` when it can't be reached or a reading is missing.
    ``status`` reads them: ``"idle"`` while its site is withdrawn (no traffic
    to serve); ``"down"`` when it serves nothing while its site receives
    traffic; ``"busy"`` at :data:`~sentinelops.api.app.BUSY_CPU` CPU or
    :data:`~sentinelops.api.app.BUSY_MEM` memory and above; ``"ok"``
    otherwise; ``"unknown"`` before its first reading.
    """

    site: str
    served_qps: float | None
    cpu: float | None
    mem: float | None
    status: ServerStatus


class Hypothesis(_Message):
    """One fault kind and how likely the agent thinks it is."""

    kind: str
    probability: float


class PhaseStep(_Message):
    """One step of an incident's history."""

    tick: int
    phase: str
    reason: str


class Handoff(_Message):
    """The engineer handoff report of an escalated incident."""

    title: str
    reason: str
    recommendation: str
    markdown: str


class IncidentView(_Message):
    """One incident as the agent tracks it.

    ``hypotheses`` are the agent's latest diagnosis (kinds at 1% or more,
    most likely first); ``suspect`` is the server its most likely hypothesis
    names, if that is a server fault (``None`` for site-wide causes, a healthy
    site, or before diagnosis); ``action`` is what it is asking for, running
    or verifying, if anything.
    """

    id: int
    site: str
    opened: int
    phase: str
    action: str | None
    attempts: int
    hypotheses: list[Hypothesis]
    history: list[PhaseStep]
    handoff: Handoff | None
    suspect: str | None = None


class ApprovalView(_Message):
    """An action waiting for the operator's decision."""

    request_id: int
    action: str
    kind: str
    target: str
    requested_tick: int
    reason: str


class RunStarted(_Message):
    """First message of a live run."""

    type: Literal["run_started"] = "run_started"
    run_id: int
    """Numbers the server's runs from 1, so the console can say which one to forget."""
    family: str
    seed: int
    agent: str
    preset: str
    horizon: int
    alert_threshold: float


class HoldView(_Message):
    """A maintenance hold the operator put on a site or one server: the agent must not act on it.

    ``target`` is what is held (``"lon"`` or ``"lon-1"``); ``site`` is the site
    it is in, so the console can mark the site either way.
    """

    target: str
    site: str
    reason: str
    since: int


class ChaosView(_Message):
    """A fault: one the operator injected, or one active now (``onset``: its first tick)."""

    kind: str
    target: str
    onset: int


class TickFrame(_Message):
    """One simulated tick.

    Every site's and server's state, the operator-visible events, the agent's incidents
    (empty for agents that don't track any) and the approval requests still
    waiting for the operator. ``active`` is ground truth for the operator's
    display (the faults in effect this tick, scheduled or injected and not yet
    cleared); the agent never sees it.
    """

    type: Literal["tick"] = "tick"
    tick: int
    sites: dict[str, SiteState]
    events: list[dict[str, str | int | float | bool | None]]
    servers: dict[str, ServerState] = {}
    incidents: list[IncidentView] = []
    approvals: list[ApprovalView] = []
    holds: list[HoldView] = []
    chaos: list[ChaosView] = []
    active: list[ChaosView] = []


class CatchUp(_Message):
    """Frames a rejoining console missed, oldest first: it rebuilds its replay from them."""

    type: Literal["catch_up"] = "catch_up"
    frames: list[TickFrame]


class Preparing(_Message):
    """The run waits for something slow (the agent's models) before its first tick."""

    type: Literal["preparing"] = "preparing"
    message: str


class Decision(_Message):
    """Sent by the console: the operator approves or rejects a request."""

    type: Literal["decide"] = "decide"
    request_id: int
    approve: bool


class Hold(_Message):
    """Sent by the console: put a site or server on maintenance hold (from the next tick)."""

    type: Literal["hold"] = "hold"
    target: str
    reason: str = Field(default="", max_length=60)


class Release(_Message):
    """Sent by the console: lift the maintenance hold on a site or server."""

    type: Literal["release"] = "release"
    target: str


class Inject(_Message):
    """Sent by the console: inject a fault, starting at the next tick."""

    type: Literal["inject"] = "inject"
    kind: str
    target: str


class Playback(_Message):
    """Sent by the console to pause, resume or change speed; echoed back when applied."""

    type: Literal["playback"] = "playback"
    paused: bool | None = None
    speed: float | None = Field(default=None, gt=0, le=1000)


ConsoleMessage = Annotated[
    Decision | Hold | Release | Inject | Playback, Field(discriminator="type")
]
"""Anything the console may send during a live run."""


class Notice(_Message):
    """A console request the server could not apply (the run goes on)."""

    type: Literal["notice"] = "notice"
    message: str


class RunFinished(_Message):
    """Last message of a live run."""

    type: Literal["run_finished"] = "run_finished"
    tick: int
    legit_failure_share: float


class ErrorMessage(_Message):
    """The run could not start (bad parameters)."""

    type: Literal["error"] = "error"
    message: str


class EvaluationRow(_Message):
    """One paired comparison: candidate minus baseline failure share, with its 95% interval.

    Shares are fractions (0.0143 is 1.43%); ``better``/``worse`` count the runs
    where the candidate failed fewer/more legitimate queries than the baseline.
    """

    label: str
    candidate: str
    baseline: str
    n: int
    candidate_mean: float
    baseline_mean: float
    difference: float
    low: float
    high: float
    better: int
    worse: int


class EvaluationSection(_Message):
    """One experiment's comparisons (``headline``, ``stress`` or ``ablations``)."""

    name: str
    title: str
    rows: list[EvaluationRow]


class PresetRow(_Message):
    """Mean failure share and approval requests of one agent under one autonomy preset."""

    preset: str
    agent: str
    failure_share: float
    approvals: float


class Evaluation(_Message):
    """The saved experiments' results; empty if ``sentinelops experiment`` has not run."""

    source: str
    sections: list[EvaluationSection]
    presets: list[PresetRow]
