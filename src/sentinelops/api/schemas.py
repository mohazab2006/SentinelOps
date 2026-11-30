"""Messages of the console API, as typed models (their JSON is the wire format).

Every message the server sends carries only what an operator could know:
telemetry, the detector's verdict, the agent's own actions, probes and
incidents, and the approval requests. Ground truth (which fault was injected,
and when) never leaves the server, so the console cannot show more than the
agent sees. The console sends one message back: a :class:`Decision` on an
approval request.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Status = Literal["warmup", "ok", "watch", "alert"]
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
    """A client region (where queries come from)."""

    id: str
    name: str
    lat: float
    lon: float


class TopologyInfo(_Message):
    """The static network: sites and client regions."""

    sites: list[SiteInfo]
    regions: list[RegionInfo]


class Options(_Message):
    """What a live run can be started with."""

    families: list[str]
    agents: list[str]
    presets: list[str]
    horizon: int
    alert_threshold: float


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
    most likely first); ``action`` is what it is asking for, running or
    verifying, if anything.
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
    family: str
    seed: int
    agent: str
    preset: str
    horizon: int
    alert_threshold: float


class TickFrame(_Message):
    """One simulated tick.

    Every site's state, the operator-visible events, the agent's incidents
    (empty for agents that don't track any) and the approval requests still
    waiting for the operator.
    """

    type: Literal["tick"] = "tick"
    tick: int
    sites: dict[str, SiteState]
    events: list[dict[str, str | int | float | bool | None]]
    incidents: list[IncidentView] = []
    approvals: list[ApprovalView] = []


class Preparing(_Message):
    """The run waits for something slow (the agent's models) before its first tick."""

    type: Literal["preparing"] = "preparing"
    message: str


class Decision(_Message):
    """Sent by the console: the operator approves or rejects a request."""

    type: Literal["decide"] = "decide"
    request_id: int
    approve: bool


class RunFinished(_Message):
    """Last message of a live run."""

    type: Literal["run_finished"] = "run_finished"
    tick: int
    legit_failure_share: float


class ErrorMessage(_Message):
    """The run could not start (bad parameters)."""

    type: Literal["error"] = "error"
    message: str
