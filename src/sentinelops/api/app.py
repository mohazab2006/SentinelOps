"""The console API: the static network over HTTP, live runs over a WebSocket.

A browser opens ``/ws/live?family=crash&seed=3&agent=sentinel&preset=balanced``
and the server plays that scenario tick by tick under the preset's policy,
sending one :class:`~sentinelops.api.schemas.TickFrame` per tick. Each frame
holds every site's telemetry and the detector's verdict: the window features of
:mod:`sentinelops.detect.features` are scored by the Isolation Forest and
compared with the alert threshold tuned on the tune split
(``sentinelops report-detection``); a site turns red only after
:data:`ALERT_PERSISTENCE` alerted ticks in a row. It also holds the agent's
incidents and the approval requests waiting for the operator, who answers them
by sending a :class:`~sentinelops.api.schemas.Decision` on the same socket.
The operator can also put a site or one server on maintenance hold (the agent then diagnoses
it but must not act on it), inject a fault (chaos), and pause or change speed.
Everything the console sends is applied between ticks, so a run stays
deterministic given when it arrives. The console only draws what it is sent;
it never computes anything about the simulation itself.

If the console goes away (a reload, a crashed tab), the server keeps its run,
stopped where it was, with every frame sent so far. A console that opens
``/ws/live?rejoin=true`` gets those frames back and the run carries on; starting
a new run drops the kept one.

Run it with ``sentinelops serve``; the built web console is served from the
same address.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter, ValidationError
from starlette.responses import Response
from starlette.types import Scope

from sentinelops import __version__
from sentinelops.agent.base import Agent, PolicyAware
from sentinelops.agent.incident import IncidentPhase, IncidentRecord
from sentinelops.agent.sentinel import (
    ALERT_PERSISTENCE,
    ALERT_THRESHOLD,
    HEALTHY_SEEDS,
    SentinelAgent,
    SentinelModels,
    default_models,
    describe,
)
from sentinelops.api.evaluation import compare_agents, evaluation_summary
from sentinelops.api.schemas import (
    ApprovalView,
    CatchUp,
    ChaosKind,
    ChaosView,
    ConsoleMessage,
    Decision,
    ErrorMessage,
    Evaluation,
    Handoff,
    Hold,
    HoldView,
    Hypothesis,
    IncidentView,
    Inject,
    Notice,
    Options,
    PhaseStep,
    Playback,
    Preparing,
    RegionInfo,
    Release,
    RunFinished,
    RunStarted,
    ServerState,
    ServerStatus,
    SiteInfo,
    SiteState,
    Status,
    TickFrame,
    TopologyInfo,
)
from sentinelops.detect.features import WindowFeaturizer, to_matrix
from sentinelops.detect.isolation import IsolationDetector, healthy_windows
from sentinelops.eval.harness import AGENTS, make_agent
from sentinelops.policy import MaintenanceHold, Preset, build_policy
from sentinelops.scenarios import FAMILIES, Scenario, generate
from sentinelops.scenarios.families import DEFAULT_HORIZON, PATH_LOSS_SEVERITY_RANGE
from sentinelops.sim.env import DnsEnv
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.telemetry import Observation, ServerTelemetry, SiteTelemetry
from sentinelops.sim.topology import ServerId, SiteId, Topology, default_topology

VISIBLE_EVENTS = frozenset({"action", "probe_started", "probe_result"})
"""Event-log entries an operator could see; fault events are ground truth."""

MAX_SPEED = 1000.0
"""Fastest playback, in ticks per second."""

DEFAULT_PRESET = Preset.FULL_AUTONOMY.value
"""Autonomy preset of a live run that names none (the policy allows everything)."""

MIN_SHOWN_PROBABILITY = 0.01
"""Hypotheses below this probability are left out of an incident's diagnosis."""

CALM = "calm"
"""A live-run family with no scheduled faults: the operator injects them."""

CHAOS_SEVERITY = 0.8
"""Severity of an injected fault (path loss: the top of its scenario range)."""

CHAOS_DURATION = 400
"""Ticks an injected path loss, flood or surge lasts; other faults last until fixed."""

BUSY_CPU = 0.9
"""A server at this CPU utilisation or above shows as busy (healthy load is ~0.6)."""

BUSY_MEM = 0.85
"""A server at this memory utilisation or above shows as busy (a leak climbs to 0.9)."""

DOWN_SITE_QPS = 100.0
"""A server serving nothing shows as down only while its site receives at least this load."""

_SERVER_KINDS = (FaultKind.CRASH, FaultKind.EXHAUSTION, FaultKind.HARDWARE)
_SITE_KINDS = (FaultKind.PATH_LOSS, FaultKind.SITE_OUTAGE)
_TIMED_KINDS = frozenset({FaultKind.PATH_LOSS, FaultKind.FLOOD, FaultKind.BENIGN_SURGE})

_CONSOLE_MESSAGE: TypeAdapter[ConsoleMessage] = TypeAdapter(ConsoleMessage)


def chaos_kinds(topology: Topology) -> list[ChaosKind]:
    """Every fault kind the operator can inject, with its valid targets."""
    kinds = []
    for kind in FaultKind:
        if kind in _SERVER_KINDS:
            kinds.append(
                ChaosKind(kind=kind, target_type="server", targets=sorted(topology.servers))
            )
        elif kind in _SITE_KINDS:
            kinds.append(ChaosKind(kind=kind, target_type="site", targets=sorted(topology.sites)))
        else:
            kinds.append(
                ChaosKind(kind=kind, target_type="region", targets=sorted(topology.regions))
            )
    return kinds


def chaos_fault(kind: str, target: str, onset: int) -> Fault:
    """The fault an operator's injection adds: fixed severity, timed kinds last a while.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    fault_kind = FaultKind(kind)
    severity = PATH_LOSS_SEVERITY_RANGE[1] if fault_kind == FaultKind.PATH_LOSS else CHAOS_SEVERITY
    duration = CHAOS_DURATION if fault_kind in _TIMED_KINDS else None
    return Fault(fault_kind, target, onset, duration, severity)


def _fail_ratio(telemetry: SiteTelemetry) -> float | None:
    ok, failed = telemetry.ok_replies, telemetry.failed_replies
    if ok is None or failed is None:
        return None
    return failed / (ok + failed) if ok + failed > 0 else 0.0


def server_status(server: ServerTelemetry, site: SiteTelemetry) -> ServerStatus | None:
    """What one server's readings say about it, or ``None`` if they can't tell this tick.

    A withdrawn site gets no traffic, so its servers are idle, not down. A
    server is down when it answers nothing while its site receives traffic
    (crashed, restarting, dead or being repaired: the load balancer still
    counts its queries even when the host is unreachable). Busy means its CPU
    or memory is near full: overloaded by its sibling's traffic, or leaking.
    """
    if not site.announced:
        return "idle"
    if server.served_qps is None:
        return None
    if server.served_qps <= 1.0 and (site.qps or 0.0) >= DOWN_SITE_QPS:
        return "down"
    if (server.cpu or 0.0) >= BUSY_CPU or (server.mem or 0.0) >= BUSY_MEM:
        return "busy"
    return "ok"


def incident_view(record: IncidentRecord) -> IncidentView:
    """Describe one incident for the console."""
    hypotheses: list[Hypothesis] = []
    suspect: str | None = None
    # While it is still testing, show the belief it is testing from: the console can watch
    # it weigh the causes. Only a finished diagnosis names a suspect.
    testing = record.phase == IncidentPhase.DIAGNOSING and record.working is not None
    shown = record.working if testing else record.belief
    if shown is not None:
        ranked = sorted(shown.kinds().items(), key=lambda item: (-item[1], item[0]))
        hypotheses = [
            Hypothesis(kind=kind, probability=p) for kind, p in ranked if p >= MIN_SHOWN_PROBABILITY
        ]
    if record.belief is not None and not testing:
        best, _ = record.belief.best()
        suspect = best.server
    handoff = None
    if record.handoff is not None:
        data = record.handoff.data
        handoff = Handoff(
            title=record.handoff.title,
            reason=str(data["reason"]),
            recommendation=str(data["recommendation"]),
            markdown=record.handoff.markdown,
        )
    return IncidentView(
        id=record.incident_id,
        site=record.site,
        opened=record.opened,
        phase=record.phase,
        action=None if record.action is None else describe(record.action),
        attempts=record.attempts,
        hypotheses=hypotheses,
        history=[PhaseStep(tick=h.tick, phase=h.phase, reason=h.reason) for h in record.history],
        handoff=handoff,
        suspect=suspect,
    )


class LiveRun:
    """Plays one scenario a tick at a time and describes each tick for the console."""

    def __init__(
        self,
        scenario: Scenario,
        agent: str,
        topology: Topology,
        detector: IsolationDetector,
        threshold: float = ALERT_THRESHOLD,
        *,
        preset: str = DEFAULT_PRESET,
        models: SentinelModels | None = None,
    ) -> None:
        """Set up the run; the first :meth:`step` simulates tick 0.

        Args:
            scenario: The incident to play.
            agent: Name of the agent (see :data:`~sentinelops.eval.harness.AGENTS`).
            topology: The network.
            detector: Scores site windows for the console's site status.
            threshold: Alert threshold for detector scores.
            preset: Autonomy preset; the environment enforces its policy, and
                approval requests wait for the operator (:meth:`decide`).
            models: The SentinelOps agent's models; ``None`` uses the defaults.

        Raises:
            ValueError: If ``agent`` or ``preset`` is unknown.
        """
        self.scenario = scenario
        self.topology = topology
        self.preset = Preset(preset).value
        self.paused = False
        self.speed = 20.0
        self.holds: dict[str, HoldView] = {}
        self.chaos: list[ChaosView] = []
        policy = build_policy(self.preset, topology=topology)
        self.env = DnsEnv(
            topology, scenario.faults, scenario.horizon, seed=scenario.seed, policy=policy
        )
        self.agent: Agent = SentinelAgent(models) if agent == "sentinel" else make_agent(agent)
        if isinstance(self.agent, PolicyAware):
            self.agent.use_policy(policy)
        self.agent.reset(topology)
        self.featurizer = WindowFeaturizer(topology)
        self.detector = detector
        self.threshold = threshold
        self._obs: Observation | None = None
        self._streak: dict[SiteId, int] = dict.fromkeys(topology.sites, 0)
        self._server_status: dict[ServerId, ServerStatus] = {}
        self._events_seen = 0

    @property
    def done(self) -> bool:
        """Whether the last tick has been played."""
        return self._obs is not None and self.env.done

    def step(self) -> TickFrame:
        """Simulate the next tick and describe it.

        Raises:
            RuntimeError: If the run is already done.
        """
        if self.done:
            raise RuntimeError("the run is finished")
        obs = self.env.reset() if self._obs is None else self.env.step(self.agent.act(self._obs))
        self._obs = obs
        return TickFrame(
            tick=obs.tick,
            sites=self._sites(obs),
            servers=self._servers(obs),
            events=self._new_events(),
            incidents=[incident_view(r) for r in getattr(self.agent, "incidents", ())],
            approvals=self._approvals(),
            holds=list(self.holds.values()),
            chaos=list(self.chaos),
            active=self._active(obs.tick),
        )

    def _active(self, tick: int) -> list[ChaosView]:
        """The faults in effect at ``tick``: ground truth for the globe, never for the agent."""
        cleared = self.env.truth.cleared
        return [
            ChaosView(kind=fault.kind, target=fault.target, onset=fault.onset)
            for index, fault in enumerate(self.env.faults)
            if index not in cleared and fault.active_at(tick)
        ]

    def hold(self, target: str, reason: str) -> None:
        """Put a site or one server on maintenance hold from the next tick.

        Nothing may act on a held server; nothing may act on a held site or
        any of its servers. Approval requests already waiting for an action the
        hold now covers are rejected, so a click on an old request cannot get
        around the hold.

        Raises:
            ValueError: If ``target`` is neither a site nor a server of the network.
        """
        site = self._site_of(target)
        self.holds[target] = HoldView(
            target=target, site=site, reason=reason.strip(), since=max(self.env.tick, 0)
        )
        self._apply_policy()
        for request in self.env.approvals.pending():
            covered = request.action.target
            if covered == target or (target == site and self._site_of(covered) == site):
                self.env.approvals.reject(request.request_id, max(self.env.tick, 0))

    def release(self, target: str) -> None:
        """Lift the maintenance hold on a site or server.

        Raises:
            ValueError: If ``target`` is not on hold.
        """
        if self.holds.pop(target, None) is None:
            raise ValueError(f"{target!r} is not on hold")
        self._apply_policy()

    def _site_of(self, target: str) -> str:
        """The site ``target`` is, or is in.

        Raises:
            ValueError: If ``target`` is neither a site nor a server.
        """
        if target in self.topology.sites:
            return target
        if target in self.topology.servers:
            return str(self.topology.site_of(ServerId(target)))
        raise ValueError(f"unknown site or server {target!r}")

    def inject(self, kind: str, target: str) -> ChaosView:
        """Inject a fault that starts at the next tick (see :func:`chaos_fault`).

        Raises:
            ValueError: If the kind or target is invalid, or the run is over.
        """
        fault = chaos_fault(kind, target, self.env.tick + 1)
        self.env.inject(fault)
        view = ChaosView(kind=fault.kind, target=fault.target, onset=fault.onset)
        self.chaos.append(view)
        return view

    def _apply_policy(self) -> None:
        holds = [MaintenanceHold(h.target, reason=h.reason) for h in self.holds.values()]
        policy = build_policy(self.preset, holds=holds, topology=self.topology)
        self.env.policy = policy
        if isinstance(self.agent, PolicyAware):
            self.agent.use_policy(policy)

    def apply(self, message: ConsoleMessage) -> Notice | Playback | None:
        """Apply one console message between ticks.

        Returns:
            What to tell the console: the new playback state, a notice if the
            request could not be applied, or nothing.
        """
        try:
            if isinstance(message, Decision):
                self.decide(message.request_id, message.approve)
            elif isinstance(message, Hold):
                self.hold(message.target, message.reason)
            elif isinstance(message, Release):
                self.release(message.target)
            elif isinstance(message, Inject):
                self.inject(message.kind, message.target)
            else:
                if message.paused is not None:
                    self.paused = message.paused
                if message.speed is not None:
                    self.speed = message.speed
                return Playback(paused=self.paused, speed=self.speed)
        except ValueError as error:
            return Notice(message=str(error))
        return None

    def decide(self, request_id: int, approve: bool) -> bool:
        """Answer an approval request now; the environment acts on it at the next step.

        Returns:
            Whether the decision was applied: ``False`` if there is no such
            request or it is no longer pending (e.g. a second click).
        """
        tick = max(self.env.tick, 0)
        try:
            if approve:
                self.env.approvals.approve(request_id, tick)
            else:
                self.env.approvals.reject(request_id, tick)
        except (KeyError, ValueError):
            return False
        return True

    def _approvals(self) -> list[ApprovalView]:
        return [
            ApprovalView(
                request_id=r.request_id,
                action=describe(r.action),
                kind=r.action.kind,
                target=r.action.target,
                requested_tick=r.requested_tick,
                reason=r.reason,
            )
            for r in self.env.approvals.pending()
        ]

    def _scores(self, obs: Observation) -> Mapping[SiteId, float]:
        vectors = self.featurizer.update(obs)
        if not vectors:
            return {}
        scores = self.detector.score(to_matrix(list(vectors.values())))
        return dict(zip(vectors, scores.tolist(), strict=True))

    def _sites(self, obs: Observation) -> dict[str, SiteState]:
        scores = self._scores(obs)
        states: dict[str, SiteState] = {}
        for site in sorted(obs.sites):
            telemetry = obs.sites[site]
            score = scores.get(site)
            above = score is not None and score >= self.threshold
            self._streak[site] = self._streak[site] + 1 if above else 0
            states[site] = SiteState(
                qps=telemetry.qps,
                p95_latency_ms=telemetry.p95_latency_ms,
                loss=telemetry.loss,
                fail_ratio=_fail_ratio(telemetry),
                announced=telemetry.announced,
                weight=telemetry.weight,
                score=score,
                status=self._status(site, score),
            )
        return states

    def _servers(self, obs: Observation) -> dict[str, ServerState]:
        states: dict[str, ServerState] = {}
        for server in sorted(obs.servers):
            telemetry = obs.servers[server]
            site = self.topology.site_of(server)
            # A missing reading keeps the last status rather than flickering to unknown.
            status = server_status(telemetry, obs.sites[site])
            if status is not None:
                self._server_status[server] = status
            states[server] = ServerState(
                site=site,
                served_qps=telemetry.served_qps,
                cpu=telemetry.cpu,
                mem=telemetry.mem,
                status=self._server_status.get(server, "unknown"),
            )
        return states

    def _status(self, site: SiteId, score: float | None) -> Status:
        if score is None:
            return "warmup"
        if self._streak[site] >= ALERT_PERSISTENCE:
            return "alert"
        return "watch" if self._streak[site] > 0 else "ok"

    def _new_events(self) -> list[dict[str, str | int | float | bool | None]]:
        new = list(itertools.islice(self.env.events, self._events_seen, None))
        self._events_seen += len(new)
        return [
            {"tick": event.tick, "event": event.name, **event.data}
            for event in new
            if event.name in VISIBLE_EVENTS
        ]

    def finished(self) -> RunFinished:
        """The closing message, once :attr:`done`."""
        return RunFinished(
            tick=self.env.tick, legit_failure_share=self.env.truth.legit_failure_share()
        )


def _check_run(family: str, agent: str, preset: str, speed: float) -> str | None:
    """Why a live run cannot start with these parameters, or ``None`` if it can."""
    if family != CALM and family not in FAMILIES:
        return f"unknown family {family!r}; expected one of {[CALM, *FAMILIES]}"
    if agent not in AGENTS:
        return f"unknown agent {agent!r}; expected one of {list(AGENTS)}"
    presets = [p.value for p in Preset]
    if preset not in presets:
        return f"unknown preset {preset!r}; expected one of {presets}"
    if not 0 < speed <= MAX_SPEED:
        return f"speed must be in (0, {MAX_SPEED:g}] ticks per second, got {speed:g}"
    return None


class ConsoleFiles(StaticFiles):
    """The built web console. Its page is never cached, so a rebuilt console loads at once.

    The scripts and styles the page names carry a hash of their content in
    their file names, so those can be cached; only the page must be fetched
    again, or a browser keeps running an old build.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve ``path``, marking HTML so the browser asks again every time."""
        response = await super().get_response(path, scope)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


CATCH_UP_FRAMES = 300
"""Frames per :class:`~sentinelops.api.schemas.CatchUp` message sent to a rejoining console."""


@dataclass
class KeptRun:
    """A live run and every frame it has sent, kept so a reopened console can rejoin it."""

    run: LiveRun
    started: RunStarted
    frames: list[TickFrame] = field(default_factory=list)
    watched: bool = False
    """Whether a console is streaming the run right now (then nobody else may rejoin it)."""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def step(self) -> TickFrame:
        """Simulate the next tick and record its frame, as one step.

        A console that leaves mid-tick (its handler cancelled) cannot then
        leave the run a tick ahead of its frames, nor overlap the next
        console's first tick.
        """
        with self._lock:
            frame = self.run.step()
            self.frames.append(frame)
            return frame


async def _listen(websocket: WebSocket, inbox: asyncio.Queue[ConsoleMessage]) -> None:
    """Queue every valid message the console sends; ignore anything else."""
    try:
        while True:
            text = await websocket.receive_text()
            try:
                inbox.put_nowait(_CONSOLE_MESSAGE.validate_json(text))
            except ValidationError:
                continue  # not a console message: ignored
    except (WebSocketDisconnect, RuntimeError):
        return  # closed; the sending side notices on its own


def create_app(
    *,
    topology: Topology | None = None,
    detector: IsolationDetector | None = None,
    threshold: float = ALERT_THRESHOLD,
    static_dir: Path | None = None,
    models: SentinelModels | None = None,
    fit_models_at_startup: bool = False,
    runs_dir: Path | None = None,
) -> FastAPI:
    """Build the API.

    Args:
        topology: The network; defaults to :func:`default_topology`.
        detector: A fitted detector. ``None`` fits the default one (seed 0, on
            :data:`HEALTHY_SEEDS`) when the server starts, which takes a
            couple of seconds.
        threshold: Alert threshold for detector scores.
        static_dir: A built web console to serve at ``/``, if any.
        models: The SentinelOps agent's models. ``None`` fits the defaults
            (a few minutes) in the background: when the server starts if
            ``fit_models_at_startup``, otherwise for the first SentinelOps run.
        fit_models_at_startup: Start fitting the default models as soon as
            the server starts (``sentinelops serve`` does, so the first run
            doesn't wait).
        runs_dir: Where ``sentinelops experiment`` saved its runs, for the
            evaluation view; ``None`` shows no results.
    """
    topo = topology or default_topology()
    detectors: dict[str, IsolationDetector] = {}
    if detector is not None:
        detectors["detector"] = detector
    fits: dict[str, asyncio.Future[SentinelModels]] = {}
    comparisons: dict[tuple[str, int], list[dict[str, object]]] = {}
    kept: dict[str, KeptRun] = {}  # at most one: the latest run, for a reopened console
    run_ids = itertools.count(1)

    def start_fit() -> asyncio.Future[SentinelModels]:
        """Fit the default models in a worker thread (once per server)."""
        if "models" not in fits:
            fits["models"] = asyncio.ensure_future(asyncio.to_thread(default_models))
        return fits["models"]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if fit_models_at_startup and models is None:
            start_fit()
        if "detector" not in detectors:
            windows = await asyncio.to_thread(healthy_windows, topo, HEALTHY_SEEDS)
            detectors["detector"] = IsolationDetector(seed=0).fit(windows)
        yield

    app = FastAPI(title="SentinelOps console API", version=__version__, lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Liveness check."""
        return {"status": "ok", "version": __version__}

    @app.get("/api/topology")
    def topology_info() -> TopologyInfo:
        """Sites and client regions, with coordinates for the globe."""
        return TopologyInfo(
            sites=[
                SiteInfo(id=s.id, name=s.name, lat=s.lat, lon=s.lon, servers=sorted(s.servers))
                for s in sorted(topo.sites.values(), key=lambda s: s.id)
            ],
            regions=[
                RegionInfo(
                    id=r.id,
                    name=r.name,
                    lat=r.lat,
                    lon=r.lon,
                    preferences=list(topo.preferences[r.id]),
                )
                for r in sorted(topo.regions.values(), key=lambda r: r.id)
            ],
        )

    @app.get("/api/options")
    def options() -> Options:
        """Scenario families and agents a live run can use."""
        return Options(
            families=[CALM, *FAMILIES],
            agents=list(AGENTS),
            presets=[p.value for p in Preset],
            horizon=DEFAULT_HORIZON,
            alert_threshold=threshold,
            chaos=chaos_kinds(topo),
        )

    @app.get("/api/evaluation")
    def evaluation() -> Evaluation:
        """The saved experiments' paired comparisons (ground truth, runs already over)."""
        if runs_dir is None:
            return Evaluation(source="", sections=[], presets=[])
        return evaluation_summary(runs_dir)

    @app.get("/api/compare")
    async def compare(family: str, seed: int) -> list[dict[str, object]]:
        """Replay one scenario with no agent, the rules and SentinelOps; their incident windows.

        After-the-fact ground truth for the replay view; cached per scenario.
        """
        if family not in FAMILIES:
            raise HTTPException(422, f"unknown family {family!r}; expected one of {list(FAMILIES)}")
        key = (family, seed)
        if key not in comparisons:
            try:
                scenario = generate(family, seed, topo)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            fitted = models if models is not None else await asyncio.shield(start_fit())
            comparisons[key] = await asyncio.to_thread(compare_agents, scenario, topo, fitted)
        return comparisons[key]

    @app.get("/api/live")
    def kept_run() -> RunStarted | None:
        """The run a reopened console can rejoin (``/ws/live?rejoin=true``), if any."""
        session = kept.get("run")
        return None if session is None or session.watched else session.started

    @app.delete("/api/live", status_code=204)
    def forget_run(run_id: int) -> None:
        """Forget run ``run_id`` if it is the kept one: the operator stopped it on purpose."""
        session = kept.get("run")
        if session is not None and session.started.run_id == run_id:
            del kept["run"]

    @app.websocket("/ws/live")
    async def live(
        websocket: WebSocket,
        family: str = "crash",
        seed: int = 0,
        agent: str = "noop",
        preset: str = DEFAULT_PRESET,
        speed: float = 20.0,
        rejoin: bool = False,
    ) -> None:
        """Play a scenario: ``run_started``, one ``tick`` per tick, ``run_finished``.

        The console may send :data:`ConsoleMessage` values at any time; each
        is applied before the next tick is simulated. While paused, no tick is
        simulated but messages are still applied.

        With ``rejoin``, the other parameters are ignored: the console takes
        over the run kept when its last console went away. It gets
        ``run_started``, the frames sent so far in ``catch_up`` messages and
        the playback state, then the run goes on as before.
        """
        await websocket.accept()
        if rejoin:
            session = kept.get("run")
            if session is None or session.watched:
                nothing = ErrorMessage(message="no run to rejoin")
                await websocket.send_text(nothing.model_dump_json())
                await websocket.close(code=1008)
                return
            await _play(websocket, session, rejoined=True)
            return
        problem = _check_run(family, agent, preset, speed)
        if problem is None:
            try:
                scenario = (
                    Scenario(CALM, seed, DEFAULT_HORIZON, ())
                    if family == CALM
                    else generate(family, seed, topo)
                )
            except ValueError as error:
                problem = str(error)
        if problem is not None:
            await websocket.send_text(ErrorMessage(message=problem).model_dump_json())
            await websocket.close(code=1008)
            return
        kept.pop("run", None)  # the new run replaces it, even before its models are ready
        inbox: asyncio.Queue[ConsoleMessage] = asyncio.Queue()
        listener = asyncio.create_task(_listen(websocket, inbox))
        handed_over = False
        try:
            fitted = models
            if agent == "sentinel" and fitted is None:
                future = start_fit()
                if not future.done():
                    note = "Fitting the agent's models (a few minutes, once per server start)"
                    await websocket.send_text(Preparing(message=note).model_dump_json())
                fitted = await asyncio.shield(future)  # a console leaving doesn't stop the fit
            if listener.done():
                return  # the console left while the models were fitted: no run to keep
            run = LiveRun(
                scenario,
                agent,
                topo,
                detectors["detector"],
                threshold,
                preset=preset,
                models=fitted,
            )
            run.speed = speed
            started = RunStarted(
                run_id=next(run_ids),
                family=family,
                seed=seed,
                agent=agent,
                preset=run.preset,
                horizon=scenario.horizon,
                alert_threshold=threshold,
            )
            kept["run"] = session = KeptRun(run, started)
            handed_over = True
        except WebSocketDisconnect:
            return  # left while the models were fitted: there is no run to keep
        finally:
            if not handed_over:
                listener.cancel()
        await _play(websocket, session, inbox, listener)

    async def _play(
        websocket: WebSocket,
        session: KeptRun,
        inbox: asyncio.Queue[ConsoleMessage] | None = None,
        listener: asyncio.Task[None] | None = None,
        *,
        rejoined: bool = False,
    ) -> None:
        """Stream ``session``'s run until it ends or the console goes away.

        Either way the run stays kept, stopped where it was (a finished one
        too, so a reopened console still has its replay).
        """
        if inbox is None or listener is None:
            inbox = asyncio.Queue()
            listener = asyncio.create_task(_listen(websocket, inbox))
        run = session.run
        session.watched = True

        async def apply(message: ConsoleMessage) -> None:
            reply = run.apply(message)
            if reply is not None:
                await websocket.send_text(reply.model_dump_json())

        try:
            await websocket.send_text(session.started.model_dump_json())
            if rejoined:
                for first in range(0, len(session.frames), CATCH_UP_FRAMES):
                    chunk = CatchUp(frames=session.frames[first : first + CATCH_UP_FRAMES])
                    await websocket.send_text(chunk.model_dump_json())
                playback = Playback(paused=run.paused, speed=run.speed)
                await websocket.send_text(playback.model_dump_json())
            while not run.done:
                while not inbox.empty():
                    await apply(inbox.get_nowait())
                if listener.done():  # the console left: stop here, before another tick
                    return
                if run.paused:  # nothing to simulate until the console says something
                    message = asyncio.ensure_future(inbox.get())
                    await asyncio.wait({message, listener}, return_when=asyncio.FIRST_COMPLETED)
                    if not message.done():  # the console left while paused
                        message.cancel()
                        return
                    await apply(message.result())
                    continue
                frame = await asyncio.to_thread(session.step)
                await websocket.send_text(frame.model_dump_json())
                await asyncio.sleep(1 / run.speed)
            await websocket.send_text(run.finished().model_dump_json())
            await websocket.close()
        except WebSocketDisconnect:
            return  # the console went away mid-send: a reopened one can rejoin
        finally:  # also when the handler is cancelled
            session.watched = False
            listener.cancel()

    if static_dir is not None and static_dir.is_dir():
        app.mount("/", ConsoleFiles(directory=static_dir, html=True), name="console")
    return app
