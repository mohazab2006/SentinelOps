"""Tests for the console API: HTTP endpoints, the live WebSocket and LiveRun."""

from __future__ import annotations

import dataclasses
import json
import time
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sentinelops.agent.handoff import handoff_report
from sentinelops.agent.incident import IncidentPhase, IncidentRecord
from sentinelops.agent.sentinel import SentinelModels, fit_models, handoff_input
from sentinelops.api import app as app_module
from sentinelops.api.app import (
    ALERT_PERSISTENCE,
    ALERT_THRESHOLD,
    VISIBLE_EVENTS,
    LiveRun,
    chaos_fault,
    create_app,
    incident_view,
    server_status,
)
from sentinelops.api.schemas import Decision, Hold, Inject, Notice, Playback, Release
from sentinelops.detect import IsolationDetector, healthy_windows
from sentinelops.detect.features import WARMUP_TICKS
from sentinelops.diagnose.inference import Belief, hypotheses
from sentinelops.policy import Preset
from sentinelops.scenarios import FAMILIES, Scenario
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.telemetry import ServerTelemetry, SiteTelemetry
from sentinelops.sim.topology import ServerId, SiteId, default_topology

TOPO = default_topology()
SHORT = WARMUP_TICKS + 20  # a few scored ticks after the warm-up


def _short_scenario(family: str, seed: int, topology: object) -> Scenario:
    """Stand-in for ``generate``: real families need 1600+ ticks, too slow to stream here."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return Scenario(family, seed, SHORT, ())


@cache
def _detector() -> IsolationDetector:
    """A detector fitted on two healthy runs (built once)."""
    return IsolationDetector(seed=0).fit(healthy_windows(TOPO, [0, 1], horizon=300))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_module, "generate", _short_scenario)
    return TestClient(create_app(topology=TOPO, detector=_detector()))


def _messages(client: TestClient, url: str) -> list[dict[str, Any]]:
    """Every message of a live run, until the server closes the socket."""
    messages = []
    with client.websocket_connect(url) as ws:
        try:
            while True:
                messages.append(json.loads(ws.receive_text()))
        except WebSocketDisconnect:
            pass
    return messages


# ---------------------------------------------------------------------- HTTP


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_topology_has_every_site_with_coordinates(client: TestClient) -> None:
    body = client.get("/api/topology").json()
    assert [s["id"] for s in body["sites"]] == sorted(TOPO.sites)
    lon = next(s for s in body["sites"] if s["id"] == "lon")
    assert lon["name"] == "London"
    assert lon["lat"] == pytest.approx(51.5074)
    assert lon["servers"] == ["lon-1", "lon-2"]
    assert len(body["regions"]) == len(TOPO.regions)
    region = body["regions"][0]
    assert region["preferences"] == list(TOPO.preferences[region["id"]])


def test_options(client: TestClient) -> None:
    body = client.get("/api/options").json()
    assert body["families"] == ["calm", *FAMILIES]
    chaos = {c["kind"]: c for c in body["chaos"]}
    assert chaos["crash"]["target_type"] == "server"
    assert "lon-1" in chaos["crash"]["targets"]
    assert chaos["site_outage"]["targets"] == sorted(TOPO.sites)
    assert chaos["flood"]["target_type"] == "region"
    assert "noop" in body["agents"]
    assert body["presets"] == [p.value for p in Preset]
    assert body["alert_threshold"] == ALERT_THRESHOLD


# ----------------------------------------------------------------- WebSocket


def test_live_run_sends_start_every_tick_and_finish(client: TestClient) -> None:
    messages = _messages(client, "/ws/live?family=crash&seed=3&speed=1000")
    start, *ticks, finish = messages
    assert start == {
        "type": "run_started",
        "run_id": 1,
        "family": "crash",
        "seed": 3,
        "agent": "noop",
        "preset": "full_autonomy",
        "horizon": SHORT,
        "alert_threshold": ALERT_THRESHOLD,
    }
    assert [m["tick"] for m in ticks] == list(range(SHORT))
    assert all(m["type"] == "tick" for m in ticks)
    assert finish["type"] == "run_finished"
    assert finish["tick"] == SHORT - 1
    assert 0.0 <= finish["legit_failure_share"] <= 1.0
    # Scores start once the first full window exists.
    first_scored = ticks[WARMUP_TICKS - 1]["sites"]["lon"]
    assert ticks[WARMUP_TICKS - 2]["sites"]["lon"]["status"] == "warmup"
    assert first_scored["score"] is not None
    assert first_scored["status"] in {"ok", "watch"}
    assert set(ticks[0]["sites"]) == set(TOPO.sites)


@pytest.mark.parametrize(
    ("query", "problem"),
    [
        ("family=meteor", "unknown family"),
        ("agent=oracle", "unknown agent"),
        ("preset=yolo", "unknown preset"),
        ("speed=0", "speed must be"),
        ("speed=5000", "speed must be"),
        ("seed=-1", "seed must be"),
    ],
)
def test_bad_live_parameters_get_an_error_and_close(
    client: TestClient, query: str, problem: str
) -> None:
    with client.websocket_connect(f"/ws/live?{query}") as ws:
        message = json.loads(ws.receive_text())
        assert message["type"] == "error"
        assert problem in message["message"]
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 1008


def test_default_detector_is_fitted_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "generate", _short_scenario)
    with TestClient(create_app(topology=TOPO)) as client:
        messages = _messages(client, "/ws/live?speed=1000")
    assert messages[-1]["type"] == "run_finished"


def test_built_console_is_served_at_the_root(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>console</h1>", encoding="utf-8")
    client = TestClient(create_app(topology=TOPO, detector=_detector(), static_dir=tmp_path))
    assert "console" in client.get("/").text
    assert client.get("/api/health").status_code == 200  # API routes still win


def test_the_console_page_is_never_cached_but_its_bundles_may_be(tmp_path: Path) -> None:
    # A cached page kept running an old build after a rebuild (caught in a demo rehearsal).
    (tmp_path / "index.html").write_text("<h1>console</h1>", encoding="utf-8")
    (tmp_path / "app-1a2b.js").write_text("console.log(1)", encoding="utf-8")
    client = TestClient(create_app(topology=TOPO, detector=_detector(), static_dir=tmp_path))
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/index.html").headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/app-1a2b.js").headers


def test_console_leaving_mid_run_ends_it_quietly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "generate", _short_scenario)
    # A given detector skips the startup fit; the context manager runs the lifespan.
    with TestClient(create_app(topology=TOPO, detector=_detector())) as client:
        with client.websocket_connect("/ws/live?speed=50") as ws:
            assert json.loads(ws.receive_text())["type"] == "run_started"
            assert json.loads(ws.receive_text())["tick"] == 0
        # The server notices on its next send and stops; the app keeps serving.
        assert client.get("/api/health").status_code == 200


def test_the_real_server_can_speak_websocket() -> None:
    # The test client needs no WebSocket library, but uvicorn does: without one,
    # every /ws/live request is answered 404 (caught running `sentinelops serve`).
    from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol

    assert AutoWebSocketsProtocol is not None


# ------------------------------------------------------------------- LiveRun


def _crash_run(agent: str = "noop") -> tuple[LiveRun, list[Any]]:
    """Crash one London server shortly after the warm-up; play the whole run."""
    crash = Fault(FaultKind.CRASH, "lon-1", onset=WARMUP_TICKS + 30, duration=None, severity=1.0)
    scenario = Scenario("crash", 0, WARMUP_TICKS + 150, (crash,))
    run = LiveRun(scenario, agent, TOPO, _detector())
    frames = []
    while not run.done:
        frames.append(run.step())
    return run, frames


def test_crashed_site_turns_red_and_stays_red() -> None:
    run, frames = _crash_run()
    lon = [f.sites["lon"].status for f in frames]
    onset = WARMUP_TICKS + 30
    assert "alert" not in lon[:onset]  # no red before the fault
    first_red = lon.index("alert")
    assert onset < first_red
    # Red needs ALERT_PERSISTENCE crossings in a row: the previous ones were "watch".
    assert lon[first_red - ALERT_PERSISTENCE + 1 : first_red] == ["watch"] * (ALERT_PERSISTENCE - 1)
    assert lon[-1] == "alert"
    with pytest.raises(RuntimeError):
        run.step()


def test_only_operator_visible_events_are_streamed() -> None:
    run, frames = _crash_run(agent="rules")
    streamed = [e for f in frames for e in f.events]
    assert {e["event"] for e in streamed} <= VISIBLE_EVENTS
    assert any(e["event"] == "action" for e in streamed)  # the rules agent reacted
    assert any(e.name == "fault_started" for e in run.env.events)  # ...but truth stayed home
    assert run.finished().tick == frames[-1].tick


# ------------------------------------------------------- policy and approvals


def _crash_scenario(family: str, seed: int, topology: object) -> Scenario:
    """Stand-in for ``generate``: a London crash soon after the warm-up, then a short tail."""
    crash = Fault(FaultKind.CRASH, "lon-1", onset=WARMUP_TICKS + 30, duration=None, severity=1.0)
    return Scenario(family, seed, WARMUP_TICKS + 150, (crash,))


def _conservative_rules_run() -> LiveRun:
    """The rule baseline on a crash, with every action needing approval."""
    scenario = _crash_scenario("crash", 0, TOPO)
    return LiveRun(scenario, "rules", TOPO, _detector(), preset="conservative")


def test_an_approval_waits_for_the_operator_and_then_runs() -> None:
    run = LiveRun(
        _crash_scenario("crash", 0, TOPO), "rules", TOPO, _detector(), preset="conservative"
    )
    frame = run.step()
    while not frame.approvals:  # the baseline asks to restart the crashed server
        frame = run.step()
    (request,) = frame.approvals
    assert (request.kind, request.target) == ("restart", "lon-1")
    assert request.action == "restart lon-1"
    for _ in range(5):  # nobody answers: it keeps waiting
        assert [a.request_id for a in run.step().approvals] == [request.request_id]
    assert run.decide(request.request_id, approve=True)
    assert not run.decide(request.request_id, approve=True)  # a second click does nothing
    assert not run.decide(99, approve=False)  # no such request
    frame = run.step()
    assert not frame.approvals
    statuses = [e["status"] for e in frame.events if e["event"] == "action"]
    assert statuses[:2] == ["approved", "running"]


def test_a_rejected_request_is_reported_rejected() -> None:
    run = LiveRun(
        _crash_scenario("crash", 0, TOPO), "rules", TOPO, _detector(), preset="conservative"
    )
    frame = run.step()
    while not frame.approvals:
        frame = run.step()
    assert run.decide(frame.approvals[0].request_id, approve=False)
    events = run.step().events
    assert [e["status"] for e in events if e["event"] == "action"] == ["rejected"]


def test_the_console_answers_approvals_over_the_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "generate", _crash_scenario)
    client = TestClient(create_app(topology=TOPO, detector=_detector()))
    url = "/ws/live?family=crash&agent=rules&preset=conservative&speed=1000"
    statuses = []
    with client.websocket_connect(url) as ws:
        assert json.loads(ws.receive_text())["preset"] == "conservative"
        ws.send_text("not json")  # anything but a decision is ignored
        ws.send_text(json.dumps({"type": "decide", "request_id": "x", "approve": True}))
        answered = False
        while True:
            message = json.loads(ws.receive_text())
            if message["type"] == "run_finished":
                break
            statuses += [e["status"] for e in message["events"] if e["event"] == "action"]
            if message["approvals"] and not answered:
                request_id = message["approvals"][0]["request_id"]
                ws.send_text(
                    json.dumps({"type": "decide", "request_id": request_id, "approve": True})
                )
                answered = True
    assert statuses[:3] == ["pending_approval", "approved", "running"]


# ------------------------------------------------------------------ incidents


@cache
def _models() -> SentinelModels:
    """Small but real agent models (fitted once)."""
    return fit_models(TOPO, train_seeds=(0, 1))


def test_frames_carry_the_agents_incidents() -> None:
    scenario = _crash_scenario("crash", 0, TOPO)
    run = LiveRun(
        dataclasses.replace(scenario, horizon=WARMUP_TICKS + 400),
        "sentinel",
        TOPO,
        _detector(),
        models=_models(),
    )
    frames = []
    while not run.done:
        frames.append(run.step())
    assert frames[0].incidents == []
    (incident,) = frames[-1].incidents
    assert incident.site == "lon"
    assert incident.phase == "resolved"
    assert incident.history[0].phase == "detected"
    assert incident.history[-1].reason == "recovery checklist passed"
    assert incident.hypotheses[0].kind == "crash"
    assert incident.suspect == "lon-1"  # the diagnosis names the crashed server, not just London
    # While it tests, the console sees it weigh the causes, and names no server yet.
    testing = [
        i for f in frames for i in f.incidents if i.site == "lon" and i.phase == "diagnosing"
    ]
    assert testing and all(len(i.hypotheses) >= 2 and i.suspect is None for i in testing)
    assert incident.handoff is None  # fixed on its own: nothing to hand over
    assert json.loads(frames[-1].model_dump_json())["incidents"][0]["site"] == "lon"


def _belief(site: str, probs: dict[str, float]) -> Belief:
    """A belief over ``site``'s hypotheses with ``probs`` by ``str(hypothesis)``."""
    hyps = hypotheses(site, TOPO)
    return Belief(SiteId(site), hyps, np.array([probs.get(str(h), 0.0) for h in hyps]))


def test_a_diagnosing_incident_shows_the_belief_it_is_testing_from() -> None:
    record = IncidentRecord(0, SiteId("lon"), opened=100, deadline=700)
    record.move(100, IncidentPhase.DIAGNOSING, "diagnosing")
    record.working = _belief("lon", {"crash on lon-1": 0.6, "hardware on lon-1": 0.4})
    view = incident_view(record)
    assert [(h.kind, round(h.probability, 2)) for h in view.hypotheses] == [
        ("crash", 0.6),
        ("hardware", 0.4),
    ]
    assert view.suspect is None  # only a finished diagnosis names a server
    # Done testing: the finished diagnosis is shown, with its suspect.
    record.belief = _belief("lon", {"crash on lon-1": 1.0})
    record.move(103, IncidentPhase.PLANNING, "crash on lon-1 (100%)")
    view = incident_view(record)
    assert [h.kind for h in view.hypotheses] == ["crash"]
    assert view.suspect == "lon-1"


def test_an_escalated_incident_carries_its_handoff_report() -> None:
    record = IncidentRecord(0, SiteId("yyz"), opened=100, deadline=700)
    record.move(400, IncidentPhase.ESCALATED, "2 fixes failed")
    record.handoff = handoff_report(handoff_input(record, 400, "2 fixes failed"), TOPO)
    view = incident_view(record)
    assert view.handoff is not None
    assert view.handoff.title == "Handoff: Toronto (yyz), likely undiagnosed (100%)"
    assert view.handoff.reason == "2 fixes failed"
    assert view.handoff.recommendation.startswith("No specific recommendation")
    assert view.handoff.markdown == record.handoff.markdown
    assert view.hypotheses == []  # no diagnosis yet
    assert view.suspect is None
    assert view.action is None


def test_a_sentinel_run_says_when_it_waits_for_the_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "generate", _short_scenario)
    monkeypatch.setattr(app_module, "default_models", _models)
    with TestClient(create_app(topology=TOPO, detector=_detector())) as client:
        messages = _messages(client, "/ws/live?agent=sentinel&speed=1000")
    assert messages[0]["type"] == "preparing"
    assert "models" in messages[0]["message"]
    assert messages[1]["type"] == "run_started"
    assert messages[-1]["type"] == "run_finished"


def test_given_models_skip_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "generate", _short_scenario)
    client = TestClient(create_app(topology=TOPO, detector=_detector(), models=_models()))
    messages = _messages(client, "/ws/live?agent=sentinel&speed=1000")
    assert messages[0]["type"] == "run_started"


# ------------------------------------------------------- holds, chaos, playback


def test_a_hold_blocks_the_site_and_rejects_its_waiting_requests() -> None:
    run = _conservative_rules_run()
    frame = run.step()
    while not frame.approvals:
        frame = run.step()
    assert run.apply(Hold(target="lon", reason="rack rebuild")) is None
    frame = run.step()
    assert frame.holds[0].model_dump() == {
        "target": "lon",
        "site": "lon",
        "reason": "rack rebuild",
        "since": frame.tick - 1,
    }
    assert not frame.approvals
    assert [e["status"] for e in frame.events if e["event"] == "action"] == ["rejected"]
    for _ in range(40):  # the baseline keeps asking; the hold blocks it
        frame = run.step()
    blocked = [e for e in frame.events if e.get("status") == "blocked"]
    assert all(e["target"].startswith("lon") for e in blocked)
    assert run.apply(Release(target="lon")) is None
    assert run.step().holds == []


def test_a_server_hold_covers_that_server_only() -> None:
    run = _conservative_rules_run()
    frame = run.step()
    while not frame.approvals:  # the baseline asks to restart the crashed server
        frame = run.step()
    (request,) = frame.approvals
    crashed = request.target
    site = str(TOPO.site_of(ServerId(crashed)))
    other = next(s for s in TOPO.servers_at(SiteId(site)) if s != crashed)

    assert run.apply(Hold(target=other, reason="disk swap")) is None
    frame = run.step()
    assert frame.holds[0].model_dump() == {
        "target": other,
        "site": site,
        "reason": "disk swap",
        "since": frame.tick - 1,
    }
    assert [a.target for a in frame.approvals] == [crashed]  # not covered: still waiting

    assert run.apply(Hold(target=crashed, reason="")) is None
    frame = run.step()
    assert not frame.approvals
    assert [e["status"] for e in frame.events if e["event"] == "action"] == ["rejected"]
    assert run.apply(Release(target=other)) is None
    assert [h.target for h in run.step().holds] == [crashed]


def test_bad_requests_get_a_notice_and_change_nothing() -> None:
    run = _conservative_rules_run()
    run.step()
    assert run.apply(Hold(target="mars")) == Notice(message="unknown site or server 'mars'")
    assert run.apply(Release(target="lon")) == Notice(message="'lon' is not on hold")
    notice = run.apply(Inject(kind="crash", target="lon"))
    assert isinstance(notice, Notice) and "not a server" in notice.message
    notice = run.apply(Inject(kind="meteor", target="lon"))
    assert isinstance(notice, Notice)
    assert run.apply(Decision(request_id=99, approve=True)) is None  # stale clicks are silent
    frame = run.step()
    assert frame.holds == [] and frame.chaos == []


def test_an_injected_fault_starts_next_tick_and_is_shown_to_the_operator() -> None:
    run = LiveRun(Scenario("calm", 0, SHORT, ()), "noop", TOPO, _detector())
    for _ in range(10):
        run.step()
    assert run.apply(Inject(kind="site_outage", target="par")) is None
    frame = run.step()
    assert [c.model_dump() for c in frame.chaos] == [
        {"kind": "site_outage", "target": "par", "onset": 10}
    ]
    assert run.env.faults == (chaos_fault("site_outage", "par", 10),)
    for _ in range(5):
        frame = run.step()
    assert frame.sites["par"].qps == pytest.approx(0, abs=1)


def test_frames_list_the_faults_in_effect_scheduled_or_injected() -> None:
    scheduled = Fault(FaultKind.FLOOD, "eu-west", 2, 3, 0.8)
    run = LiveRun(Scenario("calm", 0, SHORT, (scheduled,)), "noop", TOPO, _detector())
    frames = [run.step() for _ in range(6)]
    assert [len(f.active) for f in frames] == [0, 0, 1, 1, 1, 0]
    assert frames[2].active[0].model_dump() == {"kind": "flood", "target": "eu-west", "onset": 2}
    run.apply(Inject(kind="crash", target="par-1"))
    frame = run.step()
    assert [(a.kind, a.target, a.onset) for a in frame.active] == [("crash", "par-1", 6)]


def test_chaos_faults_use_fixed_settings() -> None:
    assert chaos_fault("crash", "lon-1", 5) == Fault(FaultKind.CRASH, "lon-1", 5, None, 0.8)
    assert chaos_fault("path_loss", "lon", 5).severity == 0.6
    assert chaos_fault("flood", "eu-west", 5).duration == 400


def test_playback_changes_are_echoed() -> None:
    run = _conservative_rules_run()
    assert run.apply(Playback(paused=True)) == Playback(paused=True, speed=20.0)
    assert run.apply(Playback(speed=50)) == Playback(paused=True, speed=50.0)


def test_a_calm_run_has_no_scheduled_faults_and_can_be_paused_over_the_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "DEFAULT_HORIZON", SHORT)
    client = TestClient(create_app(topology=TOPO, detector=_detector()))
    with client.websocket_connect("/ws/live?family=calm&speed=1000") as ws:
        assert json.loads(ws.receive_text())["family"] == "calm"
        ws.send_text(json.dumps({"type": "playback", "paused": True}))
        message = json.loads(ws.receive_text())
        while message["type"] == "tick":
            message = json.loads(ws.receive_text())
        assert message == {"type": "playback", "paused": True, "speed": 1000.0}
        ws.send_text(json.dumps({"type": "inject", "kind": "crash", "target": "ott-1"}))
        ws.send_text(json.dumps({"type": "playback", "paused": False}))
        assert json.loads(ws.receive_text())["paused"] is False
        frame = json.loads(ws.receive_text())
        assert frame["chaos"][0]["target"] == "ott-1"


def test_leaving_while_paused_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "DEFAULT_HORIZON", SHORT)
    client = TestClient(create_app(topology=TOPO, detector=_detector()))
    with client.websocket_connect("/ws/live?family=calm&speed=1000") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "playback", "paused": True}))
        while json.loads(ws.receive_text())["type"] == "tick":
            pass
    # Leaving the block closed the socket; the server must not hang waiting for messages.
    assert client.get("/api/health").json()["status"] == "ok"


# ------------------------------------------------------------------ rejoining


def _kept(client: TestClient) -> dict[str, Any] | None:
    """The run the server kept, once it has noticed the console left (on its next tick)."""
    deadline = time.monotonic() + 5
    while (body := client.get("/api/live").json()) is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return body


def _calm_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_module, "DEFAULT_HORIZON", SHORT)
    return TestClient(create_app(topology=TOPO, detector=_detector()))


def test_nothing_is_kept_before_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _calm_client(monkeypatch)
    assert client.get("/api/live").json() is None
    with client.websocket_connect("/ws/live?rejoin=true") as ws:
        assert json.loads(ws.receive_text()) == {"type": "error", "message": "no run to rejoin"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()


def test_a_reopened_console_rejoins_the_run_where_it_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _calm_client(monkeypatch)
    with client.websocket_connect("/ws/live?family=calm&seed=4&speed=50") as ws:
        assert json.loads(ws.receive_text())["type"] == "run_started"
        ws.send_text(json.dumps({"type": "inject", "kind": "crash", "target": "ott-1"}))
        seen = [json.loads(ws.receive_text())["tick"] for _ in range(3)]
    kept = _kept(client)
    assert kept is not None and (kept["family"], kept["seed"]) == ("calm", 4)

    with client.websocket_connect("/ws/live?rejoin=true") as ws:
        assert json.loads(ws.receive_text()) == kept
        caught = json.loads(ws.receive_text())
        assert caught["type"] == "catch_up"
        ticks = [frame["tick"] for frame in caught["frames"]]
        assert ticks[: len(seen)] == seen and ticks == list(range(len(ticks)))
        assert caught["frames"][-1]["chaos"][0]["target"] == "ott-1"  # the injection survived
        assert json.loads(ws.receive_text()) == {"type": "playback", "paused": False, "speed": 50.0}
        assert json.loads(ws.receive_text())["tick"] == ticks[-1] + 1  # the run goes on
    assert _kept(client) is not None  # and is kept again when this console leaves


def test_a_paused_run_is_kept_paused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _calm_client(monkeypatch)
    with client.websocket_connect("/ws/live?family=calm&speed=1000") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "playback", "paused": True}))
        while json.loads(ws.receive_text())["type"] == "tick":
            pass
    assert _kept(client) is not None
    with client.websocket_connect("/ws/live?rejoin=true") as ws:
        ws.receive_text()
        message = json.loads(ws.receive_text())
        while message["type"] == "catch_up":
            message = json.loads(ws.receive_text())
        assert message == {"type": "playback", "paused": True, "speed": 1000.0}


def test_a_finished_run_is_kept_for_its_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "CATCH_UP_FRAMES", 7)  # several catch-up messages
    client = _calm_client(monkeypatch)
    played = _messages(client, "/ws/live?family=calm&speed=1000")
    assert played[-1]["type"] == "run_finished"
    rejoined = _messages(client, "/ws/live?rejoin=true")
    chunks = [m for m in rejoined if m["type"] == "catch_up"]
    assert all(len(c["frames"]) <= 7 for c in chunks) and len(chunks) > 1
    replayed = [frame for chunk in chunks for frame in chunk["frames"]]
    assert replayed == [m for m in played if m["type"] == "tick"]
    assert rejoined[-1] == played[-1]


def test_a_new_run_drops_the_kept_one(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _calm_client(monkeypatch)
    _messages(client, "/ws/live?family=calm&speed=1000")
    assert _kept(client)["seed"] == 0  # type: ignore[index]
    with client.websocket_connect("/ws/live?family=calm&seed=9&speed=1000") as ws:
        assert json.loads(ws.receive_text())["seed"] == 9
        assert client.get("/api/live").json() is None  # dropped as soon as the new run starts


def test_a_new_run_drops_the_kept_one_even_while_its_models_are_fitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "default_models", lambda: time.sleep(0.5) or _models())
    client = _calm_client(monkeypatch)
    _messages(client, "/ws/live?family=calm&speed=1000")
    assert _kept(client) is not None
    with client.websocket_connect("/ws/live?family=calm&agent=sentinel&speed=1000") as ws:
        assert json.loads(ws.receive_text())["type"] == "preparing"
        assert client.get("/api/live").json() is None  # a reload now must not bring the old one


def test_a_stopped_run_is_forgotten_but_only_by_its_own_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _calm_client(monkeypatch)
    with client.websocket_connect("/ws/live?family=calm&speed=50") as ws:
        run_id = json.loads(ws.receive_text())["run_id"]
        ws.receive_text()
    assert _kept(client) is not None
    assert client.delete(f"/api/live?run_id={run_id + 1}").status_code == 204
    assert client.get("/api/live").json() is not None  # another run's id: kept
    assert client.delete(f"/api/live?run_id={run_id}").status_code == 204
    assert client.get("/api/live").json() is None


def test_a_console_that_left_during_the_fit_leaves_no_run_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "default_models", lambda: time.sleep(0.5) or _models())
    client = _calm_client(monkeypatch)
    with client.websocket_connect("/ws/live?family=calm&agent=sentinel&speed=1000") as ws:
        assert json.loads(ws.receive_text())["type"] == "preparing"
    time.sleep(1.0)  # the fit has finished by now
    assert client.get("/api/live").json() is None


def test_a_waiting_approval_can_be_answered_after_rejoining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "generate", _crash_scenario)
    client = TestClient(create_app(topology=TOPO, detector=_detector()))
    url = "/ws/live?family=crash&agent=rules&preset=conservative&speed=1000"
    with client.websocket_connect(url) as ws:
        ws.receive_text()
        while not (message := json.loads(ws.receive_text()))["approvals"]:
            pass
        ws.send_text(json.dumps({"type": "playback", "paused": True}))  # stop it running away
        request_id = message["approvals"][0]["request_id"]
    assert _kept(client) is not None

    with client.websocket_connect("/ws/live?rejoin=true") as ws:
        ws.receive_text()
        message = json.loads(ws.receive_text())
        while message["type"] == "catch_up":
            last = message["frames"][-1]
            message = json.loads(ws.receive_text())
        assert [a["request_id"] for a in last["approvals"]] == [request_id]  # still waiting
        ws.send_text(json.dumps({"type": "decide", "request_id": request_id, "approve": True}))
        ws.send_text(json.dumps({"type": "playback", "paused": False}))
        statuses = []
        while (message := json.loads(ws.receive_text()))["type"] != "run_finished":
            if message["type"] == "tick":
                statuses += [e["status"] for e in message["events"] if e["event"] == "action"]
    assert statuses[:2] == ["approved", "running"]


def _site(qps: float | None = 2500.0, *, announced: bool = True) -> SiteTelemetry:
    return SiteTelemetry(qps, 8.0, 0.0, 0.0, qps, 0.0, announced, 1.0 if announced else 0.0)


@pytest.mark.parametrize(
    ("server", "site", "expected"),
    [
        (ServerTelemetry(0.6, 0.4, 1300.0), _site(), "ok"),
        (ServerTelemetry(0.04, 0.15, 0.0), _site(), "down"),  # crashed: idle CPU, serving nothing
        (ServerTelemetry(None, None, 0.0), _site(), "down"),  # dead host: no CPU or memory reading
        (ServerTelemetry(1.0, 0.4, 2000.0), _site(), "busy"),  # carrying its sibling's load
        (ServerTelemetry(0.7, 0.88, 900.0), _site(), "busy"),  # leaking memory
        (ServerTelemetry(0.03, 0.3, 0.0), _site(announced=False), "idle"),  # withdrawn site
        (ServerTelemetry(0.03, 0.3, 0.0), _site(qps=20.0), "ok"),  # nothing to serve is not down
        (ServerTelemetry(0.6, 0.4, None), _site(), None),  # missing reading: can't tell
    ],
)
def test_server_status_reads_a_servers_own_telemetry(
    server: ServerTelemetry, site: SiteTelemetry, expected: str | None
) -> None:
    assert server_status(server, site) == expected


def test_frames_tell_a_crashed_server_from_its_overloaded_sibling() -> None:
    run = LiveRun(Scenario("calm", 0, SHORT, ()), "noop", TOPO, _detector())
    for _ in range(10):
        frame = run.step()
    assert set(frame.servers) == set(TOPO.servers)
    assert {s.status for s in frame.servers.values()} == {"ok"}
    assert frame.servers["ott-1"].site == "ott"
    run.apply(Inject(kind="crash", target="ott-1"))
    for _ in range(5):
        frame = run.step()
    assert frame.servers["ott-1"].status == "down"
    assert frame.servers["ott-1"].served_qps == 0
    assert frame.servers["ott-2"].status == "busy"  # it takes ott-1's queries
    others = {s.status for k, s in frame.servers.items() if s.site != "ott"}
    assert others == {"ok"}


def test_a_missing_reading_keeps_a_servers_last_status(monkeypatch: pytest.MonkeyPatch) -> None:
    run = LiveRun(Scenario("calm", 0, SHORT, ()), "noop", TOPO, _detector())
    for _ in range(5):
        before = run.step()
    monkeypatch.setattr(app_module, "server_status", lambda server, site: None)
    frame = run.step()
    assert {k: s.status for k, s in frame.servers.items()} == {
        k: s.status for k, s in before.servers.items()
    }
