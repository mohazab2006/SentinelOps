"""Tests for the console API: HTTP endpoints, the live WebSocket and LiveRun."""

from __future__ import annotations

import dataclasses
import json
from functools import cache
from pathlib import Path
from typing import Any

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
    create_app,
    incident_view,
)
from sentinelops.detect import IsolationDetector, healthy_windows
from sentinelops.detect.features import WARMUP_TICKS
from sentinelops.policy import Preset
from sentinelops.scenarios import FAMILIES, Scenario
from sentinelops.sim.faults import Fault, FaultKind
from sentinelops.sim.topology import SiteId, default_topology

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


def test_options(client: TestClient) -> None:
    body = client.get("/api/options").json()
    assert body["families"] == list(FAMILIES)
    assert "noop" in body["agents"]
    assert body["presets"] == [p.value for p in Preset]
    assert body["alert_threshold"] == ALERT_THRESHOLD


# ----------------------------------------------------------------- WebSocket


def test_live_run_sends_start_every_tick_and_finish(client: TestClient) -> None:
    messages = _messages(client, "/ws/live?family=crash&seed=3&speed=1000")
    start, *ticks, finish = messages
    assert start == {
        "type": "run_started",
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
    assert incident.handoff is None  # fixed on its own: nothing to hand over
    assert json.loads(frames[-1].model_dump_json())["incidents"][0]["site"] == "lon"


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
