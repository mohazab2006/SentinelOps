"""Tests for the ``sentinelops run`` command."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from sentinelops import cli
from sentinelops.agent.sentinel import ALERT_THRESHOLD
from sentinelops.eval import harness
from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun, episodes

SHORT = ["--horizon", "1601"]  # the shortest horizon every scenario family accepts


@pytest.mark.parametrize(
    ("text", "seeds"),
    [
        ("7", [7]),
        ("0-4", [0, 1, 2, 3, 4]),
        ("0,2,10-12", [0, 2, 10, 11, 12]),
        (" 3 , 1-2 ", [3, 1, 2]),
        ("1-3,2-4", [1, 2, 3, 4]),
    ],
)
def test_parse_seeds(text: str, seeds: list[int]) -> None:
    assert cli.parse_seeds(text) == seeds


@pytest.mark.parametrize("text", ["", "a", "3-1", "-2", "1-", "1,,2", "0-x"])
def test_parse_seeds_rejects_bad_lists(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_seeds(text)


def test_run_prints_one_row_per_seed_and_the_mean(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--family", "crash", "--agent", "noop", "--seeds", "0-1", *SHORT]) == 0
    out = capsys.readouterr().out
    assert "family=crash agent=noop horizon=1601 ticks" in out
    rows = [line.split() for line in out.splitlines() if line.split()[:1] in (["0"], ["1"])]
    assert [row[0] for row in rows] == ["0", "1"]
    assert all(row[1] == "crash" for row in rows)
    assert "mean failed share over 2 run(s):" in out
    assert "(sd " in out


def test_run_writes_event_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "events"
    args = ["run", "--family", "flood", "--agent", "noop", "--seeds", "4", *SHORT]
    assert cli.main([*args, "--events", str(out_dir)]) == 0
    log = out_dir / "flood-noop-seed4.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith('{"event":"run_started"')
    assert "mean failed share over 1 run(s):" in capsys.readouterr().out


def test_event_logs_are_identical_across_invocations(tmp_path: Path) -> None:
    args = ["run", "--family", "hardware", "--agent", "noop", "--seeds", "1", *SHORT]
    cli.main([*args, "--events", str(tmp_path / "a")])
    cli.main([*args, "--events", str(tmp_path / "b")])
    name = "hardware-noop-seed1.jsonl"
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run", "--family", "crash", "--agent", "oracle"], "invalid choice: 'oracle'"),
        (["run", "--family", "earthquake", "--agent", "noop"], "invalid choice: 'earthquake'"),
        (["run", "--family", "crash", "--agent", "noop", "--horizon", "900"], "horizon"),
        (["run", "--family", "crash", "--agent", "noop", "--seeds", "5-2"], "invalid seed range"),
        (["run", "--agent", "noop"], "--family"),
    ],
)
def test_run_rejects_bad_arguments(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["tune-baseline", "--seeds", "1000"], "not in the tune split"),
        (["tune-baseline", "--seeds", "100", "--workers", "0"], "--workers must be at least 1"),
    ],
)
def test_tune_baseline_never_touches_the_test_split(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_tune_baseline_prints_every_setting_best_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["tune-baseline", "--seeds", "100", "--families", "crash", "--workers", "1"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "tune seeds 1 per family | families: crash" in out
    assert "default" in out
    assert "best: " in out


def test_unavailable_agent_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ghost = MappingProxyType({**harness.AGENTS, "rules": "sentinelops.ghost:Ghost"})
    monkeypatch.setattr(harness, "AGENTS", ghost)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run", "--family", "crash", "--agent", "rules"])
    assert exit_info.value.code == 2
    assert "agent 'rules' is not available" in capsys.readouterr().err


def test_unusable_events_path_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    taken = tmp_path / "events"
    taken.write_text("not a directory")
    argv = ["run", "--family", "crash", "--agent", "noop", *SHORT, "--events", str(taken)]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert "cannot write event logs to" in capsys.readouterr().err
    assert taken.read_text() == "not a directory"  # nothing was simulated or overwritten


def test_report_detection_prints_detection_and_diagnosis(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["report-detection", "--tune-seeds", "100", "--train-seeds", "0"]
    assert cli.main([*args, "--healthy-seeds", "0", "--families", "crash", "hardware"]) == 0
    captured = capsys.readouterr()
    assert "tune seeds 100 | families: crash hardware" in captured.out
    assert "Detection (benign surges count as positives)" in captured.out
    assert "Sensitivity: benign surges count as healthy" in captured.out
    assert "Benign-surge windows alerted: 0.0% of 0" in captured.out
    assert "Diagnosis given an alert" in captured.out
    assert "labelling 2 tune runs" in captured.err  # progress goes to stderr


def test_report_detection_final_scores_the_test_split_at_the_frozen_threshold(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["report-detection", "--final", "--test-seeds", "1000", "--train-seeds", "0"]
    assert cli.main([*args, "--healthy-seeds", "0", "--families", "crash", "hardware"]) == 0
    captured = capsys.readouterr()
    assert "test seeds 1000 | families: crash hardware" in captured.out
    assert f"alert threshold frozen at {ALERT_THRESHOLD}" in captured.out
    assert f"threshold  {ALERT_THRESHOLD:.4f}" in captured.out
    assert "labelling 2 test runs" in captured.err


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["--tune-seeds", "1000"], "not in the tune split"),  # the held-out test split
        (["--tune-seeds", "5"], "not in the tune split"),
        (["--train-seeds", "100"], "not in the train split"),
        (["--test-seeds", "1000"], "--test-seeds needs --final"),
        (["--final", "--test-seeds", "100"], "not in the test split"),
    ],
)
def test_report_detection_refuses_seeds_from_another_split(
    args: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["report-detection", *args])
    assert exit_info.value.code == 2
    assert problem in capsys.readouterr().err


def test_audit_explanations_prints_the_audit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_audit(families: Any, seeds: Any, **kwargs: Any) -> list[Any]:
        seen.update(families=list(families), seeds=list(seeds))
        return []

    monkeypatch.setattr(cli, "audit", fake_audit)
    argv = ["audit-explanations", "--seeds", "100-101", "--families", "crash", "--workers", "1"]
    assert cli.main(argv) == 0
    assert seen == {"families": ["crash"], "seeds": [100, 101]}
    out = capsys.readouterr().out
    assert "tune split, 2 seeds per family | families: crash" in out
    assert "evidence" in out


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["--split", "test"], "pass --final"),
        (["--seeds", "1000"], "not in the tune split"),
        (["--workers", "0"], "--workers must be at least 1"),
    ],
)
def test_audit_explanations_refuses_bad_arguments(
    args: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["audit-explanations", *args])
    assert exit_info.value.code == 2
    assert problem in capsys.readouterr().err


def test_serve_starts_uvicorn_with_the_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uvicorn

    calls: list[tuple[object, dict[str, object]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    assert cli.main(["serve", "--port", "8123", "--console", str(tmp_path)]) == 0
    (app, kwargs) = calls[0]
    assert kwargs == {"host": "127.0.0.1", "port": 8123}
    assert app.title == "SentinelOps console API"  # type: ignore[attr-defined]


def test_serve_says_when_there_is_no_built_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    assert cli.main(["serve", "--console", str(tmp_path / "missing")]) == 0
    assert "serving the API only" in capsys.readouterr().err


def test_compare_prints_a_paired_table_per_metric(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["compare", "--candidate", "rules", "--baseline", "noop", "--seeds", "100-101"]
    assert cli.main([*argv, "--families", "crash", "--workers", "1"]) == 0
    captured = capsys.readouterr()
    assert "rules vs noop | tune split, 2 seeds per family | families: crash" in captured.out
    assert "\nfailure_share\n" in captured.out
    assert "\napprovals: 0 for both agents in every run\n" in captured.out  # no policy
    tables = captured.out.count("\nfamily ")
    assert 2 <= tables <= 4  # an all-zero metric prints one line instead of a table
    assert captured.out.count("\ncrash ") == captured.out.count("\nall ") == tables
    assert "4/4 runs" in captured.err


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["--split", "test"], "pass --final"),
        (["--seeds", "0-2"], "seeds [0, 1, 2] are not in the tune split"),
        (["--split", "test", "--final", "--seeds", "100"], "not in the test split"),
        (["--baseline", "sentinel"], "must be different agents"),
        (["--workers", "0"], "--workers must be at least 1"),
    ],
)
def test_compare_refuses_bad_arguments(
    args: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["compare", *args])
    assert exit_info.value.code == 2
    assert problem in capsys.readouterr().err


def _fake_experiment_runs(name: str) -> list[ExperimentRun]:
    runs = []
    for e in episodes(EXPERIMENTS[name], ["crash"], [100, 101]):
        share = 0.01 if e.agent == "sentinel" else 0.02
        result = harness.RunResult(
            e.family, e.seed, e.agent, 1800, 100.0, 100.0 * share, share,
            MappingProxyType({}), 1, 1, 0, 0, 0, 0, "",
        )  # fmt: skip
        runs.append(ExperimentRun(e.condition, result))
    return runs


def test_experiment_saves_runs_then_draws_from_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(names: list[str], families: list[str], seeds: list[int], **kwargs: Any) -> Any:
        assert (families, seeds) == (["crash"], [100, 101])
        out = {name: _fake_experiment_runs(name) for name in names}
        for name in names:
            kwargs["progress"](name, 1, 1)
            kwargs["done"](name, out[name])
        return out

    monkeypatch.setattr(cli, "run_experiments", fake_run)
    argv = ["experiment", "headline", "presets", "--families", "crash", "--seeds", "100-101"]
    assert cli.main([*argv, "--out", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "headline: 1/1 runs" in captured.err
    printed = captured.out.split()
    assert printed[0] == (tmp_path / "figures" / "headline.png").as_posix()
    assert len(printed) == 6
    assert all(Path(p).is_file() for p in printed)
    assert {p.name for p in (tmp_path / "runs").iterdir()} == {"headline.json", "presets.json"}

    for p in printed:
        Path(p).unlink()
    monkeypatch.setattr(cli, "run_experiments", None)  # --replot must not run anything
    assert cli.main(["experiment", "headline", "--replot", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "figures" / "headline.pdf").is_file()


def test_experiment_all_runs_every_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[list[str]] = []

    def fake_run(names: list[str], families: list[str], seeds: list[int], **kwargs: Any) -> Any:
        asked.append(names)
        assert seeds == list(range(100, 140))  # the whole tune split
        return {name: _fake_experiment_runs(name) for name in names}

    monkeypatch.setattr(cli, "run_experiments", fake_run)
    assert cli.main(["experiment", "--all", "--out", str(tmp_path)]) == 0
    assert asked == [list(EXPERIMENTS)]


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        ([], "name the experiments to run, or pass --all"),
        (["headline", "--all"], "not both"),
        (["nope"], "unknown experiments ['nope']"),
        (["--all", "--split", "test"], "pass --final"),
        (["--all", "--seeds", "0-2"], "not in the tune split"),
        (["--all", "--workers", "0"], "--workers must be at least 1"),
        (["headline", "--replot", "--out", "nowhere"], "no saved runs at nowhere"),
    ],
)
def test_experiment_refuses_bad_arguments(
    args: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["experiment", *args])
    assert exit_info.value.code == 2
    assert problem in capsys.readouterr().err


def test_compare_help_shows_a_plain_percent_sign(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["compare", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())  # undo argparse's line wrapping
    assert "95% bootstrap confidence interval" in help_text


def test_incident_replays_each_agent_and_draws_the_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from sentinelops.eval.incident_data import record_incident as real

    replayed: list[str] = []

    def fake(scenario: Any, agent: Any, topology: Any) -> Any:
        replayed.append(agent.name)
        assert (scenario.family, scenario.seed) == ("crash", 100)
        return real(scenario, agent, topology)

    monkeypatch.setattr(cli, "record_incident", fake)
    argv = ["incident", "crash", "100", "--agents", "noop", "rules", "noop"]
    assert cli.main([*argv, "--out", str(tmp_path)]) == 0
    assert replayed == ["noop", "rules"]  # in order, each once
    printed = capsys.readouterr().out.split()
    assert [Path(p).relative_to(tmp_path).as_posix() for p in printed] == [
        "figures/incident-crash-100.png",
        "figures/incident-crash-100.pdf",
        "tables/incident-crash-100.txt",
    ]
    table = Path(printed[-1]).read_text(encoding="utf-8")
    assert "restart yyz-1, succeeded" in table


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        (["crash", "1000"], "pass --final"),
        (["crash", "5"], "seed 5 is not in the tune or test split"),
        (["crash", "100", "--agents", "nope"], "invalid choice: 'nope'"),
        (["nope", "100"], "invalid choice: 'nope'"),
    ],
)
def test_incident_refuses_bad_arguments(
    args: list[str], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["incident", *args])
    assert exit_info.value.code == 2
    assert problem in capsys.readouterr().err
