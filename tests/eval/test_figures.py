"""Tests for the report's figures and tables."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun, episodes
from sentinelops.eval.figures import (
    COLORS,
    FIGURES,
    LABELS,
    MARKERS,
    agent_summary,
    paired_time_to_clear,
    results,
)
from sentinelops.eval.harness import RunResult

FAMILIES = ["crash", "flood"]
SEEDS = range(100, 106)


def synthetic_runs(name: str) -> list[ExperimentRun]:
    """Runs where SentinelOps fails fewer queries than every other agent, on every seed."""
    extra = {
        "sentinel": 0.0,
        "rules": 0.004,
        "rules_tuned": 0.003,
        "fixed_probes": 0.002,
        "local_forecast": 0.001,
        "noop": 0.01,
    }
    runs = []
    for e in episodes(EXPERIMENTS[name], FAMILIES, list(SEEDS)):
        share = 0.001 * (e.seed % 5) + extra[e.agent]
        result = RunResult(
            e.family, e.seed, e.agent, 1800, 1000.0, 1000.0 * share, share,
            MappingProxyType({}), 2, 2, 0, 0, 0, 3 if e.agent == "rules" else 1, "",
        )  # fmt: skip
        runs.append(ExperimentRun(e.condition, result))
    return runs


def test_every_experiment_has_a_figure_and_every_agent_a_look() -> None:
    assert set(FIGURES) == set(EXPERIMENTS)
    agents = {agent for experiment in EXPERIMENTS.values() for agent in experiment.agents}
    assert agents <= set(COLORS) & set(MARKERS) & set(LABELS)
    assert len(set(COLORS.values())) == len(set(MARKERS.values())) == len(COLORS)


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_each_figure_writes_a_png_a_pdf_and_a_table(name: str, tmp_path: Path) -> None:
    paths = FIGURES[name](synthetic_runs(name), tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        f"figures/{name}.png",
        f"figures/{name}.pdf",
        f"tables/{name}.txt",
    ]
    png, pdf, table = paths
    assert png.read_bytes().startswith(b"\x89PNG")
    assert pdf.read_bytes().startswith(b"%PDF")
    assert table.read_text().strip()


def test_figures_are_the_same_file_every_time(tmp_path: Path) -> None:
    runs = synthetic_runs("ablations")
    first = [p.read_bytes() for p in FIGURES["ablations"](runs, tmp_path / "a")]
    second = [p.read_bytes() for p in FIGURES["ablations"](runs, tmp_path / "b")]
    assert first == second  # no timestamps: regenerating does not change the files


def test_tables_hold_the_numbers_the_figures_show(tmp_path: Path) -> None:
    headline = FIGURES["headline"](synthetic_runs("headline"), tmp_path)[-1].read_text()
    assert "failure_share, normal conditions" in headline
    assert "-0.40%  [-0.40%, -0.40%]*" in headline  # 0.4 pp lower on every run: significant
    assert "  12/0" in headline  # better on all 12 pairs, worse on none
    stress = FIGURES["stress"](synthetic_runs("stress"), tmp_path)[-1].read_text()
    for variant in EXPERIMENTS["stress"].conditions:
        assert f"stress variant {variant}\n" in stress
        tuned = f"stress variant {variant}, rules thresholds tuned on the tuning split\n"
        assert tuned in stress
    ablations = FIGURES["ablations"](synthetic_runs("ablations"), tmp_path)[-1].read_text()
    assert "fixed_probes vs sentinel" in ablations
    assert "local_forecast vs sentinel" in ablations
    assert "[+0.20%, +0.20%]*" in ablations
    assert "[+0.10%, +0.10%]*" in ablations
    presets = FIGURES["presets"](synthetic_runs("presets"), tmp_path)[-1].read_text()
    assert presets.startswith("scripted operator answers every approval after 120 s")
    assert presets.count("\nsentinel ") == presets.count("\nrules ") == 5
    assert "sentinel minus rules, all families" in presets
    assert presets.count("[-0.40, -0.40]*") == 5  # 0.4 pp lower on every run, every preset


def test_the_baseline_table_compares_with_the_tuned_rules_and_summarises_every_agent(
    tmp_path: Path,
) -> None:
    table = FIGURES["baseline"](synthetic_runs("baseline"), tmp_path)[-1].read_text()
    assert "rules thresholds tuned on the tuning split" in table
    assert "-0.30%  [-0.30%, -0.30%]*" in table  # 0.3 pp below the tuned rules on every run
    summary = table[table.index("agent ") :]
    for agent in EXPERIMENTS["baseline"].agents:
        assert f"\n{agent} " in summary
    assert "0/6" in summary  # no crash run carries a time to clear here: none counted
    assert "surge act" in summary


def test_agent_summary_times_only_the_runs_whose_faults_were_all_cleared() -> None:
    def run(agent: str, family: str, seed: int, clear: int | None, actions: int) -> RunResult:
        return RunResult(
            family, seed, agent, 1800, 1000.0, 10.0, 0.01, MappingProxyType({}),
            actions, actions, 1, 0, 0, 0, "", clear,
        )  # fmt: skip

    done = [
        run("sentinel", "crash", 1, 60, 1),
        run("sentinel", "hardware", 2, 600, 1),
        run("sentinel", "benign_surge", 3, 300, 0),
        run("noop", "crash", 1, None, 0),
        run("noop", "hardware", 2, None, 0),
        run("noop", "benign_surge", 3, 300, 0),
    ]
    lines = agent_summary(done, ["sentinel", "noop"]).splitlines()
    sentinel = next(line for line in lines if line.startswith("sentinel"))
    noop = next(line for line in lines if line.startswith("noop "))
    assert "2/2" in sentinel and "330 s" in sentinel  # mean of 60 and 600
    assert "0/2" in noop and " - " in noop  # nothing cleared: no time
    assert sentinel.rstrip().endswith("0.00")  # no action on the surge


def test_time_to_clear_is_compared_only_on_runs_both_agents_cleared() -> None:
    def run(agent: str, seed: int, clear: int | None) -> RunResult:
        return RunResult(
            "crash", seed, agent, 1800, 1000.0, 10.0, 0.01, MappingProxyType({}),
            1, 1, 0, 0, 0, 0, "", clear,
        )  # fmt: skip

    done = [
        run("sentinel", 1, 100),
        run("rules_tuned", 1, 160),
        run("sentinel", 2, 200),
        run("rules_tuned", 2, 230),
        run("sentinel", 3, 50),  # only SentinelOps cleared seed 3: left out
        run("rules_tuned", 3, None),
    ]
    paired = paired_time_to_clear(done, "sentinel", "rules_tuned")
    assert paired is not None
    assert paired.n == 2
    assert paired.mean_difference == pytest.approx(-45.0)
    assert (paired.better, paired.worse) == (2, 0)
    assert paired_time_to_clear(done[4:], "sentinel", "rules_tuned") is None


def test_results_picks_one_condition() -> None:
    runs = synthetic_runs("stress")
    noisy = results(runs, "noisy")
    assert len(noisy) == len(FAMILIES) * len(SEEDS) * len(EXPERIMENTS["stress"].agents)
    assert results(runs, "unknown") == []
