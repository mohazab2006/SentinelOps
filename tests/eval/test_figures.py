"""Tests for the report's figures and tables."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun, episodes
from sentinelops.eval.figures import COLORS, FIGURES, LABELS, MARKERS, results
from sentinelops.eval.harness import RunResult

FAMILIES = ["crash", "flood"]
SEEDS = range(100, 106)


def synthetic_runs(name: str) -> list[ExperimentRun]:
    """Runs where SentinelOps fails fewer queries than every other agent, on every seed."""
    extra = {"sentinel": 0.0, "rules": 0.004, "fixed_probes": 0.002, "local_forecast": 0.001}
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
    ablations = FIGURES["ablations"](synthetic_runs("ablations"), tmp_path)[-1].read_text()
    assert "fixed_probes vs sentinel" in ablations
    assert "local_forecast vs sentinel" in ablations
    assert "[+0.20%, +0.20%]*" in ablations
    assert "[+0.10%, +0.10%]*" in ablations
    presets = FIGURES["presets"](synthetic_runs("presets"), tmp_path)[-1].read_text()
    assert presets.startswith("scripted operator answers every approval after 120 s")
    assert presets.count("\nsentinel ") == presets.count("\nrules ") == 5


def test_results_picks_one_condition() -> None:
    runs = synthetic_runs("stress")
    noisy = results(runs, "noisy")
    assert len(noisy) == len(FAMILIES) * len(SEEDS) * 2
    assert results(runs, "unknown") == []
