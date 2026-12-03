"""The report's figures and tables, drawn from saved experiment runs.

Each experiment of :mod:`sentinelops.eval.experiments` gets one figure (PNG
for screens, PDF for print) and one text table with every number the figure
shows, so no value is readable from colour alone.

Comparisons are paired (see :mod:`sentinelops.eval.stats`) and drawn as
interval plots: a dot at the mean difference in the share of legitimate
queries failed, in percentage points, and a line across its 95% bootstrap
interval. A filled dot marks an interval that excludes 0; a hollow dot, one
that does not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun
from sentinelops.eval.harness import RunResult
from sentinelops.eval.presets import (
    DEFAULT_APPROVAL_DELAY,
    PresetRun,
    format_presets,
    summarize_presets,
)
from sentinelops.eval.stats import (
    ALL_FAMILIES,
    PairedDifference,
    compare,
    format_comparison,
)
from sentinelops.policy.presets import Preset

COLORS: Mapping[str, str] = {
    "sentinel": "#257de0",
    "rules": "#f47230",
    "fixed_probes": "#00b894",
    "local_forecast": "#f2a600",
}
"""One colour per agent, the same in every figure (validated for colour-blind readers)."""

MARKERS: Mapping[str, str] = {
    "sentinel": "o",
    "rules": "s",
    "fixed_probes": "D",
    "local_forecast": "^",
}
"""One marker shape per agent, so agents differ by more than colour."""

LABELS: Mapping[str, str] = {
    "sentinel": "SentinelOps",
    "rules": "Rules baseline",
    "fixed_probes": "Fixed probe order",
    "local_forecast": "Site-local forecast",
}
"""How each agent is named in figures."""

_INK = "#191919"
_MUTED = "#666666"
_GRID = "#e6e6e6"
_DPI = 200

_STYLE: dict[Any, Any] = {  # rc_context wants literal keys
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": _MUTED,
    "axes.labelcolor": _INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "xtick.labelcolor": _INK,
    "ytick.labelcolor": _INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed TrueType, so text stays text in the PDF
}

Rows = Sequence[tuple[str, PairedDifference]]


def results(runs: Sequence[ExperimentRun], condition: str) -> list[RunResult]:
    """The results of the runs made under ``condition``."""
    return [run.result for run in runs if run.condition == condition]


def _interval_plot(
    ax: Axes, rows: Mapping[str, Rows], *, xlabel: str, better: str, worse: str
) -> None:
    """Dots at mean differences (pp) with 95% intervals, one row per label.

    Args:
        ax: Where to draw.
        rows: Per agent (the series), its ``(label, difference)`` rows; every
            series has the same labels in the same order.
        xlabel: The x-axis title.
        better: What a negative difference means (shown left of 0).
        worse: What a positive difference means (shown right of 0).
    """
    series = list(rows)
    labels = [label for label, _ in rows[series[0]]]
    step = 0.22
    for k, agent in enumerate(series):
        offset = (k - (len(series) - 1) / 2) * step
        for i, (_, d) in enumerate(rows[agent]):
            y = i + offset
            ax.plot([100 * d.low, 100 * d.high], [y, y], color=COLORS[agent], lw=2, zorder=2)
            ax.plot(
                100 * d.mean_difference,
                y,
                marker=MARKERS[agent],
                ms=7,
                color=COLORS[agent],
                mfc=COLORS[agent] if d.significant else "white",
                mew=1.5,
                zorder=3,
            )
    ax.axvline(0, color=_MUTED, lw=1, zorder=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)  # first label on top
    if ALL_FAMILIES in labels:
        ax.axhline(labels.index(ALL_FAMILIES) - 0.5, color=_GRID, lw=1)
    ax.grid(axis="x", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    low, high = ax.get_xlim()
    reach = max(abs(low), abs(high))
    ax.set_xlim(-reach, reach)  # 0 in the middle, so left and right compare fairly
    for x, text, align in ((-reach, better, "left"), (reach, worse, "right")):
        ax.annotate(
            text,
            (x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha=align,
            va="bottom",
            color=_MUTED,
            fontsize=8,
        )


def _significance_legend(fig: Figure, agents: Sequence[str]) -> None:
    """Legend naming each series and saying what filled and hollow dots mean."""
    handles = [
        Line2D([], [], color=COLORS[a], marker=MARKERS[a], lw=2, ms=7, label=LABELS[a])
        for a in agents
    ]
    handles += [
        Line2D([], [], ls="", marker="o", ms=7, color=_MUTED, label="interval excludes 0"),
        Line2D(
            [], [], ls="", marker="o", ms=7, color=_MUTED, mfc="white", label="interval includes 0"
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)


def _save(fig: Figure, out: Path, name: str) -> list[Path]:
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.png", folder / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=_DPI, bbox_inches="tight", metadata=_metadata(path))
    return paths


def _metadata(path: Path) -> dict[str, str | None]:
    """Drop the creation date and software version, so the same runs give the same file."""
    if path.suffix == ".pdf":
        return {"CreationDate": None, "Producer": None, "Creator": None}
    return {"Software": None}


def _table(out: Path, name: str, text: str) -> Path:
    folder = out / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.txt"
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    return path


_XLABEL = "difference in share of legitimate queries failed (percentage points)"


def draw_headline(runs: Sequence[ExperimentRun], out: Path) -> list[Path]:
    """SentinelOps minus rules, per family and overall, under normal conditions."""
    differences = compare(results(runs, "none"), "sentinel", "rules")
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(6.0, 3.6), layout="constrained")
        ax = fig.subplots()
        _interval_plot(
            ax,
            {"sentinel": list(differences.items())},
            xlabel=_XLABEL,
            better="← SentinelOps fails fewer",
            worse="rules fail fewer →",
        )
        ax.set_title("SentinelOps minus the rules baseline, by scenario family", loc="left", pad=18)
        _significance_legend(fig, [])
        paths = _save(fig, out, "headline")
    table = format_comparison(differences, "sentinel", "rules")
    return [*paths, _table(out, "headline", f"failure_share, normal conditions\n{table}")]


def draw_stress(runs: Sequence[ExperimentRun], out: Path) -> list[Path]:
    """SentinelOps minus rules over every family, under each stress variant."""
    conditions = EXPERIMENTS["stress"].conditions
    by_variant = {c: compare(results(runs, c), "sentinel", "rules") for c in conditions}
    rows = [(c, d[ALL_FAMILIES]) for c, d in by_variant.items()]
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(6.0, 2.6), layout="constrained")
        ax = fig.subplots()
        _interval_plot(
            ax,
            {"sentinel": rows},
            xlabel=_XLABEL,
            better="← SentinelOps fails fewer",
            worse="rules fail fewer →",
        )
        ax.set_title(
            "SentinelOps minus rules, all families, by monitoring stress", loc="left", pad=18
        )
        _significance_legend(fig, [])
        paths = _save(fig, out, "stress")
    text = "\n\n".join(
        f"failure_share, stress variant {c}\n{format_comparison(d, 'sentinel', 'rules')}"
        for c, d in by_variant.items()
    )
    return [*paths, _table(out, "stress", text)]


def draw_ablations(runs: Sequence[ExperimentRun], out: Path) -> list[Path]:
    """Each ablation minus full SentinelOps, per family and overall.

    One panel per ablation, each with its own scale: one ablation can cost tens
    of points and another a fraction of one, and a shared axis would flatten
    the smaller one onto 0.
    """
    full, *ablated = EXPERIMENTS["ablations"].agents
    done = results(runs, "none")
    by_agent = {agent: compare(done, agent, full) for agent in ablated}
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(3.6 * len(ablated) + 1.0, 4.2), layout="constrained")
        axes = fig.subplots(1, len(ablated), sharey=True, squeeze=False)[0]
        for ax, (agent, d) in zip(axes, by_agent.items(), strict=True):
            _interval_plot(
                ax,
                {agent: list(d.items())},
                xlabel="difference (percentage points)",
                better="← ablation fewer",
                worse="SentinelOps fewer →",
            )
            ax.set_title(LABELS[agent], loc="left", pad=18)
        fig.suptitle(
            "Ablations minus full SentinelOps: share of legitimate queries failed, by family",
            x=0.02,
            ha="left",
            fontsize=10,
        )
        _significance_legend(fig, ablated)
        paths = _save(fig, out, "ablations")
    text = "\n\n".join(
        f"failure_share, {agent} vs {full}\n{format_comparison(d, agent, full)}"
        for agent, d in by_agent.items()
    )
    return [*paths, _table(out, "ablations", text)]


def draw_presets(runs: Sequence[ExperimentRun], out: Path) -> list[Path]:
    """Failure share and operator approvals per run, for each agent and autonomy preset."""
    preset_runs = [
        PresetRun(Preset(run.condition), DEFAULT_APPROVAL_DELAY, run.result) for run in runs
    ]
    summaries = summarize_presets(preset_runs)
    order = [str(p) for p in Preset]
    names = [p.replace("_", " ") for p in order]
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(7.4, 3.3), layout="constrained")
        left, right = fig.subplots(1, 2, sharex=True)
        for agent in EXPERIMENTS["presets"].agents:
            own = {str(s.preset): s for s in summaries if s.agent == agent}
            x = [i for i, p in enumerate(order) if p in own]
            for ax, values in (
                (left, [100 * own[order[i]].mean_failure_share for i in x]),
                (right, [own[order[i]].approvals_per_run for i in x]),
            ):
                ax.plot(
                    x,
                    values,
                    color=COLORS[agent],
                    marker=MARKERS[agent],
                    ms=7,
                    lw=2,
                    mec="white",
                    mew=1,
                    label=LABELS[agent],
                )
        left.set_title("Legitimate queries failed (%)", loc="left")
        right.set_title(
            f"Approvals asked per run (answered after {DEFAULT_APPROVAL_DELAY} s)", loc="left"
        )
        for ax in (left, right):
            ax.set_xticks(range(len(order)), names, rotation=25, ha="right")
            ax.grid(axis="y", color=_GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
        fig.supxlabel("autonomy preset, least to most autonomous", fontsize=9)
        fig.legend(
            handles=list(left.get_lines()),
            loc="outside upper center",
            ncol=2,
        )
        paths = _save(fig, out, "presets")
    table = format_presets(summaries)
    note = f"scripted operator answers every approval after {DEFAULT_APPROVAL_DELAY} s"
    return [*paths, _table(out, "presets", f"{note}\n{table}")]


FIGURES: Mapping[str, Callable[[Sequence[ExperimentRun], Path], list[Path]]] = {
    "headline": draw_headline,
    "stress": draw_stress,
    "ablations": draw_ablations,
    "presets": draw_presets,
}
"""The drawing function of each experiment in :data:`~sentinelops.eval.experiments.EXPERIMENTS`."""
