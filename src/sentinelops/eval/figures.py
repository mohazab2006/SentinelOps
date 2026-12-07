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
from typing import Any, NamedTuple

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from sentinelops.eval.experiments import EXPERIMENTS, ExperimentRun
from sentinelops.eval.harness import RunResult
from sentinelops.eval.incident_data import IncidentSeries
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
    paired_bootstrap,
)
from sentinelops.policy.presets import Preset

COLORS: Mapping[str, str] = {
    "sentinel": "#257de0",
    "rules": "#f47230",
    "rules_tuned": "#a8461a",
    "fixed_probes": "#00b894",
    "local_forecast": "#f2a600",
    "noop": "#8c8c8c",
}
"""One colour per agent, the same in every figure (validated for colour-blind readers)."""

MARKERS: Mapping[str, str] = {
    "sentinel": "o",
    "rules": "s",
    "rules_tuned": "P",
    "fixed_probes": "D",
    "local_forecast": "^",
    "noop": "v",
}
"""One marker shape per agent, so agents differ by more than colour."""

LABELS: Mapping[str, str] = {
    "sentinel": "SentinelOps",
    "rules": "Rules baseline",
    "rules_tuned": "Rules, tuned",
    "fixed_probes": "Fixed probe order",
    "local_forecast": "Site-local forecast",
    "noop": "No agent",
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
    """SentinelOps minus each runbook over every family, under each stress variant.

    The hand-set and the tuned runbook face the same stressed scenarios, so the
    stress comparison is made against the strongest baseline too.
    """
    conditions = EXPERIMENTS["stress"].conditions
    baselines = ("rules", "rules_tuned")
    by_baseline = {
        b: {c: compare(results(runs, c), "sentinel", b) for c in conditions} for b in baselines
    }
    rows = {b: [(c, d[ALL_FAMILIES]) for c, d in by_baseline[b].items()] for b in baselines}
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(6.0, 2.9), layout="constrained")
        ax = fig.subplots()
        _interval_plot(
            ax,
            rows,
            xlabel=_XLABEL,
            better="← SentinelOps fails fewer",
            worse="the runbook fails fewer →",
        )
        ax.set_title(
            "SentinelOps minus each runbook, all families, by monitoring stress",
            loc="left",
            pad=18,
        )
        _significance_legend(fig, list(baselines))
        paths = _save(fig, out, "stress")
    blocks = []
    for c in conditions:
        hand = format_comparison(by_baseline["rules"][c], "sentinel", "rules")
        tuned = format_comparison(by_baseline["rules_tuned"][c], "sentinel", "rules_tuned")
        blocks.append(f"failure_share, stress variant {c}\n{hand}")
        blocks.append(
            f"failure_share, stress variant {c}, rules thresholds tuned on the tuning split\n"
            f"{tuned}"
        )
    return [*paths, _table(out, "stress", "\n\n".join(blocks))]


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
    paired = ["paired difference in failure share, sentinel minus rules, all families"]
    for preset in order:
        d = compare(results(runs, preset), "sentinel", "rules")[ALL_FAMILIES]
        star = "*" if d.significant else ""
        paired.append(
            f"  {preset:<14}{100 * d.mean_difference:+.2f}  "
            f"[{100 * d.low:+.2f}, {100 * d.high:+.2f}]{star}  {d.better}/{d.worse}"
        )
    text = "\n".join([note, table, "", *paired])
    return [*paths, _table(out, "presets", text)]


SMOOTHING_TICKS = 15
"""Width of the centred moving mean the incident figure draws failure rates with."""


def _smoothed(values: Sequence[float], width: int = SMOOTHING_TICKS) -> list[float]:
    """Centred moving mean; near the ends it averages over the ticks that exist."""
    half = width // 2
    out = []
    for i in range(len(values)):
        window = values[max(0, i - half) : i + half + 1]
        out.append(sum(window) / len(window))
    return out


class _Action(NamedTuple):
    """One action of an incident window, for drawing."""

    begin: int
    """Tick it was requested (the window's start if that was earlier)."""
    end: int | None
    """Tick it ended; ``None`` if it was still running at the window's end."""
    what: str
    """E.g. ``"restart lon-2"``."""
    status: str
    """Final status, or ``"running"``."""


def _actions(series: IncidentSeries) -> list[_Action]:
    """Every action in the window, paired from its request and final markers, in request order."""
    out: list[_Action] = []
    for m in series.markers:
        if m.kind == "action_requested":
            out.append(_Action(m.tick, None, m.label.removesuffix(" requested"), "running"))
        elif m.kind == "action":
            what, _, status = m.label.rpartition(": ")
            for i, action in enumerate(out):
                if action.what == what and action.end is None:
                    out[i] = action._replace(end=m.tick, status=status)
                    break
            else:
                out.append(_Action(series.start, m.tick, what, status))
    return out


def _label_start(action: _Action, last: int, label_ticks: float) -> float:
    """Where an action's label starts: at its request, or earlier if it would run past ``last``."""
    return min(float(action.begin), last - label_ticks * len(action.what))


def _lanes(actions: Sequence[_Action], last: int, label_ticks: float) -> list[int]:
    """A lane per action, so no two actions or labels in one lane overlap.

    An action takes up its line and its label, which starts at its request
    (moved left if it would run past ``last``, see :func:`_label_start`) and
    is ``label_ticks`` wide per character.
    """
    free: list[float] = []  # per lane, the first tick it is free again
    lanes = []
    for a in actions:
        start = _label_start(a, last, label_ticks)
        end = a.end if a.end is not None else last
        reach = max(end, start + label_ticks * len(a.what))
        lane = next((i for i, f in enumerate(free) if f <= start), len(free))
        if lane == len(free):
            free.append(0.0)
        free[lane] = reach + 4 * label_ticks
        lanes.append(lane)
    return lanes


def _pct(share: float | None) -> str:
    return "—" if share is None else f"{share:.2%}"


def _onset(series: IncidentSeries) -> int:
    """Tick the first fault in the window started (the window is built around it)."""
    return next(m.tick for m in series.markers if m.kind == "fault_started")


def incident_table(series: Sequence[IncidentSeries]) -> str:
    """The incident figure's numbers: failure share per phase, every action, the faults."""
    first = series[0]
    onset = _onset(first)

    def at(tick: int) -> str:
        return f"{tick - onset:+d} s"

    lines = [
        f"incident {first.family} seed {first.seed}, focus site {first.site}, "
        f"ticks {first.start}-{first.end - 1}, fault onset at tick {onset}",
        "share of legitimate queries failed (ground truth); times are seconds after the onset",
        "",
        f"{'agent':<22}{'before':>9}{'during':>9}{'after':>9}  recovered",
    ]
    for s in series:
        recovered = "—" if s.recovered is None else at(s.recovered)
        lines.append(
            f"{LABELS.get(s.agent, s.agent):<22}{_pct(s.phases['before']):>9}"
            f"{_pct(s.phases['during']):>9}{_pct(s.phases['after']):>9}  {recovered}"
        )
    lines += ["", "actions (requested to ended)"]
    for s in series:
        lines.append(f"{LABELS.get(s.agent, s.agent)}:")
        for a in _actions(s):
            ended = "still running at the end" if a.end is None else f"to {at(a.end)}"
            lines.append(f"  {at(a.begin)} {ended}: {a.what}, {a.status}")
        if not _actions(s):
            lines.append("  no actions")
    natural = ("fault_started", "fault_ended")  # a cleared fault is the agent's doing
    events = {(m.tick, m.label) for s in series for m in s.markers if m.kind in natural}
    faults = [f"{at(tick)} {label}" for tick, label in sorted(events)]
    lines += ["", f"faults: {'; '.join(faults)}"]
    return "\n".join(lines)


_LANE = 0.85
"""Height of one action lane in the incident figure, in the strip's y units.

Tall enough that a label (10-pt text above its line) clears the end marker of
the action in the lane above it.
"""

_INCIDENT_WIDTH = 7.38
"""Width of the incident figure in inches: once cropped, just under a Letter
page's text width at half-inch margins, so it is printed at its own size."""

_INCIDENT_STYLE: dict[Any, Any] = {  # every text in the incident figure is 10 pt
    **_STYLE,
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
}

_CHARS_ACROSS = 75
"""Characters of 10-pt text that fit across the incident figure's time axis."""

_POINT_TICKS = 8
"""Actions shorter than this get no request tick: their end marker would cover it."""


def draw_incident(series: Sequence[IncidentSeries], out: Path) -> list[Path]:
    """One incident as each agent handled it: failures over time, and what each agent did.

    The top panel shows the share of legitimate queries failed per tick (a
    centred :data:`SMOOTHING_TICKS`-second mean), with the fault's time shaded.
    Below it, each agent's block shows when the focus site was withdrawn and
    each action as a line from its request to its end: a filled dot for one
    that succeeded, a cross for one that failed, was blocked or was rejected,
    and no end mark for one still running. Overlapping actions get lanes of
    their own. An agent that took no action and never withdrew the site gets
    no block (its line above says enough), unless no agent acted at all.

    Args:
        series: The same scenario's incident for each agent (same window), in
            the order to draw them.
        out: Output folder; files go to ``figures/`` and ``tables/`` under it.

    Returns:
        The PNG, the PDF and the table.

    Raises:
        ValueError: If ``series`` is empty or the series are not one window.
    """
    if not series:
        raise ValueError("no incident series to draw")
    first = series[0]
    if any(
        (s.family, s.seed, s.start, s.end) != (first.family, first.seed, first.start, first.end)
        for s in series
    ):
        raise ValueError("the series are not the same incident window")
    onset = _onset(first)
    seconds = [t - onset for t in first.ticks]
    name = f"incident-{first.family}-{first.seed}"
    # A fault an agent cleared never ends by itself in that run, so look at every run.
    fault_ends = [m.tick for s in series for m in s.markers if m.kind == "fault_ended"]
    fault_end = min(fault_ends) - onset if fault_ends else seconds[-1]
    label_ticks = len(seconds) / _CHARS_ACROSS  # one character of a label, in ticks
    acting = [s for s in series if _actions(s) or not all(s.site_announced)] or list(series)
    blocks = []  # per acting agent: its actions, their lanes, and the block's top y
    y = 0.0
    for s in acting:
        actions = _actions(s)
        lanes = _lanes(actions, first.end - 1, label_ticks)
        blocks.append((actions, lanes, y))
        y += _LANE * max(1, max(lanes, default=0) + 1) + 0.3
    strip = y - 0.3
    with mpl.rc_context(_INCIDENT_STYLE):
        fig = Figure(figsize=(_INCIDENT_WIDTH, 1.75 + 0.36 * strip), layout="constrained")
        top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[0.95, 0.36 * strip])
        top.axvspan(0, fault_end, color="#f1f1f1", lw=0, zorder=0)
        started = next(m.label for m in first.markers if m.kind == "fault_started")
        top.annotate(
            started.removesuffix(" started").replace("_", " "),
            (0, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -4),
            textcoords="offset points",
            va="top",
            color=_MUTED,
        )
        for s in series:
            noop = s.agent == "noop"
            top.plot(
                seconds,
                [100 * v for v in _smoothed(s.failure_rate)],
                color=COLORS.get(s.agent, _MUTED),
                lw=1.4 if noop else 2,
                ls="--" if noop else "-",
                label=LABELS.get(s.agent, s.agent),
                zorder=4 if noop else 3,  # dashed on top, so it shows where lines coincide
            )
        top.set_ylim(0, top.get_ylim()[1] * 1.3)  # headroom: the fault label sits above the lines
        top.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        top.set_ylabel("% failed")
        top.grid(axis="y", color=_GRID, lw=0.8)
        top.set_axisbelow(True)
        centres = []
        for s, (actions, lanes, block) in zip(acting, blocks, strict=True):
            colour = COLORS.get(s.agent, _MUTED)
            height = _LANE * max(1, max(lanes, default=0) + 1)
            centres.append(block + height / 2)
            withdrawn = [x for x, up in zip(seconds, s.site_announced, strict=True) if not up]
            if withdrawn:
                bottom.broken_barh(
                    _runs(withdrawn), (block, height), color=colour, alpha=0.15, lw=0
                )
            if not actions:
                bottom.text(0, block + height / 2, "no actions", va="center", color=_MUTED)
            for a, lane in zip(actions, lanes, strict=True):
                row = block + _LANE * (lane + 0.7)
                x0, x1 = a.begin - onset, (a.end if a.end is not None else first.end - 1) - onset
                bottom.plot([x0, x1], [row, row], color=colour, lw=1.5, zorder=2)
                if x1 - x0 >= _POINT_TICKS:
                    bottom.plot(x0, row, marker="|", ms=6, mew=1.5, color=colour, zorder=3)
                if a.end is not None:
                    ok = a.status == "succeeded"
                    bottom.plot(
                        x1,
                        row,
                        marker="o" if ok else "X",
                        ms=6,
                        color=colour,
                        mfc=colour if ok else "white",
                        mew=1.4,
                        zorder=3,
                    )
                bottom.annotate(
                    a.what.replace("_", " "),
                    (_label_start(a, first.end - 1, label_ticks) - onset, row),
                    xytext=(0, 5),  # above the end marker's radius
                    textcoords="offset points",
                    va="bottom",
                    color=_INK,
                )
        bottom.set_yticks(centres, [LABELS.get(s.agent, s.agent) for s in acting])
        bottom.set_ylim(strip, 0)
        bottom.tick_params(axis="y", length=0)
        bottom.spines["left"].set_visible(False)
        bottom.set_xlabel("seconds after the fault began")
        handles = [
            *top.get_lines(),
            Line2D([], [], ls="", marker="o", ms=6, color=_MUTED, label="action succeeded"),
            Line2D(
                [],
                [],
                ls="",
                marker="X",
                ms=6,
                color=_MUTED,
                mfc="white",
                mew=1.4,
                label="action failed or refused",
            ),
            Patch(color=_MUTED, alpha=0.15, lw=0, label=f"{first.site} withdrawn"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3)
        paths = _save(fig, out, name)
    return [*paths, _table(out, name, incident_table(series))]


def _runs(xs: Sequence[int]) -> list[tuple[int, int]]:
    """Consecutive integers as ``(start, length)`` spans, for ``broken_barh``."""
    spans: list[tuple[int, int]] = []
    for x in xs:
        if spans and spans[-1][0] + spans[-1][1] == x:
            spans[-1] = (spans[-1][0], spans[-1][1] + 1)
        else:
            spans.append((x, 1))
    return spans


FIX_FAMILIES = ("crash", "exhaustion", "hardware", "site_outage")
"""Families whose fault lasts until an agent fixes it; time to clear is reported on these."""


def agent_summary(done: Sequence[RunResult], agents: Sequence[str]) -> str:
    """Per agent: failures, how fast faults that need a fix were cleared, and its actions.

    Time to clear counts only the runs where every fault was cleared; the
    ``cleared`` column says how many of those runs that was. Actions in a
    benign-surge run are unnecessary by construction: a surge is real users and
    needs no action.
    """
    header = (
        f"{'agent':<13}{'failed':>8}{'cleared':>10}{'mean clear':>12}{'median':>8}"
        f"{'actions':>9}{'failed act':>11}{'surge act':>11}"
    )
    lines = [header, "-" * len(header)]
    for agent in agents:
        mine = [r for r in done if r.agent == agent]
        fix = [r for r in mine if r.family in FIX_FAMILIES]
        times = sorted(r.time_to_clear for r in fix if r.time_to_clear is not None)
        surge = [r for r in mine if r.family == "benign_surge"]
        share = sum(r.legit_failure_share for r in mine) / len(mine)
        mean = f"{sum(times) / len(times):.0f} s" if times else "-"
        median = f"{times[len(times) // 2]} s" if times else "-"
        lines.append(
            f"{agent:<13}{share:>8.2%}{f'{len(times)}/{len(fix)}':>10}{mean:>12}{median:>8}"
            f"{sum(r.actions_issued for r in mine) / len(mine):>9.1f}"
            f"{sum(r.actions_failed for r in mine) / len(mine):>11.2f}"
            f"{sum(r.actions_issued for r in surge) / max(len(surge), 1):>11.2f}"
        )
    lines.append(
        "failed = share of legitimate queries failed; cleared / mean clear / median = runs of "
        f"{', '.join(FIX_FAMILIES)} whose faults were all cleared, and how long that took after "
        "the first fault began; actions and failed act = per run; surge act = actions per "
        "benign-surge run (all unnecessary)"
    )
    return "\n".join(lines)


def paired_time_to_clear(
    done: Sequence[RunResult], candidate: str, baseline: str
) -> PairedDifference | None:
    """Time to clear, ``candidate`` minus ``baseline``, on runs both of them cleared.

    Only runs of :data:`FIX_FAMILIES` where both agents cleared every fault are
    paired, so neither agent's mean leans on scenarios the other never fixed.
    ``None`` if there is no such pair.
    """
    times: dict[str, dict[tuple[str, int], int]] = {candidate: {}, baseline: {}}
    for r in done:
        if r.agent in times and r.family in FIX_FAMILIES and r.time_to_clear is not None:
            times[r.agent][(r.family, r.seed)] = r.time_to_clear
    both = sorted(set(times[candidate]) & set(times[baseline]))
    if not both:
        return None
    return paired_bootstrap([times[candidate][k] for k in both], [times[baseline][k] for k in both])


def draw_baseline(runs: Sequence[ExperimentRun], out: Path) -> list[Path]:
    """SentinelOps minus the tuned rules baseline, per family, and every agent's summary."""
    agents = EXPERIMENTS["baseline"].agents
    done = results(runs, "none")
    differences = compare(done, "sentinel", "rules_tuned")
    with mpl.rc_context(_STYLE):
        fig = Figure(figsize=(6.0, 3.6), layout="constrained")
        ax = fig.subplots()
        _interval_plot(
            ax,
            {"sentinel": list(differences.items())},
            xlabel=_XLABEL,
            better="← SentinelOps fails fewer",
            worse="tuned rules fail fewer →",
        )
        ax.set_title("SentinelOps minus the tuned rules baseline, by family", loc="left", pad=18)
        _significance_legend(fig, [])
        paths = _save(fig, out, "baseline")
    text = (
        "failure_share, normal conditions, rules thresholds tuned on the tuning split\n"
        f"{format_comparison(differences, 'sentinel', 'rules_tuned')}\n\n"
        f"{agent_summary(done, agents)}"
    )
    paired = paired_time_to_clear(done, "sentinel", "rules_tuned")
    if paired is not None:
        text += (
            f"\n\ntime to clear, sentinel minus rules_tuned, on the {paired.n} runs both cleared: "
            f"{paired.mean_difference:+.0f} s [{paired.low:+.0f}, {paired.high:+.0f}]"
            f"{'*' if paired.significant else ''}, "
            f"faster in {paired.better}, slower in {paired.worse}"
        )
    return [*paths, _table(out, "baseline", text)]


FIGURES: Mapping[str, Callable[[Sequence[ExperimentRun], Path], list[Path]]] = {
    "headline": draw_headline,
    "stress": draw_stress,
    "ablations": draw_ablations,
    "presets": draw_presets,
    "baseline": draw_baseline,
}
"""The drawing function of each experiment in :data:`~sentinelops.eval.experiments.EXPERIMENTS`."""
