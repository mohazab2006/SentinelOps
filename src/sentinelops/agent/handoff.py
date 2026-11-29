"""Engineer handoff reports built only from evidence.

When the agent cannot (or may not) finish an incident on its own, for example
because the fix needs a hardware repair, the policy blocked the only good
action, or verification keeps failing, it hands over to a human engineer.

The report contains only facts the agent really gathered: the fault
hypotheses and their probabilities, the probes it ran, the actions it took and
how they ended, the latest verification checks and any actions the policy held
back. Every line can be traced back to something that happened, so the
engineer can trust it and act without re-investigating from scratch. The only
added text is the recommended next step for the most likely fault kind.

The same facts are returned twice: as Markdown for people and as JSON-ready
data for the console, so nothing ever has to parse the Markdown back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from sentinelops.sim.actions import Action, ActionUpdate
from sentinelops.sim.faults import FaultKind
from sentinelops.sim.probes import ProbeResult
from sentinelops.sim.topology import Site, SiteId, Topology
from sentinelops.verify.checklist import CheckResult

MIN_SHOWN_PROBABILITY = 0.01
"""Hypotheses below this probability are left out of the diagnosis table."""

RECOMMENDATIONS: Mapping[str, str] = MappingProxyType(
    {
        FaultKind.CRASH.value: (
            "Restart the DNS process on the affected server; if it crashes again, "
            "collect a core dump."
        ),
        FaultKind.EXHAUSTION.value: "Restart the server and look for the memory leak.",
        FaultKind.HARDWARE.value: "Request a hardware repair; restarts will not help.",
        FaultKind.PATH_LOSS.value: (
            "Contact the upstream network provider; keep the site withdrawn while loss persists."
        ),
        FaultKind.SITE_OUTAGE.value: "Site-level repair (power or network at the site).",
        FaultKind.FLOOD.value: "Keep the rate limit and review traffic samples for attack sources.",
        FaultKind.BENIGN_SURGE.value: (
            "No fix needed: legitimate traffic; add capacity if it keeps happening."
        ),
    }
)
"""Next step for the engineer, by fault kind (read-only)."""

FALLBACK_RECOMMENDATION = "No specific recommendation: investigate manually."
"""Used when the most likely hypothesis is not a fault kind (e.g. ``"healthy"``)."""


@dataclass(frozen=True, slots=True)
class HandoffInput:
    """The evidence for one incident, collected by the agent.

    Attributes:
        site: The affected site.
        opened_tick: Tick the incident was opened.
        tick: Tick the report is written (at least ``opened_tick``).
        reason: Why the agent hands over, e.g. ``"restart failed twice"``.
        hypotheses: Fault kind -> probability, from the diagnosis.
        probes: Probe results gathered during the incident.
        actions: Status updates of the actions taken during the incident.
        checks: The latest verification checks.
        policy_notes: Actions the policy held back, each with the reason
            (e.g. ``"blocked by maintenance hold on lon"``).
    """

    site: SiteId
    opened_tick: int
    tick: int
    reason: str
    hypotheses: Mapping[str, float]
    probes: Sequence[ProbeResult] = ()
    actions: Sequence[ActionUpdate] = ()
    checks: Sequence[CheckResult] = ()
    policy_notes: Sequence[tuple[Action, str]] = ()


@dataclass(frozen=True, slots=True)
class HandoffReport:
    """A finished handoff report.

    Attributes:
        title: e.g. ``"Handoff: Toronto (yyz), likely hardware (87%)"``.
        markdown: The full report for an engineer.
        data: The same facts as JSON-ready values, for the console. It is
            strict JSON: a number that is infinite or NaN becomes ``None``.
    """

    title: str
    markdown: str
    data: Mapping[str, object]


def format_duration(ticks: int) -> str:
    """Format a number of ticks (seconds) as ``mm:ss``, e.g. ``125`` -> ``"02:05"``."""
    minutes, seconds = divmod(ticks, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _percent(probability: float) -> str:
    return f"{round(probability * 100)}%"


def _describe(action: Action) -> str:
    text = f"{action.kind} {action.target}"
    if action.limit_qps is not None:
        text += f" (limit {action.limit_qps:g} qps)"
    if action.weight is not None:
        text += f" (weight {action.weight:g})"
    return text


def _check_state(check: CheckResult) -> str:
    if check.ok is None:
        return "unknown"
    return "ok" if check.ok else "FAILED"


def _value(value: float | None) -> str:
    return "missing" if value is None else f"{value:.4g}"


def _json_number(value: float | None) -> float | None:
    """``value`` for the data, with ``inf`` and ``nan`` as ``None``.

    Strict JSON (the console API, the browser's ``JSON.parse``) has no
    infinity or NaN; the Markdown still shows the real value.
    """
    return value if value is None or math.isfinite(value) else None


def _one_line(text: str) -> str:
    """``text`` with line breaks turned into spaces, so it can't break the layout."""
    return " ".join(text.splitlines())


def _validate(inp: HandoffInput, topology: Topology) -> Site:
    if inp.site not in topology.sites:
        raise ValueError(f"unknown site {inp.site!r}")
    if inp.tick < inp.opened_tick:
        raise ValueError(f"tick {inp.tick} is before the incident opened ({inp.opened_tick})")
    if not inp.hypotheses:
        raise ValueError("hypotheses must not be empty")
    for kind, probability in inp.hypotheses.items():
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"probability of {kind!r} must be in [0, 1], got {probability}")
    return topology.sites[inp.site]


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def handoff_report(inp: HandoffInput, topology: Topology) -> HandoffReport:
    """Write the handoff report for one incident.

    Args:
        inp: The evidence the agent gathered.
        topology: The network (for the site's name).

    Returns:
        Title, Markdown and JSON-ready data. The same input always gives
        identical output.

    Raises:
        ValueError: If the site is unknown, ``tick`` is before
            ``opened_tick``, ``hypotheses`` is empty, or a probability is
            outside ``[0, 1]``.
    """
    site = _validate(inp, topology)
    ranked = sorted(inp.hypotheses.items(), key=lambda item: (-item[1], item[0]))
    top_kind, top_probability = ranked[0]
    shown = [(kind, p) for kind, p in ranked if p >= MIN_SHOWN_PROBABILITY]
    recommendation = RECOMMENDATIONS.get(top_kind, FALLBACK_RECOMMENDATION)
    open_for = inp.tick - inp.opened_tick

    def since_opened(tick: int) -> str:
        # An event from before the incident opened (e.g. a rate limit set earlier) reads t-mm:ss.
        delta = tick - inp.opened_tick
        return f"t+{format_duration(delta)}" if delta >= 0 else f"t-{format_duration(-delta)}"

    title = f"Handoff: {site.name} ({site.id}), likely {top_kind} ({_percent(top_probability)})"
    lines = [
        f"# {title}",
        "",
        "## Summary",
        "",
        f"- Site: {site.name} ({site.id})",
        f"- Open for: {format_duration(open_for)}",
        f"- Reason for handoff: {_one_line(inp.reason)}",
        f"- Most likely fault: {top_kind} ({_percent(top_probability)})",
        "",
        "## Diagnosis",
        "",
    ]
    if shown:
        lines += _table(["Fault", "Probability"], [[k, _percent(p)] for k, p in shown])
    else:
        lines.append(f"No hypothesis reached {_percent(MIN_SHOWN_PROBABILITY)}.")

    lines += ["", "## Probes", ""]
    if inp.probes:
        rows = [
            [p.request.kind, p.request.target, p.outcome, since_opened(p.completed)]
            for p in inp.probes
        ]
        lines += _table(["Probe", "Target", "Outcome", "Finished"], rows)
    else:
        lines.append("No probes were run.")

    lines += ["", "## Actions", ""]
    if inp.actions:
        rows = [[_describe(u.action), u.status, since_opened(u.tick)] for u in inp.actions]
        lines += _table(["Action", "Status", "When"], rows)
    else:
        lines.append("No actions were taken.")

    lines += ["", "## Verification", ""]
    if inp.checks:
        rows = [[c.name, _value(c.value), f"{c.limit:g}", _check_state(c)] for c in inp.checks]
        lines += _table(["Check", "Value", "Limit", "State"], rows)
    else:
        lines.append("No verification checks were run.")

    if inp.policy_notes:
        lines += ["", "## Held back by policy", ""]
        lines += [f"- {_describe(action)}: {_one_line(why)}" for action, why in inp.policy_notes]

    lines += ["", "## Recommended next step", "", recommendation, ""]

    data: dict[str, object] = {
        "title": title,
        "site": site.id,
        "site_name": site.name,
        "opened_tick": inp.opened_tick,
        "tick": inp.tick,
        "open_for_ticks": open_for,
        "reason": inp.reason,
        "top_hypothesis": {"kind": top_kind, "probability": float(top_probability)},
        "hypotheses": [{"kind": k, "probability": float(p)} for k, p in shown],
        "probes": [
            {
                "kind": str(p.request.kind),
                "target": p.request.target,
                "outcome": str(p.outcome),
                "issued_tick": p.issued,
                "completed_tick": p.completed,
            }
            for p in inp.probes
        ],
        "actions": [
            {
                "action_id": u.action_id,
                "kind": str(u.action.kind),
                "target": u.action.target,
                "limit_qps": _json_number(u.action.limit_qps),
                "weight": _json_number(u.action.weight),
                "status": str(u.status),
                "tick": u.tick,
            }
            for u in inp.actions
        ],
        "checks": [
            {
                "name": c.name,
                "value": _json_number(c.value),
                "limit": _json_number(c.limit),
                "ok": c.ok,
            }
            for c in inp.checks
        ],
        "policy_notes": [
            {"kind": str(action.kind), "target": action.target, "reason": why}
            for action, why in inp.policy_notes
        ],
        "recommendation": recommendation,
    }
    return HandoffReport(title=title, markdown="\n".join(lines), data=data)
