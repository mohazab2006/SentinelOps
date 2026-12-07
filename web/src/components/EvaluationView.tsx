import { ChartLine, CircleNotch } from "@phosphor-icons/react";
import { useEffect, useState } from "react";

import { fetchJson, type Evaluation, type EvaluationRow, type IncidentSeries } from "../api";
import { label } from "../labels";
import { useConsole } from "../store";

// Agent colours, matching the report's figures (validated palette, CVD-safe with labels).
const AGENT_COLOR: Record<string, string> = {
  noop: "#a1a1aa",
  rules: "#f47230",
  sentinel: "#257de0",
};

const pp = (share: number) => `${share >= 0 ? "+" : ""}${(share * 100).toFixed(2)}`;
const pct = (share: number | null) => (share === null ? "—" : `${(share * 100).toFixed(2)}%`);

/** Seconds (one tick each) from the fault's onset until it was cleared or ended. */
const clearedAfter = (recovered: number | null, onset: number | undefined, end: number) => {
  if (onset === undefined) return recovered === null ? "not in window" : `tick ${recovered}`;
  return recovered === null ? `not within ${end - onset} s` : `${recovered - onset} s`;
};

function Card({
  title,
  note,
  children,
}: {
  title: string;
  note?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-lg border border-zinc-800/80 bg-zinc-950/60 p-5">
      <h2 className="text-sm font-semibold text-zinc-100">{title}</h2>
      {note && <p className="mt-1 max-w-[70ch] text-xs leading-relaxed text-zinc-500">{note}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

/** Failure rate per tick of each agent on the same incident window. */
function CompareChart({ series }: { series: IncidentSeries[] }) {
  const width = 720;
  const height = 220;
  const pad = { left: 44, right: 12, top: 10, bottom: 24 };
  const first = series[0];
  const max = Math.max(0.01, ...series.flatMap((s) => s.failure_rate.map((v) => v ?? 0)));
  const x = (tick: number) =>
    pad.left +
    ((tick - first.start) / Math.max(1, first.end - 1 - first.start)) *
      (width - pad.left - pad.right);
  const y = (v: number) => pad.top + (1 - v / max) * (height - pad.top - pad.bottom);
  const ticks = [0, max / 2, max];
  const onset = first.markers.find((m) => m.kind === "fault_started");
  return (
    <figure>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label="Failure rate per tick, by agent"
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.left} x2={width - pad.right} y1={y(t)} y2={y(t)} stroke="#27272a" />
            <text
              x={pad.left - 6}
              y={y(t) + 3}
              textAnchor="end"
              className="fill-zinc-500 text-[10px]"
            >
              {(t * 100).toFixed(0)}%
            </text>
          </g>
        ))}
        {onset && (
          <g>
            <line
              x1={x(onset.tick)}
              x2={x(onset.tick)}
              y1={pad.top}
              y2={height - pad.bottom}
              stroke="#fb7185"
              strokeDasharray="3 3"
            />
            <text x={x(onset.tick) + 4} y={pad.top + 10} className="fill-rose-300 text-[10px]">
              {onset.label}
            </text>
          </g>
        )}
        {series.map((s) => (
          <polyline
            key={s.agent}
            fill="none"
            stroke={AGENT_COLOR[s.agent] ?? "#e4e4e7"}
            strokeWidth={2}
            strokeDasharray={s.agent === "rules" ? "6 3" : undefined}
            strokeLinejoin="round"
            points={s.ticks
              .map((t, i) => `${x(t).toFixed(1)},${y(s.failure_rate[i] ?? 0).toFixed(1)}`)
              .join(" ")}
          />
        ))}
        <text x={pad.left} y={height - 6} className="fill-zinc-500 text-[10px]">
          tick {first.start}
        </text>
        <text
          x={width - pad.right}
          y={height - 6}
          textAnchor="end"
          className="fill-zinc-500 text-[10px]"
        >
          tick {first.end - 1}
        </text>
      </svg>
      <table className="mt-3 w-full text-xs">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wider text-zinc-500">
            <th className="pb-1.5 font-medium">Agent</th>
            <th className="pb-1.5 text-right font-medium">Before</th>
            <th className="pb-1.5 text-right font-medium">During</th>
            <th className="pb-1.5 text-right font-medium">After</th>
            <th
              className="pb-1.5 text-right font-medium"
              title="Seconds from the fault's start until it was cleared or ended"
            >
              Cleared after
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-800/70 font-mono tabular-nums">
          {series.map((s) => (
            <tr key={s.agent}>
              <td className="py-1.5 font-sans text-zinc-200">
                <svg className="mr-2 inline-block align-middle" width="16" height="2" aria-hidden>
                  <line
                    x1="0"
                    x2="16"
                    y1="1"
                    y2="1"
                    stroke={AGENT_COLOR[s.agent]}
                    strokeWidth="2"
                    strokeDasharray={s.agent === "rules" ? "6 3" : undefined}
                  />
                </svg>
                {label(s.agent)}
              </td>
              <td className="py-1.5 text-right">{pct(s.phases.before)}</td>
              <td className="py-1.5 text-right">{pct(s.phases.during)}</td>
              <td className="py-1.5 text-right">{pct(s.phases.after)}</td>
              <td className="py-1.5 text-right">{clearedAfter(s.recovered, onset?.tick, s.end)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

/** Paired differences with 95% intervals: left of zero means SentinelOps failed fewer queries. */
function IntervalRows({ rows }: { rows: EvaluationRow[] }) {
  const reach = Math.max(0.001, ...rows.flatMap((r) => [Math.abs(r.low), Math.abs(r.high)]));
  const at = (v: number) => `${50 + (v / reach) * 45}%`;
  return (
    <ul className="space-y-2">
      {rows.map((r) => {
        const significant = r.high < 0 || r.low > 0;
        return (
          <li key={r.label} className="grid grid-cols-[8rem_1fr_13rem] items-center gap-3 text-xs">
            <span className={r.label === "all" ? "font-semibold text-zinc-100" : "text-zinc-300"}>
              {r.label === "all" ? "all families" : label(r.label)}
            </span>
            <div className="relative h-4">
              <div className="absolute inset-y-0 left-1/2 w-px bg-zinc-600" aria-hidden />
              <div
                className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full bg-zinc-400"
                style={{ left: at(r.low), width: `calc(${at(r.high)} - ${at(r.low)})` }}
              />
              <div
                className={`absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 ${
                  significant ? "border-sky-400 bg-sky-400" : "border-sky-400 bg-zinc-950"
                }`}
                style={{ left: at(r.difference) }}
              />
            </div>
            <span className="text-right font-mono tabular-nums text-zinc-300">
              {pp(r.difference)} pp [{pp(r.low)}, {pp(r.high)}]
            </span>
          </li>
        );
      })}
    </ul>
  );
}

function ThisIncident() {
  const run = useConsole((s) => s.run);
  const options = useConsole((s) => s.options);
  const families = options?.families ?? [];
  const [state, setState] = useState<{
    key: string;
    series?: IncidentSeries[];
    error?: string;
  } | null>(null);
  const key = run ? `${run.family}:${run.seed}` : "";
  const comparable = run !== null && run.family !== "calm" && families.includes(run.family);

  const load = () => {
    if (!run) return;
    setState({ key });
    fetchJson<IncidentSeries[]>(`/api/compare?family=${run.family}&seed=${run.seed}`)
      .then((series) => setState({ key, series }))
      .catch((error: unknown) => setState({ key, error: String(error) }));
  };

  const current = state?.key === key ? state : null;
  return (
    <Card
      title="This incident, three ways"
      note="The same scenario replayed with no agent, the rule baseline and SentinelOps. Ground truth: the share of legitimate queries that failed each tick, which no agent sees while it runs."
    >
      {!comparable ? (
        <p className="text-xs text-zinc-500">
          Start a run from a scenario family (not a calm run) to compare agents on its incident.
        </p>
      ) : current?.series ? (
        <CompareChart series={current.series} />
      ) : current?.error ? (
        <p className="text-xs text-rose-300">{current.error}</p>
      ) : current ? (
        <p className="flex items-center gap-2 text-xs text-zinc-400">
          <CircleNotch size={14} className="animate-spin" /> Replaying {label(run.family)} seed{" "}
          {run.seed} three times…
        </p>
      ) : (
        <button
          type="button"
          onClick={load}
          className="inline-flex items-center gap-2 rounded-md bg-zinc-800 px-3 py-1.5 text-sm text-zinc-100 transition-colors hover:bg-zinc-700 active:scale-[0.98]"
        >
          <ChartLine size={16} />
          Compare {label(run.family)} seed {run.seed}
        </button>
      )}
    </Card>
  );
}

/** Results of the experiments behind the report, plus this run's incident compared across agents. */
export function EvaluationView() {
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetchJson<Evaluation>("/api/evaluation").then(setEvaluation, (e: unknown) =>
      setError(String(e)),
    );
  }, []);

  return (
    <div className="mx-auto grid max-w-5xl gap-5 p-5 lg:p-8">
      <ThisIncident />
      {error && <p className="text-xs text-rose-300">{error}</p>}
      {!evaluation && !error && (
        <div className="h-40 animate-pulse rounded-lg bg-zinc-900" aria-hidden />
      )}
      {evaluation && evaluation.sections.length === 0 && (
        <Card title="Experiments" note="No saved experiment runs were found.">
          <p className="text-xs text-zinc-400">
            Run{" "}
            <code className="rounded bg-zinc-900 px-1 font-mono">
              uv run sentinelops experiment --all
            </code>
            , then restart{" "}
            <code className="rounded bg-zinc-900 px-1 font-mono">sentinelops serve</code>.
          </p>
        </Card>
      )}
      {evaluation?.sections.map((section) => (
        <Card
          key={section.name}
          title={section.title}
          note={
            section.name === "ablations"
              ? "SentinelOps minus each ablation, in percentage points of legitimate queries failed. Filled: the 95% interval excludes 0."
              : "SentinelOps minus the rule baseline, in percentage points of legitimate queries failed, paired by scenario. Left of the line: SentinelOps failed fewer. Filled: the 95% interval excludes 0."
          }
        >
          <IntervalRows rows={section.rows} />
        </Card>
      ))}
      {evaluation && evaluation.presets.length > 0 && (
        <Card
          title="Autonomy presets"
          note="Mean share of legitimate queries failed and approval requests per run, with a 120 s operator."
        >
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wider text-zinc-500">
                <th className="pb-1.5 font-medium">Preset</th>
                <th className="pb-1.5 font-medium">Agent</th>
                <th className="pb-1.5 text-right font-medium">Failed</th>
                <th className="pb-1.5 text-right font-medium">Approvals / run</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {evaluation.presets.map((p) => (
                <tr key={`${p.preset}-${p.agent}`}>
                  <td className="py-1.5 text-zinc-300">{label(p.preset)}</td>
                  <td className="py-1.5 text-zinc-300">{label(p.agent)}</td>
                  <td className="py-1.5 text-right font-mono tabular-nums">
                    {pct(p.failure_share)}
                  </td>
                  <td className="py-1.5 text-right font-mono tabular-nums">
                    {p.approvals.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      {evaluation && evaluation.sections.length > 0 && (
        <p className="text-[11px] text-zinc-500">Source: {evaluation.source}</p>
      )}
    </div>
  );
}
