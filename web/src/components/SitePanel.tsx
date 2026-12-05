import { LockSimple, X } from "@phosphor-icons/react";
import { useMemo } from "react";

import type { EventRecord, TickFrame } from "../api";
import { label, percent, PHASE_LABEL, PHASE_TONE, TONE_CLASS } from "../labels";
import { useConsole } from "../store";
import { STATUS_COLOR, STATUS_LABEL } from "../status";

const WINDOW = 300; // ticks of history in the sparklines

type Reading = "qps" | "p95_latency_ms" | "fail_ratio";

function Sparkline({
  frames,
  site,
  reading,
  title,
  format,
}: {
  frames: TickFrame[];
  site: string;
  reading: Reading;
  title: string;
  format: (v: number) => string;
}) {
  const values = frames.map((f) => f.sites[site]?.[reading] ?? null);
  const known = values.filter((v): v is number => v !== null);
  const max = Math.max(1e-9, ...known);
  const width = 240;
  const height = 36;
  const step = values.length > 1 ? width / (values.length - 1) : 0;
  let path = "";
  values.forEach((v, i) => {
    if (v === null) return;
    const x = i * step;
    const y = height - (v / max) * (height - 2) - 1;
    path += `${path && values[i - 1] !== null ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const latest = known.at(-1);
  return (
    <div>
      <div className="flex items-baseline justify-between text-[11px]">
        <span className="uppercase tracking-wider text-zinc-500">{title}</span>
        <span className="font-mono tabular-nums text-zinc-200">
          {latest === undefined ? "—" : format(latest)}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="mt-1 h-9 w-full"
        preserveAspectRatio="none"
        aria-hidden
      >
        <path
          d={path}
          fill="none"
          stroke="#a1a1aa"
          strokeWidth={1.5}
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}

function describe(event: EventRecord): string {
  if (event.event === "action") return `${event.kind} ${event.target}: ${event.status}`;
  if (event.event === "probe_started") return `probe ${event.kind} on ${event.target}`;
  if (event.event === "probe_result") return `${event.kind} on ${event.target}: ${event.outcome}`;
  return event.event;
}

/**
 * Everything about one site at the shown tick: readings over the last few minutes,
 * the agent's incident there (what it believes, what it did and why), and the site's
 * own probes and actions. Follows the replay slider like every other panel.
 */
export function SitePanel() {
  const selected = useConsole((s) => s.selected);
  const select = useConsole((s) => s.select);
  const topology = useConsole((s) => s.topology);
  const frames = useConsole((s) => s.frames);
  const cursor = useConsole((s) => s.cursor);
  const state = useConsole((s) => (selected ? s.sites[selected] : undefined));
  const incidents = useConsole((s) => s.incidents);
  const holds = useConsole((s) => s.holds);
  const index = cursor ?? frames.length - 1;
  const recent = useMemo(
    () => frames.slice(Math.max(0, index - WINDOW + 1), index + 1),
    [frames, index],
  );
  if (!selected) return null;
  const site = topology?.sites.find((s) => s.id === selected);
  const own = (target: unknown) =>
    typeof target === "string" && (target === selected || target.startsWith(`${selected}-`));
  const events = recent
    .flatMap((f) => f.events)
    .filter((e) => own(e.target))
    .slice(-8)
    .reverse();
  const incident = [...incidents].reverse().find((i) => i.site === selected);

  return (
    <aside
      className="rise pointer-events-auto absolute right-4 top-4 z-10 max-h-[calc(100%-2rem)] w-80 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-950/90 p-4 shadow-[0_20px_40px_-15px_rgba(0,0,0,0.6)] backdrop-blur"
      aria-label={`${site?.name ?? selected} details`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-zinc-50">{site?.name ?? selected}</h2>
          <p className="mt-0.5 flex items-center gap-1.5 text-xs text-zinc-400">
            <span
              className="size-2 rounded-full"
              style={{ background: state ? STATUS_COLOR[state.status] : "#3f3f46" }}
            />
            {state ? STATUS_LABEL[state.status] : "no data"}
            {state && !state.announced ? " · withdrawn" : ""}
            {state && state.announced && state.weight < 1
              ? ` · ${percent(state.weight)} traffic`
              : ""}
          </p>
        </div>
        <button
          type="button"
          onClick={() => select(null)}
          className="rounded p-1 text-zinc-400 hover:bg-zinc-800"
          aria-label="Close"
        >
          <X size={14} />
        </button>
      </div>

      {holds
        .filter((h) => h.site === selected)
        .map((h) => (
          <p
            key={h.target}
            className="mt-3 flex items-center gap-1.5 rounded-md border border-sky-400/30 bg-sky-400/10 px-2 py-1.5 text-xs text-sky-100"
          >
            <LockSimple size={12} weight="fill" className="shrink-0" />
            <span>
              {h.target === h.site ? (
                "On hold"
              ) : (
                <>
                  <span className="font-mono">{h.target}</span> on hold
                </>
              )}
              {h.reason ? `: ${h.reason}` : ""}.{" "}
              {h.target === h.site
                ? "The agent may diagnose but not act."
                : "The agent may not act on that server."}
            </span>
          </p>
        ))}

      <div className="mt-4 space-y-3">
        <Sparkline
          frames={recent}
          site={selected}
          reading="qps"
          title="Queries/s"
          format={(v) => v.toFixed(0)}
        />
        <Sparkline
          frames={recent}
          site={selected}
          reading="p95_latency_ms"
          title="p95 latency"
          format={(v) => `${v.toFixed(1)} ms`}
        />
        <Sparkline
          frames={recent}
          site={selected}
          reading="fail_ratio"
          title="Failed replies"
          format={(v) => `${(v * 100).toFixed(1)}%`}
        />
      </div>

      <h3 className="mt-5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
        Agent's view
      </h3>
      {incident ? (
        <div className="mt-2 space-y-2.5">
          <div className="flex items-center gap-2 text-xs">
            <span
              className={`rounded-full border px-2 py-0.5 ${TONE_CLASS[PHASE_TONE[incident.phase] ?? "active"]}`}
            >
              {PHASE_LABEL[incident.phase] ?? incident.phase}
            </span>
            <span className="font-mono text-zinc-500">
              incident #{incident.id}, opened {incident.opened}
            </span>
          </div>
          {incident.hypotheses.slice(0, 3).map((h) => (
            <div key={h.kind} className="text-xs">
              <div className="flex justify-between text-zinc-300">
                <span>{label(h.kind)}</span>
                <span className="font-mono tabular-nums">{percent(h.probability)}</span>
              </div>
              <div className="mt-1 h-1 rounded-full bg-zinc-800">
                <div
                  className="h-1 rounded-full bg-amber-300/80"
                  style={{ width: percent(h.probability) }}
                />
              </div>
            </div>
          ))}
          <ol className="space-y-1 border-l border-zinc-800 pl-3 text-xs">
            {incident.history.slice(-5).map((step, i) => (
              <li key={i} className="text-zinc-300">
                <span className="mr-2 font-mono text-zinc-500">{step.tick}</span>
                {step.reason}
              </li>
            ))}
          </ol>
        </div>
      ) : (
        <p className="mt-2 text-xs text-zinc-500">No incident on this site at this tick.</p>
      )}

      <h3 className="mt-5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
        Probes and actions
      </h3>
      {events.length ? (
        <ol className="mt-2 space-y-1 font-mono text-xs">
          {events.map((e, i) => (
            <li key={i} className="flex gap-2">
              <span className="w-10 shrink-0 text-right text-zinc-500">{e.tick}</span>
              <span className="text-zinc-300">{describe(e)}</span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="mt-2 text-xs text-zinc-500">Nothing in the last {WINDOW} ticks.</p>
      )}
    </aside>
  );
}
