import { ArrowLeft, LockSimple, X } from "@phosphor-icons/react";
import { useMemo, type ReactNode } from "react";

import type { EventRecord, HoldView, IncidentView, SiteInfo, TickFrame } from "../api";
import { label, percent, PHASE_LABEL, PHASE_TONE, TONE_CLASS } from "../labels";
import { useConsole } from "../store";
import { SERVER_COLOR, SERVER_LABEL, STATUS_COLOR, STATUS_LABEL } from "../status";
import { THREAT_LABEL } from "../threats";

const WINDOW = 300; // ticks of history in the sparklines

function Sparkline({
  values,
  title,
  format,
  max: ceiling,
}: {
  values: (number | null)[];
  title: string;
  format: (v: number) => string;
  /** Fixed top of the scale (CPU, memory); otherwise the largest value shown. */
  max?: number;
}) {
  const known = values.filter((v): v is number => v !== null);
  const max = ceiling ?? Math.max(1e-9, ...known);
  const width = 240;
  const height = 36;
  const step = values.length > 1 ? width / (values.length - 1) : 0;
  let path = "";
  values.forEach((v, i) => {
    if (v === null) return;
    const x = i * step;
    const y = height - (Math.min(v, max) / max) * (height - 2) - 1;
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

const fixed = (digits: number) => (v: number) => v.toFixed(digits);
const share = (v: number) => `${(v * 100).toFixed(1)}%`;

function Heading({ children }: { children: ReactNode }) {
  return (
    <h3 className="mt-5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
      {children}
    </h3>
  );
}

function HoldNote({ hold }: { hold: HoldView }) {
  return (
    <p className="mt-3 flex items-center gap-1.5 rounded-md border border-sky-400/30 bg-sky-400/10 px-2 py-1.5 text-xs text-sky-100">
      <LockSimple size={12} weight="fill" className="shrink-0" />
      <span>
        {hold.target === hold.site ? (
          "On hold"
        ) : (
          <>
            <span className="font-mono">{hold.target}</span> on hold
          </>
        )}
        {hold.reason ? `: ${hold.reason}` : ""}.{" "}
        {hold.target === hold.site
          ? "The agent may diagnose but not act."
          : "The agent may not act on that server."}
      </span>
    </p>
  );
}

function Activity({ events }: { events: EventRecord[] }) {
  return events.length ? (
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
  );
}

/** The agent's incident at a site: lifecycle phase, what it believes, and why it did what it did. */
function IncidentSummary({ incident }: { incident: IncidentView }) {
  const select = useConsole((s) => s.select);
  return (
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
      <p className="text-xs text-zinc-400">
        Suspected server:{" "}
        {incident.suspect ? (
          <button
            type="button"
            onClick={() => select(incident.suspect ?? null)}
            className="font-mono text-zinc-100 underline decoration-zinc-600 underline-offset-2 hover:decoration-zinc-300"
          >
            {incident.suspect}
          </button>
        ) : (
          <span className="text-zinc-500">
            {incident.phase === "diagnosing"
              ? "still testing"
              : incident.hypotheses.length
                ? "none (a site-wide cause, or healthy)"
                : "not diagnosed yet"}
          </span>
        )}
      </p>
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
  );
}

/** Every server of a site with what its own readings say; click one for its panel. */
function ServerList({ site }: { site: SiteInfo }) {
  const servers = useConsole((s) => s.servers);
  const select = useConsole((s) => s.select);
  return (
    <ul className="mt-2 divide-y divide-zinc-800/70 rounded-md border border-zinc-800">
      {[...site.servers].sort().map((id) => {
        const state = servers[id];
        return (
          <li key={id}>
            <button
              type="button"
              onClick={() => select(id)}
              className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs transition-colors hover:bg-zinc-900"
            >
              <span
                className="size-2 shrink-0 rounded-full"
                style={{ background: state ? SERVER_COLOR[state.status] : "#3f3f46" }}
              />
              <span className="font-mono text-zinc-100">{id}</span>
              <span className="text-zinc-400">{state ? SERVER_LABEL[state.status] : "no data"}</span>
              <span className="ml-auto font-mono tabular-nums text-zinc-500">
                {state?.served_qps == null ? "—" : `${state.served_qps.toFixed(0)} q/s`}
                {state?.cpu == null ? "" : ` · ${Math.round(state.cpu * 100)}% cpu`}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function Panel({
  title,
  subtitle,
  onBack,
  children,
}: {
  title: string;
  subtitle: ReactNode;
  onBack?: () => void;
  children: ReactNode;
}) {
  const select = useConsole((s) => s.select);
  return (
    <aside
      className="rise pointer-events-auto absolute right-4 top-4 z-10 max-h-[calc(100%-2rem)] w-80 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-950/90 p-4 shadow-[0_20px_40px_-15px_rgba(0,0,0,0.6)] backdrop-blur"
      aria-label={`${title} details`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              className="mb-1 inline-flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-300"
            >
              <ArrowLeft size={11} />
              Site
            </button>
          )}
          <h2 className="text-sm font-semibold text-zinc-50">{title}</h2>
          <p className="mt-0.5 flex items-center gap-1.5 text-xs text-zinc-400">{subtitle}</p>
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
      {children}
    </aside>
  );
}

function Dot({ colour }: { colour: string }) {
  return <span className="size-2 rounded-full" style={{ background: colour }} />;
}

/** One server: its own readings, any fault in effect on it, and what the agent thinks of it. */
function ServerDetails({ id, site, recent }: { id: string; site: SiteInfo; recent: TickFrame[] }) {
  const select = useConsole((s) => s.select);
  const state = useConsole((s) => s.servers[id]);
  const holds = useConsole((s) => s.holds);
  const active = useConsole((s) => s.active);
  const incidents = useConsole((s) => s.incidents);
  const fault = active.find((f) => f.target === id);
  const hold = holds.find((h) => h.target === id) ?? holds.find((h) => h.target === site.id);
  const incident = [...incidents].reverse().find((i) => i.site === site.id);
  const events = recent
    .flatMap((f) => f.events)
    .filter((e) => e.target === id)
    .slice(-8)
    .reverse();
  const pick = (reading: "served_qps" | "cpu" | "mem") =>
    recent.map((f) => f.servers?.[id]?.[reading] ?? null);

  return (
    <Panel
      title={id}
      onBack={() => select(site.id)}
      subtitle={
        <>
          <Dot colour={state ? SERVER_COLOR[state.status] : "#3f3f46"} />
          {state ? SERVER_LABEL[state.status] : "no data"} · server at {site.name}
        </>
      }
    >
      {fault && (
        <p className="mt-3 rounded-md border border-rose-400/30 bg-rose-400/10 px-2 py-1.5 text-xs text-rose-100">
          Fault in effect: {THREAT_LABEL[fault.kind] ?? label(fault.kind)} since tick {fault.onset}.
          <span className="text-rose-200/60"> Ground truth; the agent can't see this.</span>
        </p>
      )}
      {hold && <HoldNote hold={hold} />}
      {state?.status === "busy" && !fault && (
        <p className="mt-3 text-xs text-amber-200/90">
          Near full: it may be carrying traffic its sibling can't serve.
        </p>
      )}

      <div className="mt-4 space-y-3">
        <Sparkline values={pick("served_qps")} title="Queries served/s" format={fixed(0)} />
        <Sparkline values={pick("cpu")} title="CPU" format={share} max={1} />
        <Sparkline values={pick("mem")} title="Memory" format={share} max={1} />
      </div>

      <Heading>Agent's view</Heading>
      {!incident ? (
        <p className="mt-2 text-xs text-zinc-500">No incident at {site.name} at this tick.</p>
      ) : incident.suspect === id ? (
        <p className="mt-2 text-xs text-zinc-200">
          Incident #{incident.id} at {site.name} blames this server:{" "}
          {incident.hypotheses[0]
            ? `${label(incident.hypotheses[0].kind)} (${percent(incident.hypotheses[0].probability)})`
            : "diagnosing"}
          . {PHASE_LABEL[incident.phase] ?? incident.phase}.
        </p>
      ) : (
        <p className="mt-2 text-xs text-zinc-400">
          Incident #{incident.id} at {site.name}{" "}
          {incident.suspect ? (
            <>
              blames{" "}
              <button
                type="button"
                onClick={() => select(incident.suspect ?? null)}
                className="font-mono text-zinc-100 underline decoration-zinc-600 underline-offset-2"
              >
                {incident.suspect}
              </button>
              , not this server.
            </>
          ) : (
            "doesn't name a server (a site-wide cause, healthy, or not diagnosed yet)."
          )}
        </p>
      )}

      <Heading>Probes and actions on {id}</Heading>
      <Activity events={events} />
    </Panel>
  );
}

/** One site: its readings, its servers, the agent's incident there and its probes and actions. */
function SiteDetails({ site, recent }: { site: SiteInfo; recent: TickFrame[] }) {
  const state = useConsole((s) => s.sites[site.id]);
  const incidents = useConsole((s) => s.incidents);
  const holds = useConsole((s) => s.holds);
  const own = (target: unknown) =>
    typeof target === "string" && (target === site.id || target.startsWith(`${site.id}-`));
  const events = recent
    .flatMap((f) => f.events)
    .filter((e) => own(e.target))
    .slice(-8)
    .reverse();
  const incident = [...incidents].reverse().find((i) => i.site === site.id);
  const pick = (reading: "qps" | "p95_latency_ms" | "fail_ratio") =>
    recent.map((f) => f.sites[site.id]?.[reading] ?? null);

  return (
    <Panel
      title={site.name}
      subtitle={
        <>
          <Dot colour={state ? STATUS_COLOR[state.status] : "#3f3f46"} />
          {state ? STATUS_LABEL[state.status] : "no data"}
          {state && !state.announced ? " · withdrawn" : ""}
          {state && state.announced && state.weight < 1 ? ` · ${percent(state.weight)} traffic` : ""}
        </>
      }
    >
      {holds
        .filter((h) => h.site === site.id)
        .map((h) => (
          <HoldNote key={h.target} hold={h} />
        ))}

      <div className="mt-4 space-y-3">
        <Sparkline values={pick("qps")} title="Queries/s" format={fixed(0)} />
        <Sparkline values={pick("p95_latency_ms")} title="p95 latency" format={(v) => `${v.toFixed(1)} ms`} />
        <Sparkline values={pick("fail_ratio")} title="Failed replies" format={share} />
      </div>

      <Heading>Servers</Heading>
      <ServerList site={site} />

      <Heading>Agent's view</Heading>
      {incident ? (
        <IncidentSummary incident={incident} />
      ) : (
        <p className="mt-2 text-xs text-zinc-500">No incident on this site at this tick.</p>
      )}

      <Heading>Probes and actions</Heading>
      <Activity events={events} />
    </Panel>
  );
}

/**
 * The detail panel of the selected site or server, at the shown tick: readings over the
 * last few minutes, what the agent believes and did there, and the probes and actions
 * that touched it. Follows the replay slider like every other panel.
 */
export function SitePanel() {
  const selected = useConsole((s) => s.selected);
  const topology = useConsole((s) => s.topology);
  const frames = useConsole((s) => s.frames);
  const cursor = useConsole((s) => s.cursor);
  const index = cursor ?? frames.length - 1;
  const recent = useMemo(
    () => frames.slice(Math.max(0, index - WINDOW + 1), index + 1),
    [frames, index],
  );
  if (!selected || !topology) return null;
  const site = topology.sites.find((s) => s.id === selected);
  if (site) return <SiteDetails site={site} recent={recent} />;
  const host = topology.sites.find((s) => s.servers.includes(selected));
  if (host) return <ServerDetails id={selected} site={host} recent={recent} />;
  return null;
}
