import { Check, CircleNotch, HandPalm, X } from "@phosphor-icons/react";

import { useConsole } from "../store";
import { THREAT_LABEL, threats } from "../threats";

const CLOSED = new Set(["resolved", "escalated"]);

function Stat({ name, value, tone }: { name: string; value: string; tone?: string }) {
  return (
    <div className="min-w-24">
      <dt className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">{name}</dt>
      <dd className={`mt-0.5 font-mono text-3xl tabular-nums leading-none ${tone ?? "text-zinc-50"}`}>
        {value}
      </dd>
    </div>
  );
}

/** The run at a glance, sized to read from the back of a room. */
export function StatusStrip() {
  const topology = useConsole((s) => s.topology);
  const sites = useConsole((s) => s.sites);
  const incidents = useConsole((s) => s.incidents);
  const approvals = useConsole((s) => s.approvals);
  const run = useConsole((s) => s.run);
  if (!run || !topology) return null;
  const states = Object.values(sites);
  const healthy = states.filter((s) => s.status === "ok").length;
  const alerting = states.filter((s) => s.status === "alert").length;
  const open = incidents.filter((i) => !CLOSED.has(i.phase)).length;
  const warming = states.every((s) => s.status === "warmup");
  return (
    <dl className="pointer-events-auto flex flex-wrap gap-x-7 gap-y-3 rounded-lg border border-zinc-800/80 bg-zinc-950/80 px-4 py-3 backdrop-blur">
      <Stat name="Healthy" value={warming ? "—" : `${healthy}/${topology.sites.length}`} />
      <Stat name="Alerting" value={String(alerting)} tone={alerting ? "text-rose-300" : undefined} />
      <Stat name="Incidents" value={String(open)} tone={open ? "text-amber-200" : undefined} />
      <Stat
        name="Waiting on you"
        value={String(approvals.length)}
        tone={approvals.length ? "text-sky-200" : undefined}
      />
    </dl>
  );
}

const button =
  "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium " +
  "transition-[transform,background-color] duration-200 active:scale-[0.98] " +
  "disabled:cursor-not-allowed disabled:opacity-40";

const Key = ({ children }: { children: string }) => (
  <kbd className="rounded border border-current/30 px-1 font-mono text-[10px] opacity-70">
    {children}
  </kbd>
);

/** The oldest request waiting for the operator, on the globe where everyone sees it. */
export function ApprovalCallout() {
  const approvals = useConsole((s) => s.approvals);
  const answered = useConsole((s) => s.answered);
  const live = useConsole((s) => s.phase === "live" && s.cursor === null);
  const tick = useConsole((s) => s.tick);
  const decide = useConsole((s) => s.decide);
  const request = approvals.find((a) => !answered.includes(a.request_id));
  if (!live || !request) return null;
  const more = approvals.length - 1;
  return (
    <div
      role="alertdialog"
      aria-label="Approval needed"
      className="rise pointer-events-auto max-w-md rounded-lg border border-sky-400/40 bg-zinc-950/90 px-4 py-3 shadow-[0_20px_40px_-15px_rgba(56,189,248,0.25)] backdrop-blur"
    >
      <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-sky-300">
        <HandPalm size={14} weight="fill" />
        Approval needed
        <span className="ml-auto font-mono normal-case tracking-normal text-zinc-500">
          waiting {Math.max(0, tick - request.requested_tick)} s
        </span>
      </p>
      <p className="mt-1.5 text-lg text-zinc-50">
        The agent wants to <span className="font-mono">{request.action}</span>
      </p>
      <p className="mt-0.5 text-sm text-zinc-400">
        {request.reason === "default"
          ? "No rule allows it on its own, so the preset asks you."
          : `Policy: ${request.reason}`}
      </p>
      <div className="mt-3 flex items-center gap-2">
        <button
          type="button"
          onClick={() => decide(request.request_id, true)}
          className={`${button} bg-emerald-400 text-zinc-950 hover:bg-emerald-300`}
        >
          <Check size={14} weight="bold" />
          Approve <Key>A</Key>
        </button>
        <button
          type="button"
          onClick={() => decide(request.request_id, false)}
          className={`${button} border border-zinc-700 text-zinc-200 hover:bg-zinc-800`}
        >
          <X size={14} weight="bold" />
          Reject <Key>R</Key>
        </button>
        {more > 0 && <span className="text-xs text-zinc-400">+{more} more in Approvals</span>}
      </div>
    </div>
  );
}

/**
 * What is really happening, from the simulator's ground truth, which the agent never
 * sees: the audience can check the agent's diagnosis against it.
 */
export function ThreatBanner() {
  const topology = useConsole((s) => s.topology);
  const sites = useConsole((s) => s.sites);
  const active = useConsole((s) => s.active);
  const list = threats(topology, sites, active);
  if (!list.length) return null;
  const name = (id: string) => topology?.sites.find((s) => s.id === id)?.name ?? id;
  // Only legitimate load: amber, not the red of something broken or attacked.
  const benign = list.every((t) => t.kind === "benign_surge");
  const tone = benign
    ? "border-amber-400/40 bg-amber-950/40 text-amber-300"
    : "border-rose-400/40 bg-rose-950/40 text-rose-300";
  return (
    <div className={`rise pointer-events-auto max-w-md rounded-lg border px-4 py-3 backdrop-blur ${tone}`}>
      <p className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-[0.14em]">
        <span className={`breathe size-2 rounded-full ${benign ? "bg-amber-400" : "bg-rose-400"}`} />
        Ground truth · hidden from the agent
      </p>
      <ul className="mt-1.5 space-y-1">
        {list.map((t, i) => (
          <li key={i} className="text-sm text-zinc-100">
            <span className={t.kind === "benign_surge" ? "text-amber-200" : "text-rose-200"}>
              {THREAT_LABEL[t.kind] ?? t.kind}
            </span>{" "}
            {t.source ? `from ${t.source.name} clients` : `on ${name(t.sites[0] ?? t.target)}`}
            {!t.source && t.sites[0] !== t.target && (
              <span className="font-mono text-zinc-400"> ({t.target})</span>
            )}
            {t.source && t.sites.length > 0 && (
              <span className="text-zinc-400"> → {t.sites.map(name).join(", ")}</span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** A red glow at the edges of the map while anything is broken or under attack. */
export function AlertGlow() {
  const hot = useConsole(
    (s) =>
      s.active.some((f) => f.kind !== "benign_surge") ||
      Object.values(s.sites).some((x) => x.status === "alert"),
  );
  return (
    <div
      aria-hidden
      className={`alert-glow pointer-events-none absolute inset-0 transition-opacity duration-700 ${hot ? "opacity-100" : "opacity-0"}`}
    />
  );
}

/** A soft green halo breathing behind the globe while every site is healthy and nothing is wrong. */
export function HealthyGlow() {
  const calm = useConsole((s) => {
    const states = Object.values(s.sites);
    return (
      s.phase === "live" &&
      s.active.length === 0 &&
      states.length > 0 &&
      states.every((x) => x.status === "ok")
    );
  });
  return (
    <div
      aria-hidden
      className={`healthy-glow pointer-events-none absolute inset-0 transition-opacity duration-1000 ${calm ? "opacity-100" : "opacity-0"}`}
    />
  );
}

/** Thin corner brackets framing the map, like a sensor display. */
export function Frame() {
  const corner = "absolute size-5 border-zinc-600/70";
  return (
    <div aria-hidden className="pointer-events-none absolute inset-3">
      <span className={`${corner} left-0 top-0 border-l border-t`} />
      <span className={`${corner} right-0 top-0 border-r border-t`} />
      <span className={`${corner} bottom-0 left-0 border-b border-l`} />
      <span className={`${corner} bottom-0 right-0 border-b border-r`} />
    </div>
  );
}

/** While the server builds the run: what is happening and why it can take a while. */
export function PreparingCard() {
  const phase = useConsole((s) => s.phase);
  const notice = useConsole((s) => s.notice);
  if (phase !== "connecting" && phase !== "preparing") return null;
  return (
    <div className="pointer-events-none absolute inset-0 grid place-items-center p-6">
      <div className="rise flex max-w-sm items-start gap-3 rounded-lg border border-zinc-800 bg-zinc-950/90 px-4 py-3 backdrop-blur">
        <CircleNotch size={20} className="mt-0.5 shrink-0 animate-spin text-zinc-300" />
        <div>
          <p className="text-sm text-zinc-100">
            {phase === "connecting" ? "Starting the simulation" : (notice ?? "Preparing the run")}
          </p>
          {phase === "preparing" && (
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              Only the first SentinelOps run after the server starts waits for this; later
              runs start at once.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
