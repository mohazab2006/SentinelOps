import { ChartBar, Globe as GlobeIcon, Pulse, WarningCircle } from "@phosphor-icons/react";
import { lazy, Suspense, useEffect, type ReactNode } from "react";

import type { Status } from "./api";
import { ApprovalPanel } from "./components/ApprovalPanel";
import { EventFeed } from "./components/EventFeed";
import { EvaluationView } from "./components/EvaluationView";
import { IncidentPanel } from "./components/IncidentPanel";
import { OperatorPanel } from "./components/OperatorPanel";
import {
  AlertGlow,
  ApprovalCallout,
  HealthyGlow,
  Frame,
  PreparingCard,
  StatusStrip,
  ThreatBanner,
} from "./components/Overlays";
import { label } from "./labels";
import { RunControls } from "./components/RunControls";
import { SitePanel } from "./components/SitePanel";
import { SiteTable } from "./components/SiteTable";
import { Timeline } from "./components/Timeline";
import { SHORTCUTS, useShortcuts } from "./shortcuts";
import { useConsole, type Phase, type View } from "./store";
import { STATUS_COLOR, STATUS_LABEL } from "./status";

// three.js is most of the bundle: load the globe after the panels are on screen.
const Globe = lazy(() => import("./components/Globe").then((m) => ({ default: m.Globe })));

const PHASE_LABEL: Record<Phase, string> = {
  loading: "Connecting",
  idle: "Idle",
  connecting: "Starting run",
  preparing: "Preparing",
  live: "Live",
  finished: "Run finished",
  error: "Error",
};

function Section({
  title,
  count,
  children,
}: {
  title: string;
  count?: number;
  children: ReactNode;
}) {
  return (
    <section className="border-t border-zinc-800/80 px-5 py-4 first:border-t-0">
      <h2 className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-zinc-400">
        {title}
        {count ? (
          <span className="rounded-full bg-sky-400/15 px-1.5 font-mono text-[10px] text-sky-200">
            {count}
          </span>
        ) : null}
      </h2>
      {children}
    </section>
  );
}

const VIEWS: { id: View; name: string; icon: typeof ChartBar }[] = [
  { id: "operations", name: "Operations", icon: GlobeIcon },
  { id: "evaluation", name: "Evaluation", icon: ChartBar },
];

function ViewSwitch() {
  const view = useConsole((s) => s.view);
  const setView = useConsole((s) => s.setView);
  return (
    <nav className="flex rounded-md border border-zinc-800 p-0.5" aria-label="View">
      {VIEWS.map(({ id, name, icon: Icon }) => (
        <button
          key={id}
          type="button"
          onClick={() => setView(id)}
          aria-current={view === id ? "page" : undefined}
          className={
            "inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs transition-colors " +
            (view === id ? "bg-zinc-800 text-zinc-50" : "text-zinc-400 hover:text-zinc-200")
          }
        >
          <Icon size={14} />
          {name}
        </button>
      ))}
    </nav>
  );
}

function TopBar() {
  const phase = useConsole((s) => s.phase);
  const run = useConsole((s) => s.run);
  const tick = useConsole((s) => s.tick);
  const paused = useConsole((s) => s.paused);
  const replaying = useConsole((s) => s.cursor !== null);
  const progress = run ? Math.max(0, (tick + 1) / run.horizon) : 0;
  const status = replaying ? "Replay" : paused && phase === "live" ? "Paused" : PHASE_LABEL[phase];
  return (
    <header className="relative flex items-center justify-between gap-4 border-b border-zinc-800/80 px-5 py-3">
      <div className="flex items-baseline gap-3">
        <h1 className="text-base font-semibold tracking-tight text-zinc-50">SentinelOps</h1>
        <span className="hidden text-xs text-zinc-500 sm:inline">anycast DNS operations</span>
        <ViewSwitch />
      </div>
      <div className="flex items-center gap-4 text-xs">
        {run && (
          <span className="hidden font-mono text-zinc-400 md:inline">
            {label(run.family)} · seed {run.seed} · {label(run.preset)} · tick {Math.max(tick, 0)}/
            {run.horizon}
          </span>
        )}
        <span className="inline-flex items-center gap-1.5 rounded-full border border-zinc-800 px-2.5 py-1 text-zinc-300">
          <Pulse
            size={14}
            className={
              phase === "live" && !paused && !replaying ? "text-emerald-400" : "text-zinc-500"
            }
          />
          {status}
        </span>
      </div>
      <div
        className="absolute inset-x-0 -bottom-px h-px origin-left bg-emerald-400/70 transition-transform duration-300"
        style={{ transform: `scaleX(${progress})` }}
        aria-hidden
      />
    </header>
  );
}

function Legend() {
  const statuses: Status[] = ["ok", "watch", "alert"];
  return (
    <ul className="flex gap-4 text-xs text-zinc-400">
      {statuses.map((status) => (
        <li key={status} className="flex items-center gap-1.5">
          <span className="size-2 rounded-full" style={{ background: STATUS_COLOR[status] }} />
          {STATUS_LABEL[status]}
        </li>
      ))}
    </ul>
  );
}

function GlobeOverlay() {
  const phase = useConsole((s) => s.phase);
  const sites = useConsole((s) => s.sites);
  const result = useConsole((s) => s.result);
  const alerting = Object.values(sites).filter((s) => s.status === "alert").length;
  let headline: string;
  if (phase === "idle" || phase === "loading") headline = "Start a run to stream live telemetry";
  else if (phase === "connecting" || phase === "preparing") headline = "";
  else if (Object.values(sites).every((s) => s.status === "warmup"))
    headline = "Learning each site's normal traffic";
  else if (alerting) headline = `${alerting} site${alerting > 1 ? "s" : ""} alerting`;
  else headline = "All sites within normal range";
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-0 space-y-3 p-5">
      <Timeline />
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="text-base text-zinc-100">{headline}</p>
          {result && (
            <p className="mt-1 font-mono text-sm text-zinc-300">
              legitimate queries failed: {(result.legit_failure_share * 100).toFixed(2)}%
            </p>
          )}
        </div>
        <Legend />
      </div>
    </div>
  );
}

function Shortcuts() {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-xs">
      {SHORTCUTS.map(([keys, action]) => (
        <div key={keys} className="contents">
          <dt>
            <kbd className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[11px] text-zinc-200">
              {keys}
            </kbd>
          </dt>
          <dd className="self-center text-zinc-400">{action}</dd>
        </div>
      ))}
    </dl>
  );
}

function ErrorBanner() {
  const error = useConsole((s) => s.error);
  if (!error) return null;
  return (
    <div
      role="alert"
      className="mx-5 mt-4 flex gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
    >
      <WarningCircle size={16} className="mt-px shrink-0" />
      {error}
    </div>
  );
}

function SkeletonRows() {
  return (
    <div className="space-y-3" aria-hidden>
      {Array.from({ length: 6 }, (_, i) => (
        <div key={i} className="h-8 animate-pulse rounded bg-zinc-900" />
      ))}
    </div>
  );
}

export function App() {
  const load = useConsole((s) => s.load);
  const waiting = useConsole((s) => s.approvals.length);
  const ready = useConsole((s) => s.topology !== null);
  const view = useConsole((s) => s.view);
  useShortcuts();
  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="flex min-h-[100dvh] flex-col lg:h-[100dvh]">
      <TopBar />
      {view === "evaluation" ? (
        <main className="min-h-0 flex-1 overflow-y-auto">
          <EvaluationView />
        </main>
      ) : (
        <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_420px]">
          <div className="relative min-h-[420px] overflow-hidden bg-[radial-gradient(ellipse_at_center,#0c1420_0%,#09090b_68%)]">
            <HealthyGlow />
            {ready && (
              <Suspense fallback={null}>
                <Globe />
              </Suspense>
            )}
            <div className="pointer-events-none absolute left-4 top-4 z-10 flex max-w-[calc(100%-2rem)] flex-col items-start gap-3 lg:max-w-[calc(100%-23rem)]">
              <StatusStrip />
              <ThreatBanner />
              <ApprovalCallout />
            </div>
            <AlertGlow />
            <Frame />
            <PreparingCard />
            <GlobeOverlay />
            <SitePanel />
          </div>
          <aside className="border-t border-zinc-800/80 lg:overflow-y-auto lg:border-t-0 lg:border-l">
            <ErrorBanner />
            <Section title="Run">
              <RunControls />
            </Section>
            <Section title="Operator">
              <OperatorPanel />
            </Section>
            <Section title="Approvals" count={waiting}>
              <ApprovalPanel />
            </Section>
            <Section title="Incidents">
              <IncidentPanel />
            </Section>
            <Section title="Sites">{ready ? <SiteTable /> : <SkeletonRows />}</Section>
            <Section title="Agent activity">
              <EventFeed />
            </Section>
            <Section title="Keyboard">
              <Shortcuts />
            </Section>
          </aside>
        </main>
      )}
    </div>
  );
}
