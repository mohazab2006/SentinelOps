import { CaretRight, DownloadSimple, UserSwitch } from "@phosphor-icons/react";

import type { Handoff, IncidentView } from "../api";
import { label, percent, PHASE_LABEL, PHASE_TONE, TONE_CLASS, type Tone } from "../labels";
import { useConsole } from "../store";

function download(handoff: Handoff, incident: IncidentView) {
  const blob = new Blob([handoff.markdown], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `handoff-${incident.site}-${incident.id}.md`;
  link.click();
  URL.revokeObjectURL(url);
}

function HandoffBox({ incident }: { incident: IncidentView }) {
  const handoff = incident.handoff;
  if (!handoff) return null;
  return (
    <div className="mt-2 rounded-md border border-rose-400/25 bg-rose-400/5 px-3 py-2.5">
      <p className="flex items-center gap-1.5 text-xs font-medium text-rose-200">
        <UserSwitch size={14} />
        Handed to an engineer
      </p>
      <p className="mt-1 text-xs text-zinc-400">Why: {handoff.reason}</p>
      <p className="mt-1 text-xs text-zinc-200">Next step: {handoff.recommendation}</p>
      <button
        type="button"
        onClick={() => download(handoff, incident)}
        className={
          "mt-2 inline-flex items-center gap-1.5 rounded-md border border-zinc-700 px-2.5 py-1 " +
          "text-xs text-zinc-200 transition-[transform,background-color] duration-200 " +
          "hover:bg-zinc-800 active:scale-[0.98]"
        }
      >
        <DownloadSimple size={14} />
        Handoff report (.md)
      </button>
    </div>
  );
}

// The incident's lifecycle in six steps; each step covers one or more agent phases.
const STEPS: { name: string; phases: string[] }[] = [
  { name: "Detect", phases: ["detected"] },
  { name: "Diagnose", phases: ["diagnosing"] },
  { name: "Plan", phases: ["planning", "awaiting_approval"] },
  { name: "Act", phases: ["executing"] },
  { name: "Verify", phases: ["verifying", "restoring"] },
  { name: "Close", phases: ["resolved", "escalated"] },
];

const BAR: Record<Tone, string> = {
  active: "bg-amber-300",
  waiting: "bg-sky-300",
  done: "bg-emerald-300",
  handed: "bg-rose-300",
};

/** Where the incident is in its lifecycle: done steps grey, the current one in its tone. */
function Steps({ phase }: { phase: string }) {
  const at = STEPS.findIndex((s) => s.phases.includes(phase));
  const tone = PHASE_TONE[phase] ?? "active";
  return (
    <ol className="mt-2.5 grid grid-cols-6 gap-1" aria-label={`Step ${at + 1} of ${STEPS.length}`}>
      {STEPS.map((step, i) => (
        <li key={step.name} aria-current={i === at ? "step" : undefined}>
          <div
            className={`h-1 rounded-full transition-colors duration-300 ${
              i < at ? "bg-zinc-500" : i === at ? BAR[tone] : "bg-zinc-800"
            }`}
          />
          <span
            className={`mt-1 block text-[10px] ${i === at ? "text-zinc-100" : "text-zinc-500"}`}
          >
            {step.name}
          </span>
        </li>
      ))}
    </ol>
  );
}

function Incident({ incident, siteName }: { incident: IncidentView; siteName: string }) {
  const tone = PHASE_TONE[incident.phase] ?? "active";
  const top = incident.hypotheses[0];
  return (
    <li className="rise py-3 first:pt-0 last:pb-0">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-sm text-zinc-100">
            {siteName}
            <span className="ml-1.5 font-mono text-xs text-zinc-500">{incident.site}</span>
          </p>
          <p className="mt-0.5 text-xs text-zinc-400">
            {top && incident.phase === "diagnosing"
              ? `testing: ${incident.hypotheses
                  .slice(0, 2)
                  .map((h) => `${label(h.kind)} ${percent(h.probability)}`)
                  .join(" vs ")}`
              : top
                ? `likely ${label(top.kind)}${incident.suspect ? ` on ${incident.suspect}` : ""} (${percent(top.probability)})`
                : "not diagnosed yet"}
            {incident.action && <span className="text-zinc-300"> · {incident.action}</span>}
          </p>
        </div>
        <span
          className={`shrink-0 rounded-full border px-2 py-0.5 text-[11px] ${TONE_CLASS[tone]}`}
        >
          {PHASE_LABEL[incident.phase] ?? label(incident.phase)}
        </span>
      </div>
      <Steps phase={incident.phase} />
      <HandoffBox incident={incident} />
      <details className="group mt-2">
        <summary className="flex cursor-pointer list-none items-center gap-1 text-xs text-zinc-500 hover:text-zinc-300">
          <CaretRight size={12} className="transition-transform group-open:rotate-90" />
          Timeline ({incident.history.length} steps, opened at {incident.opened})
        </summary>
        <ol className="mt-2 space-y-1 border-l border-zinc-800 pl-3 font-mono text-xs">
          {incident.history.map((step, i) => (
            <li key={i} className="flex gap-3">
              <span className="w-12 shrink-0 text-right tabular-nums text-zinc-500">
                {step.tick}
              </span>
              <span className="text-zinc-300">{step.reason}</span>
            </li>
          ))}
        </ol>
      </details>
    </li>
  );
}

/** Every incident the agent opened, newest first: phase, diagnosis, timeline and handoff. */
export function IncidentPanel() {
  const incidents = useConsole((s) => s.incidents);
  const topology = useConsole((s) => s.topology);
  const agent = useConsole((s) => s.run?.agent);
  if (!incidents.length) {
    return (
      <p className="text-xs leading-relaxed text-zinc-500">
        {agent && agent !== "sentinel"
          ? "Only the SentinelOps agent tracks incidents; pick it to see its reasoning here."
          : "When a site keeps alerting, the agent opens an incident and shows each step here."}
      </p>
    );
  }
  const names = Object.fromEntries((topology?.sites ?? []).map((s) => [s.id, s.name]));
  return (
    <ol className="divide-y divide-zinc-800/80">
      {[...incidents].reverse().map((incident) => (
        <Incident
          key={incident.id}
          incident={incident}
          siteName={names[incident.site] ?? incident.site}
        />
      ))}
    </ol>
  );
}
