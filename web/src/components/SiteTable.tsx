import { CaretRight } from "@phosphor-icons/react";
import { Fragment, useState } from "react";

import type { SiteState, Status } from "../api";
import { useConsole } from "../store";
import { SERVER_COLOR, SERVER_LABEL, STATUS_COLOR, STATUS_LABEL } from "../status";

const DASH = "—";

const number = (value: number | null, digits = 0) =>
  value === null ? DASH : value.toLocaleString("en-CA", { maximumFractionDigits: digits });
const percent = (value: number | null) => (value === null ? DASH : `${(value * 100).toFixed(1)}%`);

const RANK: Record<Status, number> = { alert: 0, watch: 1, ok: 2, warmup: 3 };

// Scores sit near 0.45 when healthy; the bar spans 0.35-0.75 so the threshold is visible.
const span = (value: number) => Math.min(1, Math.max(0, (value - 0.35) / 0.4));

function ScoreBar({ state, threshold }: { state: SiteState | undefined; threshold: number }) {
  const score = state?.score ?? null;
  return (
    <div
      className="relative h-1.5 w-16 rounded-full bg-zinc-800"
      title={score === null ? "no score yet" : `score ${score.toFixed(3)}`}
    >
      {score !== null && state && (
        <div
          className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-300"
          style={{ width: `${span(score) * 100}%`, background: STATUS_COLOR[state.status] }}
        />
      )}
      <div
        className="absolute -inset-y-0.5 w-px bg-zinc-400"
        style={{ left: `${span(threshold) * 100}%` }}
        aria-hidden
      />
    </div>
  );
}

/** Live telemetry of every site, worst first; each site opens to list its servers. */
export function SiteTable() {
  const topology = useConsole((s) => s.topology);
  const sites = useConsole((s) => s.sites);
  const servers = useConsole((s) => s.servers);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const toggle = (id: string) =>
    setOpen((was) => {
      const next = new Set(was);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const threshold = useConsole((s) => s.options?.alert_threshold ?? 0.55);
  const selected = useConsole((s) => s.selected);
  const select = useConsole((s) => s.select);
  const holds = useConsole((s) => s.holds);
  // What is held at each site: the whole site ("on hold") or some servers ("lon-1 on hold").
  const held = new Map<string, string>();
  for (const site of new Set(holds.map((h) => h.site))) {
    const here = holds.filter((h) => h.site === site);
    const whole = here.some((h) => h.target === site);
    held.set(site, whole ? "on hold" : `${here.map((h) => h.target).join(", ")} on hold`);
  }
  const rows = [...(topology?.sites ?? [])].sort(
    (a, b) =>
      RANK[sites[a.id]?.status ?? "warmup"] - RANK[sites[b.id]?.status ?? "warmup"] ||
      a.name.localeCompare(b.name),
  );

  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-left text-[11px] uppercase tracking-wider text-zinc-500">
          <th className="pb-2 font-medium">Site</th>
          <th className="pb-2 text-right font-medium">QPS</th>
          <th className="pb-2 text-right font-medium">p95</th>
          <th className="pb-2 text-right font-medium">Fail</th>
          <th className="pb-2 pl-3 font-medium">Score</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-zinc-800/70">
        {rows.map((site) => {
          const state = sites[site.id];
          const status = state?.status;
          const pulsing = status === "alert" || status === "watch";
          const ids = [...site.servers].sort();
          const expanded = open.has(site.id);
          // Servers whose own readings look wrong, named under the site ("ott-1 down").
          const troubled = ids
            .filter((id) => servers[id]?.status === "down" || servers[id]?.status === "busy")
            .map((id) => `${id} ${servers[id].status}`);
          return (
            <Fragment key={site.id}>
            <tr
              tabIndex={0}
              aria-selected={selected === site.id}
              onClick={() => select(selected === site.id ? null : site.id)}
              onKeyDown={(e) => {
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                select(selected === site.id ? null : site.id);
              }}
              className={`cursor-pointer transition-colors hover:bg-zinc-900/70 ${selected === site.id ? "bg-zinc-900" : ""}`}
            >
              <td className="py-2">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      toggle(site.id);
                    }}
                    aria-expanded={expanded}
                    aria-label={`${expanded ? "Hide" : "Show"} ${site.name}'s servers`}
                    className="-ml-1 rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200"
                  >
                    <CaretRight
                      size={11}
                      className={`transition-transform duration-200 ${expanded ? "rotate-90" : ""}`}
                    />
                  </button>
                  <span
                    className={`size-2 shrink-0 rounded-full ${pulsing ? "breathe" : ""}`}
                    style={{ background: status ? STATUS_COLOR[status] : "#3f3f46" }}
                  />
                  <div className="leading-tight">
                    <div className="text-zinc-100">{site.name}</div>
                    <div className="text-[11px] text-zinc-500">
                      {status ? STATUS_LABEL[status] : site.id}
                      {state && !state.announced ? " · withdrawn" : ""}
                      {held.has(site.id) ? ` · ${held.get(site.id)}` : ""}
                      {troubled.length ? ` · ${troubled.join(", ")}` : ""}
                    </div>
                  </div>
                </div>
              </td>
              <td className="py-2 text-right font-mono tabular-nums">
                {number(state?.qps ?? null)}
              </td>
              <td className="py-2 text-right font-mono tabular-nums">
                {state?.p95_latency_ms == null ? DASH : `${number(state.p95_latency_ms, 1)} ms`}
              </td>
              <td className="py-2 text-right font-mono tabular-nums">
                {percent(state?.fail_ratio ?? null)}
              </td>
              <td className="py-2 pl-3">
                <ScoreBar state={state} threshold={threshold} />
              </td>
            </tr>
            {expanded &&
              ids.map((id) => {
                const server = servers[id];
                return (
                  <tr
                    key={id}
                    tabIndex={0}
                    aria-selected={selected === id}
                    onClick={() => select(selected === id ? null : id)}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" && e.key !== " ") return;
                      e.preventDefault();
                      select(selected === id ? null : id);
                    }}
                    className={`cursor-pointer border-t-0 text-xs transition-colors hover:bg-zinc-900/70 ${selected === id ? "bg-zinc-900" : ""}`}
                  >
                    <td className="py-1.5 pl-7">
                      <div className="flex items-center gap-2">
                        <span
                          className="size-1.5 shrink-0 rounded-full"
                          style={{ background: server ? SERVER_COLOR[server.status] : "#3f3f46" }}
                        />
                        <span className="font-mono text-zinc-200">{id}</span>
                        <span className="text-zinc-500">
                          {server ? SERVER_LABEL[server.status] : "no data"}
                        </span>
                      </div>
                    </td>
                    <td className="py-1.5 text-right font-mono tabular-nums text-zinc-400">
                      {number(server?.served_qps ?? null)}
                    </td>
                    <td
                      colSpan={3}
                      className="py-1.5 pl-3 text-right font-mono tabular-nums text-zinc-500"
                    >
                      {server?.cpu == null ? "cpu —" : `cpu ${Math.round(server.cpu * 100)}%`}
                      {server?.mem == null ? " · mem —" : ` · mem ${Math.round(server.mem * 100)}%`}
                    </td>
                  </tr>
                );
              })}
            </Fragment>
          );
        })}
      </tbody>
    </table>
  );
}
