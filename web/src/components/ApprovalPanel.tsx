import { Check, X } from "@phosphor-icons/react";

import { label, PRESET_DESCRIPTION } from "../labels";
import { useConsole } from "../store";

const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

const button =
  "inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium " +
  "transition-[transform,background-color] duration-200 active:scale-[0.98] " +
  "disabled:cursor-not-allowed disabled:opacity-40";

/** Actions the policy holds for the operator, with Approve and Reject. */
export function ApprovalPanel() {
  const approvals = useConsole((s) => s.approvals);
  const answered = useConsole((s) => s.answered);
  const tick = useConsole((s) => s.tick);
  const run = useConsole((s) => s.run);
  const decide = useConsole((s) => s.decide);
  // Answers only reach a live run that is being followed, not a replay or a finished run.
  const open = useConsole((s) => s.phase === "live" && s.cursor === null);

  if (!approvals.length) {
    return (
      <p className="text-xs leading-relaxed text-zinc-500">
        {run
          ? `Nothing is waiting for you. ${capitalize(label(run.preset))}: ${PRESET_DESCRIPTION[run.preset] ?? ""}`
          : "Actions the policy holds for a person appear here, with Approve and Reject."}
      </p>
    );
  }
  return (
    <ul className="space-y-2" aria-live="polite">
      {approvals.map((request) => {
        const done = answered.includes(request.request_id);
        return (
          <li
            key={request.request_id}
            className="rise rounded-md border border-sky-400/25 bg-sky-400/5 px-3 py-2.5"
          >
            <div className="flex items-baseline justify-between gap-3">
              <span className="font-mono text-sm text-zinc-100">{request.action}</span>
              <span className="shrink-0 font-mono text-[11px] tabular-nums text-zinc-500">
                waiting {Math.max(0, tick - request.requested_tick)} s
              </span>
            </div>
            {request.reason && (
              <p className="mt-0.5 text-xs text-zinc-400">
                {request.reason === "default"
                  ? "No rule allows it, so the preset asks you."
                  : `Policy: ${request.reason}`}
              </p>
            )}
            <div className="mt-2 flex gap-2">
              <button
                type="button"
                disabled={done || !open}
                onClick={() => decide(request.request_id, true)}
                className={`${button} bg-emerald-400 text-zinc-950 hover:bg-emerald-300`}
              >
                <Check size={14} weight="bold" />
                Approve
              </button>
              <button
                type="button"
                disabled={done || !open}
                onClick={() => decide(request.request_id, false)}
                className={`${button} border border-zinc-700 text-zinc-200 hover:bg-zinc-800`}
              >
                <X size={14} weight="bold" />
                Reject
              </button>
              {done && <span className="self-center text-xs text-zinc-500">Sent</span>}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
