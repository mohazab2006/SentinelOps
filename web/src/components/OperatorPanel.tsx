import { Lightning, LockSimple, LockSimpleOpen, Pause, Play } from "@phosphor-icons/react";
import { useState, type FormEvent } from "react";

import { label } from "../labels";
import { useConsole } from "../store";

/** Drop focus from a submitted form's button, so Space goes back to pausing the run. */
const releaseFocus = () => {
  if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
};

const SPEEDS = [10, 20, 50, 100];
const NONE: never[] = []; // a stable empty list: a new [] per render would re-render forever

export const field =
  "w-full rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-sm text-zinc-100 " +
  "outline-none transition-colors focus:border-zinc-500 disabled:opacity-40";

const button =
  "inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium " +
  "transition-[transform,background-color] duration-200 active:scale-[0.98] " +
  "disabled:cursor-not-allowed disabled:opacity-40";

function siteName(id: string): string {
  const site = useConsole.getState().topology?.sites.find((s) => s.id === id);
  return site ? site.name : id;
}

/** Pause, resume and speed of the live run. */
function Playback({ live }: { live: boolean }) {
  const paused = useConsole((s) => s.paused);
  const speed = useConsole((s) => s.speed);
  const setPaused = useConsole((s) => s.setPaused);
  const setSpeed = useConsole((s) => s.setSpeed);
  return (
    <div className="flex items-center gap-2">
      <button
        type="button"
        disabled={!live}
        onClick={() => setPaused(!paused)}
        className={`${button} w-28 bg-zinc-800 text-zinc-100 hover:bg-zinc-700`}
      >
        {paused ? <Play size={14} weight="fill" /> : <Pause size={14} weight="fill" />}
        {paused ? "Resume" : "Pause"}
      </button>
      <div
        className="flex overflow-hidden rounded-md border border-zinc-800"
        role="group"
        aria-label="Speed"
      >
        {SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            disabled={!live}
            onClick={() => setSpeed(s)}
            aria-pressed={speed === s}
            className={
              "px-2.5 py-1.5 font-mono text-xs transition-colors disabled:opacity-40 " +
              (speed === s ? "bg-zinc-700 text-zinc-50" : "text-zinc-400 hover:bg-zinc-800")
            }
          >
            {s}×
          </button>
        ))}
      </div>
      <span className="text-xs text-zinc-500">ticks/s</span>
    </div>
  );
}

/** Pick a fault and where it hits; it starts at the next tick. */
function Chaos({ live }: { live: boolean }) {
  const chaos = useConsole((s) => s.options?.chaos ?? NONE);
  const inject = useConsole((s) => s.inject);
  const [kind, setKind] = useState("crash");
  const choice = chaos.find((c) => c.kind === kind) ?? chaos[0];
  const [target, setTarget] = useState("");
  const targets = choice?.targets ?? [];
  const chosen = targets.includes(target) ? target : (targets[0] ?? "");

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (choice && chosen) inject(choice.kind, chosen);
    // Let go of the button: the next Space should pause the run, not inject again.
    releaseFocus();
  };

  return (
    <form onSubmit={submit} className="grid grid-cols-[1fr_1fr_auto] items-end gap-2">
      <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
        Fault
        <select
          className={field}
          value={choice?.kind ?? ""}
          onChange={(e) => setKind(e.target.value)}
          disabled={!live}
        >
          {chaos.map((c) => (
            <option key={c.kind} value={c.kind}>
              {label(c.kind)}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
        {choice ? `On ${choice.target_type}` : "Target"}
        <select
          className={`${field} font-mono`}
          value={chosen}
          onChange={(e) => setTarget(e.target.value)}
          disabled={!live}
        >
          {targets.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
      </label>
      <button
        type="submit"
        disabled={!live || !chosen}
        className={`${button} bg-rose-400 text-zinc-950 hover:bg-rose-300`}
      >
        <Lightning size={14} weight="fill" />
        Inject
      </button>
    </form>
  );
}

/** Put a site or one server on maintenance hold, and the holds in force. */
function Holds({ live }: { live: boolean }) {
  const sites = useConsole((s) => s.topology?.sites ?? NONE);
  const holds = useConsole((s) => s.holds);
  const hold = useConsole((s) => s.hold);
  const release = useConsole((s) => s.release);
  const maxReason = useConsole((s) => s.options?.max_reason_length ?? 60);
  const [target, setTarget] = useState("lon");
  const [reason, setReason] = useState("rack rebuild");
  const held = new Set(holds.map((h) => h.target));
  // A held site already covers its servers.
  const site = sites.find((s) => s.id === target || s.servers.includes(target));
  const covered = held.has(target) || (site !== undefined && held.has(site.id));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!covered) hold(target, reason);
    releaseFocus();
  };

  return (
    <div className="space-y-3">
      <form onSubmit={submit} className="grid grid-cols-[1fr_1.4fr_auto] items-end gap-2">
        <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
          Site or server
          <select
            className={field}
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            disabled={!live}
          >
            {sites.map((s) => (
              <optgroup key={s.id} label={s.name}>
                <option value={s.id}>{s.name}</option>
                {s.servers.map((server) => (
                  <option key={server} value={server}>
                    {server}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
          Reason
          <input
            className={field}
            value={reason}
            maxLength={maxReason}
            onChange={(e) => setReason(e.target.value)}
            disabled={!live}
          />
        </label>
        <button
          type="submit"
          disabled={!live || covered}
          className={`${button} bg-sky-400 text-zinc-950 hover:bg-sky-300`}
        >
          <LockSimple size={14} weight="fill" />
          Hold
        </button>
      </form>
      {holds.length > 0 && (
        <ul className="space-y-1.5">
          {holds.map((h) => (
            <li
              key={h.target}
              className="flex items-center justify-between gap-2 rounded-md border border-sky-400/30 bg-sky-400/10 px-2.5 py-1.5 text-xs text-sky-100"
            >
              <span>
                <span className="font-medium">
                  {h.target === h.site ? siteName(h.site) : `${h.target} (${siteName(h.site)})`}
                </span>{" "}
                on hold
                {h.reason ? `: ${h.reason}` : ""}
                <span className="ml-1 font-mono text-sky-300/70">since {h.since}</span>
              </span>
              <button
                type="button"
                disabled={!live}
                onClick={() => release(h.target)}
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-sky-200 hover:bg-sky-400/20 disabled:opacity-40"
              >
                <LockSimpleOpen size={12} />
                Release
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** What the operator can do to a running simulation: playback, chaos and holds. */
export function OperatorPanel() {
  const phase = useConsole((s) => s.phase);
  const replaying = useConsole((s) => s.cursor !== null);
  const notice = useConsole((s) => s.notice);
  const chaos = useConsole((s) => s.chaos);
  const live = phase === "live";
  return (
    <div className="space-y-4">
      <Playback live={live} />
      <Chaos live={live} />
      {chaos.length > 0 && (
        <p className="font-mono text-xs text-rose-200/80">
          injected: {chaos.map((c) => `${label(c.kind)} ${c.target} @${c.onset}`).join(", ")}
        </p>
      )}
      <Holds live={live} />
      {live && replaying && (
        <p className="text-xs text-zinc-500">Replaying: changes apply to the live run.</p>
      )}
      {notice && phase === "live" && (
        <p role="status" className="text-xs text-amber-300">
          {notice}
        </p>
      )}
    </div>
  );
}
