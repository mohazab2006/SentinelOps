import { Play, Stop } from "@phosphor-icons/react";
import { useEffect, useState, type FormEvent } from "react";

import { label, PRESET_DESCRIPTION } from "../labels";
import { useConsole } from "../store";

const field =
  "w-full rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-sm text-zinc-100 " +
  "outline-none transition-colors focus:border-zinc-500 " +
  "disabled:cursor-not-allowed disabled:opacity-60";

/**
 * Pick a scenario and start or stop its live stream.
 *
 * The fields show the current run's choices (after switching views or
 * rejoining a run) and are locked while it runs: a run keeps its scenario,
 * agent and preset, so changing them means stopping and starting again.
 */
export function RunControls() {
  const options = useConsole((s) => s.options);
  const phase = useConsole((s) => s.phase);
  const start = useConsole((s) => s.start);
  const stop = useConsole((s) => s.stop);
  const run = useConsole((s) => s.run);
  const [family, setFamily] = useState(run?.family ?? "crash");
  const [agent, setAgent] = useState(run?.agent ?? "sentinel");
  const [preset, setPreset] = useState(run?.preset ?? "balanced");
  const [seed, setSeed] = useState(String(run?.seed ?? 100));
  const speed = useConsole((s) => s.speed);

  useEffect(() => {
    if (!run) return;
    setFamily(run.family);
    setAgent(run.agent);
    setPreset(run.preset);
    setSeed(String(run.seed));
  }, [run]);

  // Plain digits only: "1e30" is an integer to JavaScript but not to the server.
  const seedValid = /^\d{1,9}$/.test(seed);
  const seedNumber = Number(seed);
  const running = phase === "live" || phase === "connecting" || phase === "preparing";

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (running) stop();
    else if (seedValid) start({ family, agent, preset, seed: seedNumber, speed });
  };

  return (
    <form onSubmit={submit} className="grid grid-cols-2 gap-x-3 gap-y-3">
      <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
        Scenario
        <select
          className={field}
          value={family}
          disabled={running}
          onChange={(e) => setFamily(e.target.value)}
        >
          {(options?.families ?? []).map((f) => (
            <option key={f} value={f}>
              {label(f)}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1.5 text-xs text-zinc-400">
        Seed
        <input
          className={`${field} font-mono ${seedValid ? "" : "border-rose-500/70"}`}
          inputMode="numeric"
          value={seed}
          disabled={running}
          onChange={(e) => setSeed(e.target.value.trim())}
          aria-invalid={!seedValid}
          aria-describedby="seed-help"
        />
        <span id="seed-help" className={seedValid ? "text-zinc-500" : "text-rose-400"}>
          {seedValid ? "Same seed, same incident" : "Whole number, 0 or more"}
        </span>
      </label>
      <label className="col-span-2 flex flex-col gap-1.5 text-xs text-zinc-400">
        Agent
        <select
          className={field}
          value={agent}
          disabled={running}
          onChange={(e) => setAgent(e.target.value)}
        >
          {(options?.agents ?? []).map((a) => (
            <option key={a} value={a}>
              {label(a)}
            </option>
          ))}
        </select>
      </label>
      <label className="col-span-2 flex flex-col gap-1.5 text-xs text-zinc-400">
        Autonomy
        <select
          className={field}
          value={preset}
          disabled={running}
          onChange={(e) => setPreset(e.target.value)}
          aria-describedby="preset-help"
        >
          {(options?.presets ?? []).map((p) => (
            <option key={p} value={p}>
              {label(p)}
            </option>
          ))}
        </select>
        <span id="preset-help" className="text-zinc-500">
          {PRESET_DESCRIPTION[preset] ?? ""}
          {running ? " Fixed for this run: stop it to change." : ""}
        </span>
      </label>
      <button
        type="submit"
        disabled={!options || (!running && !seedValid)}
        className={
          "col-span-2 mt-1 inline-flex items-center justify-center gap-2 rounded-md px-3 py-2 " +
          "text-sm font-medium transition-[transform,background-color] duration-200 " +
          "active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 " +
          (running
            ? "bg-zinc-800 text-zinc-100 hover:bg-zinc-700"
            : "bg-emerald-400 text-zinc-950 hover:bg-emerald-300")
        }
      >
        {running ? <Stop size={16} weight="fill" /> : <Play size={16} weight="fill" />}
        {running ? "Stop run" : "Start run"}
      </button>
    </form>
  );
}
