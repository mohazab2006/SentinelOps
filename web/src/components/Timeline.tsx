import { Broadcast, Pause, Play } from "@phosphor-icons/react";
import { useEffect, useMemo, useState } from "react";

import type { TickFrame } from "../api";
import { label } from "../labels";
import { useConsole } from "../store";

interface Marker {
  index: number;
  tick: number;
  tone: "fault" | "hold" | "action" | "incident";
  text: string;
}

const TONE: Record<Marker["tone"], string> = {
  fault: "bg-rose-400",
  hold: "bg-sky-400",
  action: "bg-emerald-400",
  incident: "bg-amber-400",
};

const FINAL = new Set(["succeeded", "failed", "blocked", "rejected"]);
const REPLAY_TICKS_PER_SECOND = 60;

/**
 * Moments worth jumping to: injections, holds, finished actions, opened incidents, and
 * the moment an incident's diagnosis first names a server (it opens on a whole site).
 */
function markers(frames: TickFrame[]): Marker[] {
  const out: Marker[] = [];
  let chaos = 0;
  let holds = new Set<string>();
  const incidents = new Set<number>();
  const suspects = new Map<number, string>();
  frames.forEach((frame, index) => {
    const { tick } = frame;
    for (const c of frame.chaos.slice(chaos)) {
      out.push({ index, tick, tone: "fault", text: `injected ${label(c.kind)} on ${c.target}` });
    }
    chaos = frame.chaos.length;
    const now = new Set(frame.holds.map((h) => h.target));
    for (const target of now)
      if (!holds.has(target)) out.push({ index, tick, tone: "hold", text: `hold on ${target}` });
    for (const target of holds)
      if (!now.has(target)) out.push({ index, tick, tone: "hold", text: `released ${target}` });
    holds = now;
    for (const incident of frame.incidents) {
      if (!incidents.has(incident.id)) {
        incidents.add(incident.id);
        out.push({ index, tick, tone: "incident", text: `incident opened on ${incident.site}` });
      }
      if (incident.suspect && suspects.get(incident.id) !== incident.suspect) {
        suspects.set(incident.id, incident.suspect);
        out.push({
          index,
          tick,
          tone: "incident",
          text: `incident on ${incident.site}: ${incident.suspect} suspected`,
        });
      }
    }
    for (const event of frame.events) {
      if (event.event === "action" && FINAL.has(String(event.status))) {
        out.push({
          index,
          tick,
          tone: "action",
          text: `${event.kind} ${event.target}: ${event.status}`,
        });
      }
    }
  });
  return out;
}

/**
 * The run's timeline: drag or play to replay any tick, click a marker to jump to it.
 * The globe and every panel show the replayed tick; "Live" follows the run again.
 */
export function Timeline() {
  const frames = useConsole((s) => s.frames);
  const cursor = useConsole((s) => s.cursor);
  const seek = useConsole((s) => s.seek);
  const phase = useConsole((s) => s.phase);
  const [playing, setPlaying] = useState(false);
  const last = frames.length - 1;
  const index = cursor ?? last;
  const marks = useMemo(() => markers(frames), [frames]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      const { cursor: at, frames: all } = useConsole.getState();
      const next = (at ?? all.length - 1) + 1;
      if (next >= all.length - 1) {
        setPlaying(false);
        seek(null);
      } else seek(next);
    }, 1000 / REPLAY_TICKS_PER_SECOND);
    return () => window.clearInterval(timer);
  }, [playing, seek]);

  if (last < 1) return null;
  const position = (i: number) => `${(i / last) * 100}%`;
  const following = cursor === null;

  return (
    <div className="pointer-events-auto rounded-lg border border-zinc-800/80 bg-zinc-950/85 px-3 py-2.5 backdrop-blur">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => {
            if (!playing && following) seek(0);
            setPlaying(!playing);
          }}
          className="rounded-md p-1.5 text-zinc-200 hover:bg-zinc-800"
          aria-label={playing ? "Pause replay" : "Play replay"}
        >
          {playing ? <Pause size={16} weight="fill" /> : <Play size={16} weight="fill" />}
        </button>
        <div className="relative flex-1">
          <input
            type="range"
            min={0}
            max={last}
            value={index}
            onChange={(e) => {
              setPlaying(false);
              seek(Number(e.target.value));
            }}
            className="timeline w-full"
            aria-label="Replay tick"
          />
          <div className="pointer-events-none absolute inset-x-0 -top-1.5 h-1.5">
            {marks.map((m, i) => (
              <span
                key={i}
                className={`absolute top-0 h-1.5 w-0.5 -translate-x-1/2 rounded-full ${TONE[m.tone]}`}
                style={{ left: position(m.index) }}
              />
            ))}
          </div>
        </div>
        <span className="w-20 text-right font-mono text-xs tabular-nums text-zinc-400">
          tick {frames[index]?.tick ?? 0}
        </span>
        <button
          type="button"
          onClick={() => {
            setPlaying(false);
            seek(null);
          }}
          disabled={following}
          className={
            "inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs transition-colors " +
            (following ? "text-emerald-300" : "bg-zinc-800 text-zinc-100 hover:bg-zinc-700")
          }
        >
          <Broadcast size={14} />
          {phase === "live" ? "Live" : "End"}
        </button>
      </div>
      {marks.length > 0 && (
        <ol className="mt-2 flex max-h-14 flex-wrap gap-1.5 overflow-y-auto">
          {marks.slice(-24).map((m, i) => (
            <li key={i}>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  seek(m.index);
                }}
                className={
                  "flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] transition-colors " +
                  (m.index === index
                    ? "border-zinc-500 bg-zinc-800 text-zinc-50"
                    : "border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200")
                }
              >
                <span className={`size-1.5 rounded-full ${TONE[m.tone]}`} />
                <span className="font-mono text-zinc-500">{m.tick}</span>
                {m.text}
              </button>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
