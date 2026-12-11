import { create } from "zustand";

import {
  fetchJson,
  liveUrl,
  rejoinUrl,
  type ApprovalView,
  type ChaosView,
  type ConsoleMessage,
  type EventRecord,
  type HoldView,
  type IncidentView,
  type LiveMessage,
  type Options,
  type RunFinished,
  type RunRequest,
  type RunStarted,
  type ServerState,
  type SiteState,
  type TickFrame,
  type TopologyInfo,
} from "./api";

/** Where the live run stands. */
export type Phase = "loading" | "idle" | "connecting" | "preparing" | "live" | "finished" | "error";

/** Which main view fills the screen. */
export type View = "operations" | "evaluation";

const EVENT_HISTORY = 40;

/** What the panels draw: one tick of the run, live or replayed. */
interface Shown {
  tick: number;
  sites: Record<string, SiteState>;
  servers: Record<string, ServerState>;
  events: EventRecord[];
  incidents: IncidentView[];
  approvals: ApprovalView[];
  holds: HoldView[];
  chaos: ChaosView[];
  active: ChaosView[];
}

interface ConsoleState extends Shown {
  phase: Phase;
  view: View;
  error: string | null;
  topology: TopologyInfo | null;
  options: Options | null;
  run: RunStarted | null;
  /** Every frame of the run so far, in order: replay plays these back. */
  frames: TickFrame[];
  /** Index of the replayed frame, or `null` to follow the run live. */
  cursor: number | null;
  /** The site or server whose detail panel is open. */
  selected: string | null;
  paused: boolean;
  speed: number;
  /** Requests the operator has answered that the server hasn't reported back on yet. */
  answered: number[];
  notice: string | null;
  result: RunFinished | null;
  load: () => Promise<void>;
  start: (request: RunRequest) => void;
  /** Take over the run the server kept when the last console went away (a reload). */
  rejoin: () => void;
  stop: () => void;
  decide: (requestId: number, approve: boolean) => void;
  /** Put a site or one server on maintenance hold. */
  hold: (target: string, reason: string) => void;
  release: (target: string) => void;
  inject: (kind: string, target: string) => void;
  setPaused: (paused: boolean) => void;
  setSpeed: (speed: number) => void;
  /** Replay frame `index`, or follow the run live again with `null`. */
  seek: (index: number | null) => void;
  /** Open the panel of a site or one server (`null` closes it). */
  select: (target: string | null) => void;
  setView: (view: View) => void;
}

const EMPTY: Shown = {
  tick: -1,
  sites: {},
  servers: {},
  events: [],
  incidents: [],
  approvals: [],
  holds: [],
  chaos: [],
  active: [],
};

const RUN_RESET = {
  ...EMPTY,
  run: null,
  frames: [],
  cursor: null,
  paused: false,
  answered: [],
  notice: null,
  result: null,
} satisfies Partial<ConsoleState>;

/** The panels' view of frame `index`: its state and the latest events up to it. */
export function shownAt(frames: TickFrame[], index: number): Shown {
  const frame = frames[index];
  if (!frame) return EMPTY;
  const events: EventRecord[] = [];
  for (let i = index; i >= 0 && events.length < EVENT_HISTORY; i--) {
    for (let j = frames[i].events.length - 1; j >= 0 && events.length < EVENT_HISTORY; j--) {
      events.push(frames[i].events[j]);
    }
  }
  return {
    tick: frame.tick,
    sites: frame.sites,
    servers: frame.servers ?? {},
    events,
    incidents: frame.incidents,
    approvals: frame.approvals,
    holds: frame.holds,
    chaos: frame.chaos,
    active: frame.active,
  };
}

/** The oldest request the operator can still answer now: live, not replaying, not yet answered. */
export function pendingApproval(
  state: Pick<ConsoleState, "phase" | "cursor" | "approvals" | "answered">,
): ApprovalView | undefined {
  if (state.phase !== "live" || state.cursor !== null) return undefined;
  return state.approvals.find((a) => !state.answered.includes(a.request_id));
}

let socket: WebSocket | null = null;

/** When a reopened console asks for a run to rejoin (ms after loading): the server lets go of
 * the old page on its next tick, which can take a moment when it is busy. */
const REJOIN_TRIES_MS = [0, 500, 1500, 3000];

export const useConsole = create<ConsoleState>()((set, get) => {
  const send = (message: ConsoleMessage): boolean => {
    if (socket?.readyState !== WebSocket.OPEN) return false;
    socket.send(JSON.stringify(message));
    return true;
  };

  /** Leave replay: the cursor goes back to live and the panels show the newest frame. */
  const liveView = () => {
    const { frames } = get();
    return { cursor: null, ...shownAt(frames, frames.length - 1) };
  };

  /** Open the live socket and fold what it sends into the state. */
  const connect = (url: string, rejoining: boolean) => {
    const ws = new WebSocket(url);
    socket = ws;
    ws.onmessage = (raw) => {
      if (socket !== ws) return; // a newer run replaced this one
      const message = JSON.parse(raw.data as string) as LiveMessage;
      switch (message.type) {
        case "preparing":
          set({ phase: "preparing", notice: message.message });
          break;
        case "run_started":
          set({ phase: "live", run: message, notice: null });
          break;
        case "catch_up":
          set((state) => {
            const frames = [...state.frames, ...message.frames];
            const live = state.cursor === null;
            return { frames, ...(live ? shownAt(frames, frames.length - 1) : {}) };
          });
          break;
        case "tick":
          set((state) => {
            const frames = [...state.frames, message];
            const waiting = new Set(message.approvals.map((a) => a.request_id));
            return {
              frames,
              // Keep an answer greyed out until the server stops listing it as waiting.
              answered: state.answered.filter((id) => waiting.has(id)),
              ...(state.cursor === null ? shownAt(frames, frames.length - 1) : {}),
            };
          });
          break;
        case "playback":
          set({ paused: message.paused ?? get().paused, speed: message.speed ?? get().speed });
          break;
        case "notice":
          set({ notice: message.message });
          break;
        case "run_finished":
          set({ phase: "finished", result: message, paused: false });
          break;
        case "error":
          // Nothing left to rejoin (another console took it): start fresh, quietly.
          set(rejoining ? { phase: "idle" } : { phase: "error", error: message.message });
          break;
      }
    };
    ws.onerror = () => {
      if (socket === ws) set({ phase: "error", error: "The live connection failed." });
    };
    ws.onclose = () => {
      if (socket !== ws) return;
      socket = null;
      if (["live", "connecting", "preparing"].includes(get().phase)) {
        set({ phase: "error", error: "The server closed the live run early." });
      }
    };
  };

  /** Rejoin the run the server kept, if there is one (asked a few times: it may be letting go). */
  const rejoinKept = async () => {
    let waited = 0;
    for (const at of REJOIN_TRIES_MS) {
      await new Promise((resolve) => setTimeout(resolve, at - waited));
      waited = at;
      if (get().phase !== "idle") return; // the operator already started something
      const kept = await fetchJson<RunStarted | null>("/api/live").catch(() => null);
      if (kept && get().phase === "idle") {
        get().rejoin();
        return;
      }
    }
  };

  return {
    ...RUN_RESET,
    phase: "loading",
    view: "operations",
    error: null,
    topology: null,
    options: null,
    selected: null,
    speed: 20,

    load: async () => {
      try {
        const [topology, options] = await Promise.all([
          fetchJson<TopologyInfo>("/api/topology"),
          fetchJson<Options>("/api/options"),
        ]);
        set({ topology, options, phase: "idle", error: null });
        void rejoinKept();
      } catch (error) {
        set({
          phase: "error",
          error: `Cannot reach the console API (${String(error)}). Is \`sentinelops serve\` running?`,
        });
      }
    },

    start: (request) => {
      get().stop();
      set({ phase: "connecting", error: null, speed: request.speed, ...RUN_RESET });
      connect(liveUrl(request), false);
    },

    rejoin: () => {
      get().stop();
      set({ phase: "connecting", error: null, ...RUN_RESET });
      connect(rejoinUrl(), true);
    },

    stop: () => {
      const ws = socket;
      socket = null;
      ws?.close();
      // Stopped on purpose: the server must not offer this run to a reloaded console.
      const runId = get().run?.run_id;
      if (ws && runId !== undefined) {
        void fetch(`/api/live?run_id=${runId}`, { method: "DELETE" }).catch(() => undefined);
      }
      if (["live", "connecting", "preparing"].includes(get().phase)) set({ phase: "idle" });
    },

    decide: (requestId, approve) => {
      if (get().cursor !== null || get().answered.includes(requestId)) return;
      if (send({ type: "decide", request_id: requestId, approve })) {
        set((state) => ({ answered: [...state.answered, requestId] }));
      }
    },

    // Holds and faults change the live run, so these jump back to live: a replayed frame would
    // keep showing the old holds and chaos.
    hold: (target, reason) => {
      if (send({ type: "hold", target, reason })) set({ notice: null, ...liveView() });
    },

    release: (target) => {
      if (send({ type: "release", target })) set({ notice: null, ...liveView() });
    },

    inject: (kind, target) => {
      if (send({ type: "inject", kind, target })) set({ notice: null, ...liveView() });
    },

    setPaused: (paused) => {
      send({ type: "playback", paused });
    },

    setSpeed: (speed) => {
      if (!send({ type: "playback", speed })) set({ speed });
    },

    seek: (index) => {
      const { frames } = get();
      if (index === null || index >= frames.length - 1) {
        // Back to live (or the last frame of a finished run).
        set({ cursor: null, ...shownAt(frames, frames.length - 1) });
      } else {
        const clamped = Math.max(0, index);
        set({ cursor: clamped, ...shownAt(frames, clamped) });
      }
    },

    select: (target) => set({ selected: target }),

    setView: (view) => set({ view }),
  };
});
