import { create } from "zustand";

import {
  fetchJson,
  liveUrl,
  type ApprovalView,
  type Decision,
  type EventRecord,
  type IncidentView,
  type LiveMessage,
  type Options,
  type RunFinished,
  type RunRequest,
  type RunStarted,
  type SiteState,
  type TopologyInfo,
} from "./api";

/** Where the live run stands. */
export type Phase =
  | "loading"
  | "idle"
  | "connecting"
  | "preparing"
  | "live"
  | "finished"
  | "error";

const EVENT_HISTORY = 40;

interface ConsoleState {
  phase: Phase;
  error: string | null;
  topology: TopologyInfo | null;
  options: Options | null;
  run: RunStarted | null;
  tick: number;
  sites: Record<string, SiteState>;
  events: EventRecord[];
  incidents: IncidentView[];
  approvals: ApprovalView[];
  /** Requests the operator has answered that the server hasn't reported back on yet. */
  answered: number[];
  notice: string | null;
  result: RunFinished | null;
  load: () => Promise<void>;
  start: (request: RunRequest) => void;
  stop: () => void;
  decide: (requestId: number, approve: boolean) => void;
}

const RUN_RESET = {
  run: null,
  tick: -1,
  sites: {},
  events: [],
  incidents: [],
  approvals: [],
  answered: [],
  notice: null,
  result: null,
} satisfies Partial<ConsoleState>;

let socket: WebSocket | null = null;

export const useConsole = create<ConsoleState>()((set, get) => ({
  phase: "loading",
  error: null,
  topology: null,
  options: null,
  run: null,
  tick: -1,
  sites: {},
  events: [],
  incidents: [],
  approvals: [],
  answered: [],
  notice: null,
  result: null,

  load: async () => {
    try {
      const [topology, options] = await Promise.all([
        fetchJson<TopologyInfo>("/api/topology"),
        fetchJson<Options>("/api/options"),
      ]);
      set({ topology, options, phase: "idle", error: null });
    } catch (error) {
      set({
        phase: "error",
        error: `Cannot reach the console API (${String(error)}). Is \`sentinelops serve\` running?`,
      });
    }
  },

  start: (request) => {
    get().stop();
    set({ phase: "connecting", error: null, ...RUN_RESET });
    const ws = new WebSocket(liveUrl(request));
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
        case "tick":
          set((state) => {
            const waiting = new Set(message.approvals.map((a) => a.request_id));
            return {
              tick: message.tick,
              sites: message.sites,
              events: message.events.length
                ? [...message.events.reverse(), ...state.events].slice(0, EVENT_HISTORY)
                : state.events,
              incidents: message.incidents,
              approvals: message.approvals,
              // Keep an answer greyed out until the server stops listing it as waiting.
              answered: state.answered.filter((id) => waiting.has(id)),
            };
          });
          break;
        case "run_finished":
          set({ phase: "finished", result: message });
          break;
        case "error":
          set({ phase: "error", error: message.message });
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
  },

  stop: () => {
    const ws = socket;
    socket = null;
    ws?.close();
    if (["live", "connecting", "preparing"].includes(get().phase)) set({ phase: "idle" });
  },

  decide: (requestId, approve) => {
    if (socket?.readyState !== WebSocket.OPEN || get().answered.includes(requestId)) return;
    const decision: Decision = { type: "decide", request_id: requestId, approve };
    socket.send(JSON.stringify(decision));
    set((state) => ({ answered: [...state.answered, requestId] }));
  },
}));
