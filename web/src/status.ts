import type { ServerStatus, Status } from "./api";

/** One colour per site status, shared by the globe and the panels. */
export const STATUS_COLOR: Record<Status, string> = {
  warmup: "#71717a", // zinc-500: no verdict yet
  ok: "#34d399", // emerald-400
  watch: "#fbbf24", // amber-400
  alert: "#fb7185", // rose-400
};

export const STATUS_LABEL: Record<Status, string> = {
  warmup: "Warming up",
  ok: "Healthy",
  watch: "Watch",
  alert: "Alert",
};

/** One colour per server status: the same palette, read from the server's own readings. */
export const SERVER_COLOR: Record<ServerStatus, string> = {
  ok: "#34d399", // emerald-400
  busy: "#fbbf24", // amber-400: CPU or memory near full
  down: "#fb7185", // rose-400: serving nothing while its site has traffic
  idle: "#71717a", // zinc-500: its site is withdrawn
  unknown: "#52525b", // zinc-600: no reading yet
};

export const SERVER_LABEL: Record<ServerStatus, string> = {
  ok: "Healthy",
  busy: "Busy",
  down: "Down",
  idle: "Idle (site withdrawn)",
  unknown: "No reading",
};

export const IDLE_COLOR = "#52525b"; // zinc-600: no run streaming
