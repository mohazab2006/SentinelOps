// Messages of the console API (src/sentinelops/api/schemas.py). Keep the two in step.

export type Status = "warmup" | "ok" | "watch" | "alert";

/** What a server's own readings say: see `ServerState` in schemas.py. */
export type ServerStatus = "ok" | "busy" | "down" | "idle" | "unknown";

export interface SiteInfo {
  id: string;
  name: string;
  lat: number;
  lon: number;
  servers: string[];
}

export interface RegionInfo {
  id: string;
  name: string;
  lat: number;
  lon: number;
  /** The region's anycast site order, most preferred first. */
  preferences: string[];
}

export interface TopologyInfo {
  sites: SiteInfo[];
  regions: RegionInfo[];
}

export interface ChaosKind {
  kind: string;
  target_type: "server" | "site" | "region";
  targets: string[];
}

export interface Options {
  families: string[];
  agents: string[];
  presets: string[];
  horizon: number;
  alert_threshold: number;
  chaos: ChaosKind[];
  max_reason_length: number;
}

export interface SiteState {
  qps: number | null;
  p95_latency_ms: number | null;
  loss: number | null;
  fail_ratio: number | null;
  announced: boolean;
  weight: number;
  score: number | null;
  status: Status;
}

/** One server at one tick, as monitoring sees it (never ground truth). */
export interface ServerState {
  site: string;
  served_qps: number | null;
  cpu: number | null;
  mem: number | null;
  status: ServerStatus;
}

export type EventRecord = { tick: number; event: string } & Record<
  string,
  string | number | boolean | null
>;

export interface Hypothesis {
  kind: string;
  probability: number;
}

export interface PhaseStep {
  tick: number;
  phase: string;
  reason: string;
}

export interface Handoff {
  title: string;
  reason: string;
  recommendation: string;
  markdown: string;
}

export interface IncidentView {
  id: number;
  site: string;
  opened: number;
  phase: string;
  action: string | null;
  attempts: number;
  hypotheses: Hypothesis[];
  history: PhaseStep[];
  handoff: Handoff | null;
  /** The server the most likely hypothesis names, if it is a server fault. */
  suspect?: string | null;
}

export interface ApprovalView {
  request_id: number;
  action: string;
  kind: string;
  target: string;
  requested_tick: number;
  reason: string;
}

export interface RunStarted {
  type: "run_started";
  /** Numbers the server's runs, so the console can say which one to forget. */
  run_id: number;
  family: string;
  seed: number;
  agent: string;
  preset: string;
  horizon: number;
  alert_threshold: number;
}

/** A maintenance hold on a site or one server (`target`), in `site`. */
export interface HoldView {
  target: string;
  site: string;
  reason: string;
  since: number;
}

export interface ChaosView {
  kind: string;
  target: string;
  onset: number;
}

export interface TickFrame {
  type: "tick";
  tick: number;
  sites: Record<string, SiteState>;
  servers?: Record<string, ServerState>;
  events: EventRecord[];
  incidents: IncidentView[];
  approvals: ApprovalView[];
  holds: HoldView[];
  chaos: ChaosView[];
  /** Ground truth for the display: the faults in effect this tick. The agent never sees it. */
  active: ChaosView[];
}

export interface Notice {
  type: "notice";
  message: string;
}

/** Sent to pause, resume or change speed; the server echoes the state it applied. */
export interface Playback {
  type: "playback";
  paused?: boolean | null;
  speed?: number | null;
}

export interface Preparing {
  type: "preparing";
  message: string;
}

export interface RunFinished {
  type: "run_finished";
  tick: number;
  legit_failure_share: number;
}

export interface ErrorMessage {
  type: "error";
  message: string;
}

/** Frames a rejoining console missed, oldest first. */
export interface CatchUp {
  type: "catch_up";
  frames: TickFrame[];
}

export type LiveMessage =
  | Preparing
  | RunStarted
  | TickFrame
  | CatchUp
  | RunFinished
  | ErrorMessage
  | Notice
  | Playback;

/** What the console sends during a run; each is applied before the next tick. */
export type ConsoleMessage =
  | { type: "decide"; request_id: number; approve: boolean }
  | { type: "hold"; target: string; reason: string }
  | { type: "release"; target: string }
  | { type: "inject"; kind: string; target: string }
  | Playback;

/** One agent's incident window from `/api/compare` (ground truth, after the fact). */
export interface IncidentSeries {
  family: string;
  seed: number;
  agent: string;
  site: string;
  start: number;
  end: number;
  ticks: number[];
  failure_rate: (number | null)[];
  markers: { tick: number; kind: string; label: string }[];
  phases: Record<"before" | "during" | "after", number | null>;
  recovered: number | null;
}

export interface EvaluationRow {
  label: string;
  candidate: string;
  baseline: string;
  n: number;
  candidate_mean: number;
  baseline_mean: number;
  difference: number;
  low: number;
  high: number;
  better: number;
  worse: number;
}

export interface Evaluation {
  source: string;
  sections: { name: string; title: string; rows: EvaluationRow[] }[];
  presets: { preset: string; agent: string; failure_share: number; approvals: number }[];
}

export interface RunRequest {
  family: string;
  seed: number;
  agent: string;
  preset: string;
  speed: number;
}

export async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${path} answered ${response.status}`);
  }
  return (await response.json()) as T;
}

export function liveUrl(request: RunRequest): string {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  const query = new URLSearchParams({
    family: request.family,
    seed: String(request.seed),
    agent: request.agent,
    preset: request.preset,
    speed: String(request.speed),
  });
  return `${scheme}://${window.location.host}/ws/live?${query}`;
}

/** The socket that takes over the run the server kept when the last console went away. */
export function rejoinUrl(): string {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${window.location.host}/ws/live?rejoin=true`;
}
