// Display names for the identifiers the API sends (families, agents, presets, phases).

const LABELS: Record<string, string> = {
  calm: "calm (inject your own faults)",
  path_loss: "path loss",
  site_outage: "site outage",
  benign_surge: "benign surge",
  noop: "no agent",
  rules: "rule baseline",
  sentinel: "SentinelOps",
  observe_only: "observe only",
  full_autonomy: "full autonomy",
};

/** A readable name for an API identifier ("site_outage" -> "site outage"). */
export const label = (value: string) => LABELS[value] ?? value.replaceAll("_", " ");

/** What each autonomy preset lets the agent do without asking. */
export const PRESET_DESCRIPTION: Record<string, string> = {
  observe_only: "The agent may only watch: every action is blocked.",
  conservative: "Every action waits for your approval.",
  balanced:
    "Restarts, rate limits and restores run on their own; withdrawals and repairs wait for you.",
  lenient: "Everything runs on its own except repairs, and withdrawals in business hours.",
  full_autonomy: "Every action runs on its own.",
};

/** Incident phases, as the operator reads them. */
export const PHASE_LABEL: Record<string, string> = {
  detected: "Detected",
  diagnosing: "Diagnosing",
  planning: "Planning",
  awaiting_approval: "Awaiting approval",
  executing: "Executing",
  verifying: "Verifying",
  restoring: "Restoring",
  resolved: "Resolved",
  escalated: "Escalated",
};

/** Tone of each phase: in progress, waiting on a person, done, or handed over. */
export type Tone = "active" | "waiting" | "done" | "handed";

export const PHASE_TONE: Record<string, Tone> = {
  awaiting_approval: "waiting",
  resolved: "done",
  escalated: "handed",
};

export const TONE_CLASS: Record<Tone, string> = {
  active: "border-amber-400/30 bg-amber-400/10 text-amber-200",
  waiting: "border-sky-400/30 bg-sky-400/10 text-sky-200",
  done: "border-emerald-400/30 bg-emerald-400/10 text-emerald-200",
  handed: "border-rose-400/30 bg-rose-400/10 text-rose-200",
};

export const percent = (p: number) => `${Math.round(p * 100)}%`;
