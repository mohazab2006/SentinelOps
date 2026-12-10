import type {
  ChaosView,
  RegionInfo,
  ServerState,
  SiteInfo,
  SiteState,
  TickFrame,
  TopologyInfo,
} from "./api";

/** Faults that come from a client region's traffic rather than breaking a server or site. */
const REGION_KINDS = new Set(["flood", "benign_surge"]);

/** How each fault reads on the globe's ground-truth display. */
export const THREAT_LABEL: Record<string, string> = {
  flood: "DDoS flood",
  benign_surge: "traffic surge",
  crash: "server crash",
  exhaustion: "memory exhaustion",
  hardware: "hardware fault",
  path_loss: "packet loss",
  site_outage: "site outage",
};

/** One fault in effect, placed on the map: where it comes from and which sites it hits. */
export interface Threat {
  kind: string;
  target: string;
  /** The client region sending the traffic, for floods and surges. */
  source: RegionInfo | null;
  /** Sites hit, most preferred first. */
  sites: string[];
  /** A flood is an attack; everything else is a failure or legitimate load. */
  attack: boolean;
}

const weightOf = (sites: Record<string, SiteState>, id: string) => sites[id]?.weight ?? 1;

/**
 * Where a region's queries go under anycast, as the simulator routes them: walk the
 * region's site order; a site with announcement weight `w` takes that fraction of
 * what is still unassigned and the rest spills to the next site.
 */
export function catchment(region: RegionInfo, sites: Record<string, SiteState>): string[] {
  const taking: string[] = [];
  let remaining = 1;
  for (const id of region.preferences) {
    const weight = weightOf(sites, id);
    if (weight > 0) {
      taking.push(id);
      remaining -= remaining * weight;
      if (remaining <= 1e-9) break;
    }
  }
  return taking;
}

/**
 * One leg of a region's traffic on the map: from the region to the site it reaches
 * ("traffic"), into a site still announced whose servers are all down, where its
 * queries fail ("dead"), into a withdrawn site it bounces off ("blocked"), or on from a
 * withdrawn or partly withdrawn site to the next site that takes it ("reroute").
 */
export interface Hop {
  kind: "traffic" | "dead" | "blocked" | "reroute";
  from: { lat: number; lon: number };
  to: SiteInfo;
}

/**
 * Whether every server of `site` reads as down: it is still announced, so anycast keeps
 * sending it queries, but nothing there answers them.
 */
export function allDown(site: SiteInfo, servers: Record<string, ServerState>): boolean {
  return site.servers.length > 0 && site.servers.every((id) => servers[id]?.status === "down");
}

/** Every region's route through its site order, with failovers shown as bounces. */
export function hops(
  topology: TopologyInfo,
  sites: Record<string, SiteState>,
  servers: Record<string, ServerState> = {},
): Hop[] {
  const byId = new Map(topology.sites.map((s) => [s.id, s]));
  const out: Hop[] = [];
  const seen = new Set<string>();
  for (const region of topology.regions) {
    let from: { lat: number; lon: number } = region;
    let fromKey = `region:${region.id}`;
    let remaining = 1;
    for (const id of region.preferences) {
      const site = byId.get(id);
      if (!site) continue;
      const weight = weightOf(sites, id);
      const viaSite = fromKey.startsWith("site:");
      const kind =
        weight <= 0
          ? "blocked"
          : allDown(site, servers)
            ? "dead"
            : viaSite
              ? "reroute"
              : "traffic";
      const key = `${fromKey}>${id}:${kind}`; // regions sharing a failover share its arc
      if (!seen.has(key)) {
        seen.add(key);
        out.push({ kind, from, to: site });
      }
      if (weight > 0) remaining -= remaining * weight;
      if (remaining <= 1e-9) break;
      // What this site didn't take carries on from here to the next one.
      from = site;
      fromKey = `site:${id}`;
    }
  }
  return out;
}

/**
 * The faults in effect, placed on the map. A flood or surge hits the sites its
 * region's traffic is routed to; any other fault hits the site it is in.
 */
export function threats(
  topology: TopologyInfo | null,
  sites: Record<string, SiteState>,
  active: ChaosView[],
): Threat[] {
  if (!topology) return [];
  return active.map((fault) => {
    const base = { kind: fault.kind, target: fault.target };
    if (REGION_KINDS.has(fault.kind)) {
      const source = topology.regions.find((r) => r.id === fault.target) ?? null;
      const hit = source ? catchment(source, sites) : [];
      return { ...base, source, sites: hit, attack: fault.kind === "flood" };
    }
    const site = topology.sites.find(
      (s) => s.id === fault.target || s.servers.includes(fault.target),
    )?.id;
    return { ...base, source: null, sites: site ? [site] : [], attack: false };
  });
}

/** A string that changes only when what the threats hit changes (for memoising the globe). */
export const threatKey = (list: Threat[]) =>
  list.map((t) => `${t.kind}:${t.target}>${t.sites.join("+")}`).join(",");

/** What is happening to one server, most urgent first; `null` when nothing is. */
export type ServerMark = "fault" | "held" | "agent" | null;

/** How long a probe or action keeps its server marked, in ticks. */
export const AGENT_MARK_TICKS = 20;

const AGENT_EVENTS = new Set(["probe_started", "action"]);

/**
 * Each server's mark at frame `index`: a fault in effect on it (ground truth), a
 * maintenance hold on it or its site, or a probe or action from the agent within the
 * last {@link AGENT_MARK_TICKS} ticks. Built from the frames, so a replay shows it too.
 */
export function serverMarks(
  topology: TopologyInfo | null,
  frames: TickFrame[],
  index: number,
): Record<string, { mark: ServerMark; detail: string }> {
  const out: Record<string, { mark: ServerMark; detail: string }> = {};
  const frame = frames[index];
  if (!topology || !frame) return out;
  const touched = new Map<string, string>();
  for (let i = index; i >= 0 && frames[i].tick > frame.tick - AGENT_MARK_TICKS; i--) {
    for (const event of frames[i].events) {
      const target = String(event.target ?? "");
      if (AGENT_EVENTS.has(String(event.event)) && !touched.has(target)) {
        const kind = String(event.kind).replaceAll("_", " ");
        touched.set(target, event.event === "action" ? `agent: ${kind}` : `agent probe: ${kind}`);
      }
    }
  }
  for (const site of topology.sites) {
    const siteHold = frame.holds.find((h) => h.target === site.id);
    for (const server of site.servers) {
      const fault = frame.active.find((f) => f.target === server);
      const hold = frame.holds.find((h) => h.target === server) ?? siteHold;
      const agent = touched.get(server);
      out[server] = fault
        ? { mark: "fault", detail: THREAT_LABEL[fault.kind] ?? fault.kind }
        : hold
          ? { mark: "held", detail: `on hold${hold.reason ? `: ${hold.reason}` : ""}` }
          : agent
            ? { mark: "agent", detail: agent }
            : { mark: null, detail: "" };
    }
  }
  return out;
}

/** A string that changes only when some server's mark changes (for memoising the globe). */
export const markKey = (marks: Record<string, { mark: ServerMark; detail: string }>) =>
  Object.entries(marks)
    .map(([server, m]) => `${server}:${m.mark ?? ""}:${m.detail}`)
    .join(",");
