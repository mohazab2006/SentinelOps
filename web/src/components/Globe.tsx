import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import GlobeGL, { type GlobeMethods } from "react-globe.gl";
import { MeshPhongMaterial } from "three";
import { feature } from "topojson-client";
import countries110m from "world-atlas/countries-110m.json";
import type { Topology } from "topojson-specification";
import type { FeatureCollection } from "geojson";

import type { HoldView, ServerState, SiteInfo, Status } from "../api";
import { useConsole } from "../store";
import { BLOCK_HEIGHT, serverBlock, sitePad } from "../serverModels";
import { IDLE_COLOR, SERVER_COLOR, SERVER_LABEL, STATUS_COLOR, STATUS_LABEL } from "../status";
import {
  allDown,
  hops,
  markKey,
  serverMarks,
  THREAT_LABEL,
  threatKey,
  threats,
  type Hop,
  type ServerMark,
  type Threat,
} from "../threats";

const world = countries110m as unknown as Topology;
// The hex layer can't fill North Korea's outline at this resolution (its h3 library
// throws "code: 1" and the error escapes into the render loop), so it is left out.
const UNFILLABLE = new Set(["408"]);
const LAND = (feature(world, world.objects.countries) as FeatureCollection).features.filter(
  (country) => !UNFILLABLE.has(String(country.id)),
);

interface SitePoint extends SiteInfo {
  status: Status | null;
}

/**
 * One 3D object on the globe: a server's block, standing beside its site's other
 * servers, or the hexagonal pad under a site's servers.
 */
interface ServerPoint {
  kind: "server" | "pad";
  id: string;
  site: string;
  lat: number;
  lon: number;
  colour: string;
  /** Block height in globe units (pads ignore it). */
  height: number;
  label: string;
}

/**
 * A line of queries: normal traffic, traffic arriving at a withdrawn site ("blocked"),
 * traffic rerouted on from it to the next site, a legitimate surge, or attack traffic.
 */
interface Arc {
  kind: Hop["kind"] | "surge" | "attack";
  startLat: number;
  startLng: number;
  endLat: number;
  endLng: number;
}

/** Something on the map that needs a name tag: a site, or a region sending a flood. */
interface Tag {
  id: string;
  lat: number;
  lon: number;
  name: string;
  /** What is happening there, in capitals, or "" for a plain name. */
  note: string;
  colour: string;
  /**
   * Where the tag sits: above the point (default), below it (a flood's source region),
   * or to its right (a site taking rerouted traffic), so neighbours' tags don't cover each other.
   */
  place?: "below" | "right";
}

/** A ring pulsing out from a point: red where something is hit, faint at an attack's source. */
interface Ring {
  lat: number;
  lon: number;
  colour: string;
  /** A site's own slow, faint pulse in its status colour, so every site is easy to spot. */
  beacon?: boolean;
  /**
   * A splash where rerouted traffic lands on a site, or bounces off a withdrawn one: between
   * a beacon and an alarm in size, so the failover reads at a glance.
   */
  splash?: boolean;
}

const ATTACK = "#fb7185"; // rose-400, the alert colour
const SURGE = "#fbbf24"; // amber-400, the watch colour
const REROUTE = "#38bdf8"; // sky-400: traffic moved to another site
const CALM_AIR = "#38bdf8"; // sky atmosphere: warming up, or something is being watched
const HEALTHY_AIR = "#34d399"; // emerald, the healthy colour: every site fine, no fault
const ATTACK_AIR = "#f43f5e";
const HELD = "#38bdf8"; // sky-400, the hold colour in the panels
const AGENT = "#f4f4f5"; // zinc-100: the agent is probing or acting on this server
const BOUNCE = "#d4d4d8"; // zinc-300: queries bouncing off a withdrawn site

/** Colour of a server's column for its mark; unmarked servers take their own status colour. */
const MARK_COLOUR: Record<Exclude<ServerMark, null>, string> = {
  fault: ATTACK,
  held: HELD,
  agent: AGENT,
};
// A site's servers stand this far apart (degrees along the ground): a block is about
// 0.95 degrees wide, so neighbours keep a clear gap even when both are tall and red.
const SERVER_SPACING = 1.25;

// Layer accessors live outside the component: globe.gl rebuilds a layer whenever an
// accessor is a new function, and rebuilding the land hexes every tick is expensive.
const landColor = () => "rgba(125, 211, 252, 0.13)";
const color = (p: SitePoint) => (p.status ? STATUS_COLOR[p.status] : IDLE_COLOR);
const serverModel = (p: object) => {
  const point = p as ServerPoint;
  return point.kind === "pad" ? sitePad(point.colour) : serverBlock(point.colour, point.height);
};
const serverLabel = (p: object) => (p as ServerPoint).label;
const groundLevel = () => 0.002;
const facesUp = () => true;
const ARC_STYLE = {
  traffic: { colour: ["rgba(56,189,248,0.08)", "rgba(56,189,248,0.6)"], dash: 0.08, gap: 0.1, time: 4000, stroke: 0.22 },
  // Queries still heading for a withdrawn site: they arrive there and bounce on.
  blocked: { colour: ["rgba(212,212,216,0.15)", "rgba(244,244,245,0.85)"], dash: 0.06, gap: 0.04, time: 1600, stroke: 0.3 },
  // The bounce itself: from the withdrawn site on to the site that takes its users.
  reroute: { colour: ["rgba(244,244,245,0.75)", "rgba(56,189,248,1)"], dash: 0.18, gap: 0.06, time: 800, stroke: 0.9 },
  // Queries still routed to a site whose servers are all down: they arrive and fail.
  dead: { colour: ["rgba(251,113,133,0.12)", "rgba(251,113,133,1)"], dash: 0.1, gap: 0.05, time: 650, stroke: 0.6 },
  surge: { colour: ["rgba(251,191,36,0.05)", "rgba(251,191,36,0.9)"], dash: 0.25, gap: 0.1, time: 1600, stroke: 0.35 },
  attack: { colour: ["rgba(251,113,133,0.05)", "rgba(251,113,133,1)"], dash: 0.3, gap: 0.08, time: 900, stroke: 0.5 },
} as const;
const arcColour = (a: object) => ARC_STYLE[(a as Arc).kind].colour as unknown as string[];
const arcDash = (a: object) => ARC_STYLE[(a as Arc).kind].dash;
const arcGap = (a: object) => ARC_STYLE[(a as Arc).kind].gap;
const arcTime = (a: object) => ARC_STYLE[(a as Arc).kind].time;
const arcStroke = (a: object) => ARC_STYLE[(a as Arc).kind].stroke;
// Failover legs are often between neighbours (London to Paris): lift them into a visible
// bounce instead of the flat arc their short distance would get. null: scale by distance.
const arcLift = (a: object) => {
  const kind = (a as Arc).kind;
  return kind === "reroute" ? 0.3 : kind === "blocked" ? 0.12 : null;
};
const ringColour = (r: object) => {
  const { colour, beacon, splash } = r as Ring;
  const peak = beacon ? 0.55 : splash ? 0.8 : 1;
  return (t: number) =>
    `${colour}${Math.round((1 - t) * peak * 255).toString(16).padStart(2, "0")}`;
};
// Alarm rings spread wide and fast; beacons stay close and slow; splashes sit between.
const ringRadius = (r: object) => ((r as Ring).beacon ? 2.6 : (r as Ring).splash ? 4.5 : 6);
const ringSpeed = (r: object) => ((r as Ring).beacon ? 1.2 : (r as Ring).splash ? 2.4 : 3);
const ringPeriod = (r: object) => ((r as Ring).beacon ? 2200 : (r as Ring).splash ? 1000 : 700);

// Botnet-like spread of sources around a flooding region, in degrees: fixed, so arcs don't jump.
const SWARM = [
  [0, 0],
  [4, -6],
  [-5, 5],
  [7, 4],
  [-3, -9],
  [2, 10],
];

function useSize(ref: React.RefObject<HTMLDivElement | null>): { width: number; height: number } {
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = element.getBoundingClientRect(); // first size, before any resize
    setSize({ width: Math.round(measure.width), height: Math.round(measure.height) });
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width: Math.round(width), height: Math.round(height) });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

/** A tag's element, made once per id and updated as its note or colour changes. */
function tagFor(cache: Map<string, HTMLDivElement>, tag: Tag): HTMLDivElement {
  let element = cache.get(tag.id);
  if (!element) {
    element = document.createElement("div");
    element.style.cssText =
      "padding: 2px 8px; border-radius: 4px; white-space: nowrap; " +
      "font: 500 11px 'Geist Variable', sans-serif; color: #fafafa; pointer-events: none; " +
      "background: rgba(9, 9, 11, 0.85); border: 1px solid; backdrop-filter: blur(4px);";
    cache.set(tag.id, element);
  }
  element.replaceChildren(document.createTextNode(tag.name));
  if (tag.note) {
    const note = document.createElement("span");
    note.textContent = tag.note;
    note.style.cssText = `margin-left: 6px; font: 600 10px 'Geist Mono Variable', monospace; letter-spacing: 0.06em; color: ${tag.colour};`;
    element.append(note);
  }
  element.style.transform =
    tag.place === "below"
      ? "translate(-50%, 60%)"
      : tag.place === "right"
        ? "translate(14px, -50%)"
        : "translate(-50%, -150%)";
  element.style.borderColor = tag.colour;
  element.style.boxShadow = tag.note ? `0 0 16px ${tag.colour}55` : "none";
  return element;
}

const DEG = Math.PI / 180;

/**
 * A camera view framing every spot: aimed at their centre (averaged on the sphere, so
 * the date line is no problem) and as far out as their spread needs; close for one site.
 */
function framing(spots: { lat: number; lon: number }[]) {
  const v = spots.reduce(
    ([x, y, z], p) => [
      x + Math.cos(p.lat * DEG) * Math.cos(p.lon * DEG),
      y + Math.cos(p.lat * DEG) * Math.sin(p.lon * DEG),
      z + Math.sin(p.lat * DEG),
    ],
    [0, 0, 0],
  );
  const lat = Math.atan2(v[2], Math.hypot(v[0], v[1])) / DEG;
  const lng = Math.atan2(v[1], v[0]) / DEG;
  const spread = Math.max(...spots.map((p) => angleDeg(p, { lat, lon: lng })));
  const altitude = Math.min(2.3, 0.95 + spread / 30);
  // Aim a little south so the overlays at the top don't cover what was hit.
  return { lat: lat - 3 * altitude, lng, altitude };
}

const angleDeg = (a: { lat: number; lon: number }, b: { lat: number; lon: number }) =>
  Math.acos(
    Math.min(
      1,
      Math.sin(a.lat * DEG) * Math.sin(b.lat * DEG) +
        Math.cos(a.lat * DEG) * Math.cos(b.lat * DEG) * Math.cos((a.lon - b.lon) * DEG),
    ),
  ) / DEG;

/**
 * Every server as its own block, side by side on its site's pad: red and tallest where
 * a fault is in effect on it, sky blue while held, white while the agent probes or acts
 * on it, and otherwise the colour of its own readings (taller while down or busy), so
 * a crashed server and the sibling overloaded by its traffic can be told apart.
 */
function serverPoints(
  points: SitePoint[],
  marks: ReturnType<typeof serverMarks>,
  states: Record<string, ServerState>,
): ServerPoint[] {
  return points.flatMap((site) => {
    const servers = [...site.servers].sort();
    const step = SERVER_SPACING / Math.max(0.2, Math.cos(site.lat * DEG));
    const pad: ServerPoint = {
      kind: "pad",
      id: site.id,
      site: site.id,
      lat: site.lat,
      lon: site.lon,
      colour: color(site),
      height: 0,
      label: `${site.name}: ${site.status ? STATUS_LABEL[site.status].toLowerCase() : "no run"}. Click for the site's details.`,
    };
    return [pad, ...servers.map((id, i): ServerPoint => {
      const { mark, detail } = marks[id] ?? { mark: null, detail: "" };
      const own = site.status ? states[id]?.status : undefined;
      const status = own ? SERVER_LABEL[own].toLowerCase() : "no run";
      return {
        kind: "server",
        id,
        site: site.id,
        lat: site.lat,
        lon: site.lon + (i - (servers.length - 1) / 2) * step,
        colour: mark ? MARK_COLOUR[mark] : own ? SERVER_COLOR[own] : color(site),
        height:
          mark === "fault" || own === "down"
            ? BLOCK_HEIGHT.alert
            : own === "busy"
              ? BLOCK_HEIGHT.busy
              : mark === "agent"
                ? BLOCK_HEIGHT.agent
                : BLOCK_HEIGHT.calm,
        label: `${id} · ${site.name}: ${detail || status}. Click for this server's details.`,
      };
    })];
  });
}

/** Arcs, tags and rings for the threats in effect, plus every region's routed traffic. */
/**
 * What a site's own servers say, for its tag: every server down while the site is still
 * announced (its queries fail), or some down with their load landing on the rest.
 */
function serverNotes(
  points: SitePoint[],
  states: Record<string, ServerState>,
): Map<string, { note: string; colour: string; dead: boolean }> {
  const out = new Map<string, { note: string; colour: string; dead: boolean }>();
  for (const site of points) {
    const ids = [...site.servers].sort();
    const down = ids.filter((id) => states[id]?.status === "down");
    if (!down.length) continue;
    if (allDown(site, states)) {
      out.set(site.id, { note: "ALL SERVERS DOWN · QUERIES FAILING", colour: ATTACK, dead: true });
      continue;
    }
    const up = ids.filter((id) => !down.includes(id));
    out.set(site.id, {
      note: `${down.join(", ").toUpperCase()} DOWN · LOAD ON ${up.join(", ").toUpperCase()}`,
      colour: SURGE,
      dead: false,
    });
  }
  return out;
}

function layers(
  points: SitePoint[],
  list: Threat[],
  routes: Hop[],
  holds: HoldView[],
  states: Record<string, ServerState>,
) {
  const arcs: Arc[] = routes.map(({ kind, from, to }) => ({
    kind,
    startLat: from.lat,
    startLng: from.lon,
    endLat: to.lat,
    endLng: to.lon,
  }));
  const rings: Ring[] = [];
  const notes = new Map<string, { note: string; colour: string; place?: Tag["place"] }>();
  // Failover: the site traffic bounces off, and the sites that take it instead.
  // Each gets a splash ring: grey where queries bounce off, blue where they land.
  const splashed = new Set<string>();
  for (const hop of routes) {
    if (hop.kind === "blocked") notes.set(hop.to.id, { note: "WITHDRAWN", colour: REROUTE });
    if (hop.kind === "reroute" && !notes.has(hop.to.id)) {
      notes.set(hop.to.id, { note: "REROUTED HERE", colour: REROUTE, place: "right" });
    }
    if ((hop.kind === "blocked" || hop.kind === "reroute") && !splashed.has(hop.to.id)) {
      splashed.add(hop.to.id);
      const colour = hop.kind === "blocked" ? BOUNCE : REROUTE;
      rings.push({ lat: hop.to.lat, lon: hop.to.lon, colour, splash: true });
    }
  }
  const regionTags: Tag[] = [];
  for (const threat of list) {
    const colour = threat.kind === "benign_surge" ? SURGE : ATTACK;
    const name = (THREAT_LABEL[threat.kind] ?? threat.kind).toUpperCase();
    // A fault on one server names it, so lon-1 and lon-2 can be told apart.
    const onServer = !threat.source && !points.some((p) => p.id === threat.target);
    const label = onServer ? `${name} · ${threat.target.toUpperCase()}` : name;
    for (const id of threat.sites) {
      const site = points.find((p) => p.id === id);
      if (!site) continue;
      const withdrawn = notes.get(id)?.note === "WITHDRAWN";
      if (!notes.has(id) || notes.get(id)?.colour === REROUTE) {
        notes.set(id, { note: withdrawn ? `${label} · WITHDRAWN` : label, colour });
      }
      if (threat.kind !== "benign_surge") rings.push({ lat: site.lat, lon: site.lon, colour });
      if (!threat.source) continue;
      for (const [dLat, dLon] of threat.attack ? SWARM : SWARM.slice(0, 3)) {
        arcs.push({
          kind: threat.attack ? "attack" : "surge",
          startLat: threat.source.lat + dLat,
          startLng: threat.source.lon + dLon,
          endLat: site.lat,
          endLng: site.lon,
        });
      }
    }
    if (threat.source) {
      rings.push({ lat: threat.source.lat, lon: threat.source.lon, colour });
      regionTags.push({
        id: `region:${threat.source.id}`,
        lat: threat.source.lat,
        lon: threat.source.lon,
        name: `${threat.source.name} clients`,
        note: threat.attack ? "ATTACK SOURCE" : "SURGE",
        colour,
        place: "below",
      });
    }
  }
  // What the servers' own readings say: a dead site overrides everything; a partial
  // outage adds where the load went to the fault's name ("SERVER CRASH · OTT-1 · LOAD ON OTT-2").
  for (const [id, server] of serverNotes(points, states)) {
    const site = points.find((p) => p.id === id);
    if (!site) continue;
    const current = notes.get(id);
    if (server.dead) {
      notes.set(id, { note: server.note, colour: server.colour });
      rings.push({ lat: site.lat, lon: site.lon, colour: ATTACK });
    } else if (current && current.colour !== REROUTE) {
      const load = server.note.slice(server.note.indexOf("LOAD ON"));
      notes.set(id, { ...current, note: `${current.note} · ${load}` });
    } else if (!current) {
      notes.set(id, { note: server.note, colour: server.colour });
    }
  }
  // A hold is named on its site, unless something more urgent already is.
  for (const hold of holds) {
    if (notes.has(hold.site)) continue;
    const what = hold.target === hold.site ? "ON HOLD" : `${hold.target.toUpperCase()} ON HOLD`;
    const others = holds.filter((h) => h.site === hold.site && h !== hold).map((h) => h.target);
    notes.set(hold.site, {
      note: others.length ? `${[hold.target, ...others].join(", ").toUpperCase()} ON HOLD` : what,
      colour: HELD,
    });
  }
  // A site alerting with no fault behind it (a false alarm) still pulses.
  for (const p of points) {
    if (p.status === "alert" && !notes.has(p.id)) rings.push({ lat: p.lat, lon: p.lon, colour: ATTACK });
    if (!rings.some((r) => r.lat === p.lat && r.lon === p.lon)) {
      rings.push({ lat: p.lat, lon: p.lon, colour: color(p), beacon: true });
    }
  }
  const siteTags: Tag[] = points
    .filter((p) => notes.has(p.id) || p.status === "alert" || p.status === "watch")
    .map((p) => ({
      id: p.id,
      lat: p.lat,
      lon: p.lon,
      name: p.name,
      note: notes.get(p.id)?.note ?? "",
      colour: notes.get(p.id)?.colour ?? color(p),
      place: notes.get(p.id)?.place,
    }));
  return { arcs, rings, tags: [...siteTags, ...regionTags] };
}

/**
 * The network on a globe: sites coloured by live status, each client region's
 * queries flowing along its anycast route (bouncing off a withdrawn site to the
 * next one), and the faults in effect drawn as ground truth (attack traffic,
 * surges, red rings where something broke). Glows green while all is well.
 */
export function Globe() {
  const container = useRef<HTMLDivElement>(null);
  const globe = useRef<GlobeMethods | undefined>(undefined);
  const [ready, setReady] = useState(false);
  const { width, height } = useSize(container);
  const topology = useConsole((s) => s.topology);
  const sites = useConsole((s) => s.sites);
  const active = useConsole((s) => s.active);
  const live = useConsole((s) => s.phase === "live" || s.phase === "finished");
  const select = useConsole((s) => s.select);
  const holds = useConsole((s) => s.holds);
  const frames = useConsole((s) => s.frames);
  const cursor = useConsole((s) => s.cursor);

  const material = useMemo(
    () => new MeshPhongMaterial({ color: "#0b1018", emissive: "#05070b", shininess: 6 }),
    [],
  );
  useEffect(() => () => material.dispose(), [material]);

  const points: SitePoint[] = useMemo(
    () =>
      (topology?.sites ?? []).map((site) => ({ ...site, status: sites[site.id]?.status ?? null })),
    [topology, sites],
  );
  const list = threats(topology, sites, active);
  const attacked = list.some((t) => t.attack);
  const healthy =
    live && !list.length && points.length > 0 && points.every((p) => p.status === "ok");

  // Each region's queries follow its site order, as the simulator routes them. The layers
  // are rebuilt only when a route, a threat or a status changes, not every tick, so the
  // dashes keep flowing smoothly.
  const serverStates = useConsole((s) => s.servers);
  const routes = live && topology ? hops(topology, sites, serverStates) : [];
  const routeKey = routes.map((h) => `${h.kind}:${h.from.lat},${h.from.lon}>${h.to.id}`).join(",");
  const statuses = points.map((p) => `${p.id}:${p.status}`).join(",");
  const holdKey = holds.map((h) => h.target).join(",");
  const serverKey = Object.entries(serverStates)
    .map(([id, state]) => `${id}:${state.status}`)
    .join(",");
  const key = `${routeKey}|${threatKey(list)}|${statuses}|${holdKey}|${serverKey}`;
  const { arcs, rings, tags } = useMemo(
    () => layers(points, list, routes, holds, serverStates),
    [key], // `key` covers everything the layers depend on
  );
  // Server columns, from the frame shown (live or replayed); rebuilt only when a mark changes.
  const marks = serverMarks(topology, frames, cursor ?? frames.length - 1);
  const servers = useMemo(
    () => serverPoints(points, marks, serverStates),
    [statuses, serverKey, markKey(marks)], // marks and statuses are all the columns depend on
  );
  const tagCache = useRef(new Map<string, HTMLDivElement>());

  // Fly to frame whatever was just hit (with a flood's source and wherever rerouted
  // traffic now lands); drift slowly while the network is calm.
  const shot = useMemo(() => {
    const spots = [
      ...list.flatMap((t) => [
        ...(t.source ? [t.source] : []),
        ...t.sites.flatMap((id) => topology?.sites.find((s) => s.id === id) ?? []),
      ]),
      ...(list.length ? routes.filter((h) => h.kind === "reroute").map((h) => h.to) : []),
    ];
    return spots.length ? framing(spots) : null;
  }, [key]); // `key` covers threats and routes
  const shotKey = shot ? `${shot.lat.toFixed(0)},${shot.lng.toFixed(0)},${shot.altitude.toFixed(1)}` : "";
  const lastShot = useRef("");
  useEffect(() => {
    if (!ready) return;
    const controls = globe.current?.controls() as { autoRotate: boolean; autoRotateSpeed: number };
    if (controls) {
      controls.autoRotate = !shot;
      controls.autoRotateSpeed = 0.35;
    }
    if (shot && shotKey !== lastShot.current) {
      globe.current?.pointOfView(shot, 1600);
    } else if (!shot && lastShot.current) {
      // All clear: pull back out to the whole hemisphere, where the camera already points.
      const { lng } = globe.current?.pointOfView() ?? { lng: -32 };
      globe.current?.pointOfView({ lat: 30, lng, altitude: 2.1 }, 2000);
    }
    lastShot.current = shotKey;
  }, [shotKey, ready]); // `shot` changes exactly when `shotKey` does

  return (
    <div ref={container} className="absolute inset-0" aria-label="Globe of anycast sites">
      {width > 0 && (
        <GlobeGL
          ref={globe}
          width={width}
          height={height}
          backgroundColor="rgba(0,0,0,0)"
          onGlobeReady={() => {
            globe.current?.pointOfView({ lat: 38, lng: -32, altitude: 2.1 }, 0);
            setReady(true);
          }}
          globeMaterial={material}
          showAtmosphere
          atmosphereColor={attacked ? ATTACK_AIR : healthy ? HEALTHY_AIR : CALM_AIR}
          atmosphereAltitude={0.16}
          hexPolygonsData={LAND}
          hexPolygonResolution={3}
          hexPolygonMargin={0.35}
          hexPolygonColor={landColor}
          objectsData={servers}
          objectLat="lat"
          objectLng="lon"
          objectAltitude={groundLevel}
          objectFacesSurfaces={facesUp}
          objectThreeObject={serverModel}
          objectLabel={serverLabel}
          onObjectClick={(p) => select((p as ServerPoint).id)}
          arcsData={arcs}
          arcColor={arcColour}
          arcDashLength={arcDash}
          arcDashGap={arcGap}
          arcDashAnimateTime={arcTime}
          arcStroke={arcStroke}
          arcAltitude={arcLift}
          arcAltitudeAutoScale={0.4}
          arcsTransitionDuration={0}
          htmlElementsData={tags}
          htmlLat="lat"
          htmlLng="lon"
          htmlAltitude={0.1}
          htmlElement={(t) => tagFor(tagCache.current, t as Tag)}
          ringsData={rings}
          ringLat="lat"
          ringLng="lon"
          ringColor={ringColour}
          ringMaxRadius={ringRadius}
          ringPropagationSpeed={ringSpeed}
          ringRepeatPeriod={ringPeriod}
        />
      )}
    </div>
  );
}
