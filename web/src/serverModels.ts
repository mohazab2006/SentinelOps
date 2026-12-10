import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  EdgesGeometry,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshPhongMaterial,
  type Object3D,
} from "three";

/**
 * 3D models for the globe's objects layer: each server as a glowing block (a rack
 * unit seen from above, standing on the ground) and each site as a hexagonal pad under
 * its servers. Units are globe.gl's: the globe's radius is 100, so 1 unit is about
 * 0.57 degrees on the ground. With the objects layer's "faces surface" setting, an
 * object's +Z axis points straight up out of the globe.
 */

/** A server block's footprint, in globe units (about 0.95 degrees square). */
export const BLOCK_WIDTH = 1.65;

/** How tall a block stands, by how urgent it is. */
export const BLOCK_HEIGHT = { calm: 2.6, agent: 3.4, busy: 4.4, alert: 5.8 } as const;

/** A site pad's radius, in globe units: wide enough to sit under both servers. */
export const PAD_RADIUS = 2.35;

// Geometries and materials are shared by colour and size, so rebuilding the layer
// when a status changes reuses them instead of leaking a new set every time.
const boxes = new Map<string, BoxGeometry>();
const edges = new Map<string, EdgesGeometry>();
const bodies = new Map<string, MeshPhongMaterial>();
const lines = new Map<string, LineBasicMaterial>();
const caps = new Map<string, MeshPhongMaterial>();
const pads = new Map<string, MeshPhongMaterial>();
let padGeometry: CylinderGeometry | null = null;

function cached<T>(map: Map<string, T>, key: string, make: () => T): T {
  let value = map.get(key);
  if (value === undefined) {
    value = make();
    map.set(key, value);
  }
  return value;
}

function box(width: number, height: number): BoxGeometry {
  return cached(boxes, `${width}x${height}`, () => {
    const geometry = new BoxGeometry(width, width, height);
    geometry.translate(0, 0, height / 2); // stand on the ground instead of sinking into it
    return geometry;
  });
}

/**
 * One server: a dark body tinted with its status colour, bright edges in that colour,
 * and a lit top plate, so it reads from far away and its status is clear at a glance.
 */
export function serverBlock(colour: string, height: number): Object3D {
  const group = new Group();
  const geometry = box(BLOCK_WIDTH, height);
  const body = cached(
    bodies,
    colour,
    () =>
      new MeshPhongMaterial({
        color: new Color(colour).multiplyScalar(0.28),
        emissive: new Color(colour),
        emissiveIntensity: 0.22,
        shininess: 40,
      }),
  );
  group.add(new Mesh(geometry, body));
  const outline = cached(edges, `${BLOCK_WIDTH}x${height}`, () => new EdgesGeometry(geometry));
  const line = cached(lines, colour, () => new LineBasicMaterial({ color: colour }));
  group.add(new LineSegments(outline, line));
  const cap = new Mesh(
    box(BLOCK_WIDTH * 0.8, 0.12),
    cached(
      caps,
      colour,
      () => new MeshPhongMaterial({ color: colour, emissive: new Color(colour), emissiveIntensity: 0.9 }),
    ),
  );
  cap.position.z = height + 0.01;
  group.add(cap);
  return group;
}

/** A site's base: a flat, faintly lit hexagon in the site's status colour. */
export function sitePad(colour: string): Object3D {
  padGeometry ??= (() => {
    const geometry = new CylinderGeometry(PAD_RADIUS, PAD_RADIUS, 0.25, 6);
    geometry.rotateX(Math.PI / 2); // the cylinder's axis is Y; stand it along Z (up)
    geometry.translate(0, 0, 0.125);
    return geometry;
  })();
  const material = cached(
    pads,
    colour,
    () =>
      new MeshPhongMaterial({
        color: new Color(colour).multiplyScalar(0.25),
        emissive: new Color(colour),
        emissiveIntensity: 0.12,
        transparent: true,
        opacity: 0.85,
      }),
  );
  return new Mesh(padGeometry, material);
}
