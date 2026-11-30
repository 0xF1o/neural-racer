import { mulberry32 } from './rng.js';
import { COURSES, validateControls, validateRoad } from './courses.js';

const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/** @typedef {{from: number, to: number, width?: number, grip?: number, transition?: number, name?: string}} SurfaceZone */

function surfaceZones(zones) {
  if (!Array.isArray(zones)) throw new Error('Surface zones must be an array.');
  const result = zones.map((zone) => ({ ...zone, transition: zone.transition ?? 0.03 })).sort((a, b) => a.from - b.from);
  for (let i = 0; i < result.length; i++) {
    const z = result[i];
    if (![z.from, z.to, z.transition].every(Number.isFinite) || z.from < 0 || z.to > 1 || z.from >= z.to || z.transition < 0) throw new Error('Surface zones need 0 <= from < to <= 1 and a nonnegative transition.');
    if (i && result[i - 1].to > z.from) throw new Error('Surface zones must not overlap.');
    if (z.width !== undefined && (!Number.isFinite(z.width) || z.width <= 0)) throw new Error('Surface zone width must be a positive half-width.');
    if (z.grip !== undefined && (!Number.isFinite(z.grip) || z.grip <= 0 || z.grip > 2)) throw new Error('Surface zone grip must be in (0, 2].');
    z.transition = Math.min(z.transition, (z.to - z.from) / 2);
  }
  return result;
}

function surfaceValue(zones, length, s, key, base) {
  const t = (((s % length) + length) % length) / length;
  for (const z of zones) {
    if (t < z.from || t > z.to || z[key] === undefined) continue;
    const blend = z.transition ? Math.min(1, (t - z.from) / z.transition, (z.to - t) / z.transition) : 1;
    return base + (z[key] - base) * blend;
  }
  return base;
}

function makeSegs(points, closed = true) {
  const segs = [];
  let s = 0;
  for (let i = 0; i < (closed ? points.length : points.length - 1); i++) {
    const a = points[i], b = points[(i + 1) % points.length];
    const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1e-6;
    segs.push({ x: a.x, y: a.y, dx, dy, len, s, ux: dx / len, uy: dy / len });
    s += len;
  }
  return { segs, length: s };
}

// Star-shaped loop: r as a function of angle, so it can never self-intersect.
function radialPoints({ cx = 500, cy = 360, radius = 235, samples = 720, waves = [] }) {
  const points = [];
  for (let i = 0; i < samples; i++) {
    const t = (i / samples) * TAU;
    const r = radius + waves.reduce((sum, [amp, k, phase = 0]) => sum + amp * Math.cos(k * t + phase), 0);
    points.push({ x: cx + Math.cos(t) * r, y: cy + Math.sin(t) * r });
  }
  return points;
}

// Tightest corner of a closed polyline, by circumradius. Needs points, not a whole Track.
export function minCurveRadius(points) {
  let min = Infinity;
  for (let i = 0; i < points.length; i++) {
    const a = points[(i - 1 + points.length) % points.length], b = points[i], c = points[(i + 1) % points.length];
    const abx = b.x - a.x, aby = b.y - a.y, bcx = c.x - b.x, bcy = c.y - b.y;
    const cross = abx * bcy - aby * bcx;
    const la = Math.hypot(abx, aby), lb = Math.hypot(bcx, bcy), lc = Math.hypot(c.x - a.x, c.y - a.y);
    min = Math.min(min, (la * lb * lc) / (2 * Math.abs(cross) || 1e-9));
  }
  return min;
}

// The centreline is one closed loop plus optional dead-end branches. Sensor distances and wall
// collisions use the union of all ribbons; only the loop counts for lap progress.
export class Track {
  /** @param {{branches?: {x: number, y: number}[][], obstacles?: {x: number, y: number, r: number}[], zones?: SurfaceZone[], name?: string, controlPoints?: {x: number, y: number}[], metadata?: Record<string, any>}} [options] */
  constructor(points, halfWidth, options = {}) {
    const { branches = [], obstacles = [], zones = [], name = '', controlPoints, metadata = {} } = options;
    if (!Number.isFinite(halfWidth) || halfWidth <= 0) throw new Error('Track half-width must be positive.');
    this.points = points;
    this.halfWidth = halfWidth;
    this.paths = [points, ...branches];
    this.obstacles = obstacles;
    this.zones = surfaceZones(zones);
    this.name = name;
    this.controlPoints = controlPoints?.map((p) => ({ ...p }));
    this.metadata = { ...metadata };
    this.maxWidth = Math.max(halfWidth, ...this.zones.map((z) => z.width ?? halfWidth));
    this.variableWidth = this.zones.some((z) => z.width !== undefined && z.width !== halfWidth);
    const { segs, length } = makeSegs(points);
    this.segs = segs;
    this.length = length;
    this.fieldSegs = [this.segs, ...branches.map((path) => makeSegs(path, false).segs)].flat();
    this.reach = this.maxWidth + 120; // the field saturates here; nothing alive needs a farther wall
    this.field = this.#buildField(2);
  }

  static radial(options = {}) {
    return new Track(radialPoints(options), options.halfWidth ?? 45);
  }

  nearest(x, y, hint = -1) {
    const n = this.segs.length;
    const lo = hint < 0 ? 0 : hint - 10;
    const hi = hint < 0 ? n : hint + 11;
    let best = Infinity, bestIndex = 0, bestS = 0;
    for (let k = lo; k < hi; k++) {
      const i = ((k % n) + n) % n;
      const sg = this.segs[i];
      const t = clamp(((x - sg.x) * sg.dx + (y - sg.y) * sg.dy) / (sg.len * sg.len), 0, 1);
      const px = sg.x + sg.dx * t - x, py = sg.y + sg.dy * t - y;
      const d2 = px * px + py * py;
      if (d2 < best) { best = d2; bestIndex = i; bestS = sg.s + sg.len * t; }
    }
    return { dist: Math.sqrt(best), s: bestS, index: bestIndex };
  }

  pointAt(s) {
    const L = this.length;
    s = ((s % L) + L) % L;
    let lo = 0, hi = this.segs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.segs[mid].s <= s) lo = mid; else hi = mid - 1;
    }
    const sg = this.segs[lo];
    const t = (s - sg.s) / sg.len;
    return { x: sg.x + sg.dx * t, y: sg.y + sg.dy * t, angle: Math.atan2(sg.dy, sg.dx) };
  }

  // Zone positions/transition lengths are fractions of a lap; queries use wrapped arc-length.
  // Values ramp linearly from the base surface, plateau, then ramp back at each zone's exit.
  widthAt(s) { return surfaceValue(this.zones, this.length, s, 'width', this.halfWidth); }
  gripAt(s) { return surfaceValue(this.zones, this.length, s, 'grip', 1); }

  fieldAt(x, y) {
    return this.#sampleField(x, y, this.field.data, 1e3);
  }

  // Road only: obstacles remain separate circles. The tapered-ribbon field is a union of
  // inscribed discs, so its clearance is conservative and safe for constant-time ray marching.
  clearanceAt(x, y) {
    return this.variableWidth ? this.#sampleField(x, y, this.field.clearance, -1e3) : this.halfWidth - this.fieldAt(x, y);
  }

  #sampleField(x, y, data, outside) {
    const f = this.field;
    const gx = (x - f.minX) / f.res, gy = (y - f.minY) / f.res;
    if (gx < 0 || gy < 0 || gx >= f.cols - 1 || gy >= f.rows - 1) return outside;
    const x0 = gx | 0, y0 = gy | 0, tx = gx - x0, ty = gy - y0;
    const i = y0 * f.cols + x0;
    const top = data[i] * (1 - tx) + data[i + 1] * tx;
    const bot = data[i + f.cols] * (1 - tx) + data[i + f.cols + 1] * tx;
    return top * (1 - ty) + bot * ty;
  }

  fingerprint() {
    const text = JSON.stringify([this.paths.map((path) => path.map((p) => [p.x, p.y])), this.halfWidth,
      this.zones.map((z) => [z.from, z.to, z.width ?? null, z.grip ?? null, z.transition]),
      this.obstacles.map((o) => [o.x, o.y, o.r]).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2])]);
    let a = 2166136261, b = 2246822507;
    for (let i = 0; i < text.length; i++) { a = Math.imul(a ^ text.charCodeAt(i), 16777619); b = Math.imul(b ^ text.charCodeAt(i), 3266489909); }
    return `track-v2-${(a >>> 0).toString(16).padStart(8, '0')}${(b >>> 0).toString(16).padStart(8, '0')}`;
  }

  bounds() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of this.paths.flat()) {
      minX = Math.min(minX, p.x); minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x); maxY = Math.max(maxY, p.y);
    }
    const pad = this.maxWidth + 20;
    return { minX: minX - pad, minY: minY - pad, width: maxX - minX + pad * 2, height: maxY - minY + pad * 2 };
  }

  // Stamp each segment's distance only inside a band around it instead of scanning the whole grid;
  // on a big maze that is a few hundred thousand samples rather than tens of millions.
  #buildField(res) {
    const b = this.bounds(), reach = this.reach;
    const cols = Math.ceil(b.width / res) + 1;
    const rows = Math.ceil(b.height / res) + 1;
    const data = new Float32Array(cols * rows).fill(reach);
    const clearance = this.variableWidth ? new Float32Array(cols * rows).fill(-reach) : undefined;
    const cuts = this.zones.flatMap((z) => [z.from, z.from + z.transition, z.to - z.transition, z.to]).map((t) => t * this.length);
    const fieldSegs = this.variableWidth ? this.fieldSegs.flatMap((sg, i) => {
      if (i >= this.segs.length) return [{ ...sg, w0: this.halfWidth, w1: this.halfWidth }];
      const steps = [...new Set([sg.s, ...cuts.filter((s) => s > sg.s + 1e-6 && s < sg.s + sg.len - 1e-6), sg.s + sg.len])].sort((a, b) => a - b);
      return steps.slice(1).map((s, j) => {
        const start = steps[j], len = s - start;
        return { x: sg.x + sg.ux * (start - sg.s), y: sg.y + sg.uy * (start - sg.s), dx: sg.ux * len, dy: sg.uy * len, ux: sg.ux, uy: sg.uy, len, s: start,
          w0: this.widthAt(start + 1e-7), w1: this.widthAt(s - 1e-7) };
      });
    }) : this.fieldSegs.map((sg) => ({ ...sg, w0: this.halfWidth, w1: this.halfWidth }));
    for (const sg of fieldSegs) {
      const c0 = Math.max(0, Math.floor((Math.min(sg.x, sg.x + sg.dx) - reach - b.minX) / res));
      const c1 = Math.min(cols - 1, Math.ceil((Math.max(sg.x, sg.x + sg.dx) + reach - b.minX) / res));
      const r0 = Math.max(0, Math.floor((Math.min(sg.y, sg.y + sg.dy) - reach - b.minY) / res));
      const r1 = Math.min(rows - 1, Math.ceil((Math.max(sg.y, sg.y + sg.dy) + reach - b.minY) / res));
      const len2 = sg.len * sg.len;
      const slope = clearance ? (sg.w1 - sg.w0) / sg.len : 0;
      const slopeFactor = Math.abs(slope) < 1 ? slope / Math.sqrt(1 - slope * slope) : 0;
      for (let r = r0; r <= r1; r++) {
        const y = b.minY + r * res;
        for (let c = c0; c <= c1; c++) {
          const x = b.minX + c * res;
          const t = clamp(((x - sg.x) * sg.dx + (y - sg.y) * sg.dy) / len2, 0, 1);
          const px = sg.x + sg.dx * t - x, py = sg.y + sg.dy * t - y;
          const d = Math.sqrt(px * px + py * py);
          const i = r * cols + c;
          if (d < data[i]) data[i] = d;
          if (clearance) {
            const along = (x - sg.x) * sg.ux + (y - sg.y) * sg.uy;
            const across = Math.abs((x - sg.x) * sg.uy - (y - sg.y) * sg.ux);
            const u = Math.abs(slope) < 1 ? clamp(along + slopeFactor * across, 0, sg.len) : slope > 0 ? sg.len : 0;
            const value = sg.w0 + slope * u - Math.hypot(along - u, across);
            if (value > clearance[i]) clearance[i] = value;
          }
        }
      }
    }
    return { minX: b.minX, minY: b.minY, res, cols, rows, data, clearance };
  }
}

// ---- maze tracks: a random spanning-tree maze, closed into one long winding loop ----
const MAZE_DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const MAZE_MIN_CELLS = 10; // shorter than this and the loop is not maze-like
const MAZE_MAX_CELLS = 20; // longer than this and a lap does not fit in the 20s time cap
const MAZE_BRANCH_CELLS = 5; // a dead end is the junction plus up to four cells
const MAZE_BRANCHES = 3;

function treePath(a, b, parent, depth) {
  const head = [], tail = [];
  while (depth[a] > depth[b]) { head.push(a); a = parent[a]; }
  while (depth[b] > depth[a]) { tail.push(b); b = parent[b]; }
  while (a !== b) { head.push(a); tail.push(b); a = parent[a]; b = parent[b]; }
  head.push(a);
  return head.concat(tail.reverse());
}

// Carve a maze, use the tree path between two far-apart adjacent cells as the loop, and the
// remaining subtrees hanging off it as dead ends.
function mazeCells(cols, rows, rng) {
  const n = cols * rows;
  const parent = new Int32Array(n).fill(-1), depth = new Int32Array(n), seen = new Uint8Array(n);
  const stack = [(rng() * n) | 0];
  seen[stack[0]] = 1;
  while (stack.length) {
    const c = stack[stack.length - 1], cx = c % cols, cy = (c / cols) | 0;
    const free = MAZE_DIRS.map(([dx, dy]) => [cx + dx, cy + dy]).filter(([x, y]) => x >= 0 && y >= 0 && x < cols && y < rows && !seen[y * cols + x]);
    if (!free.length) { stack.pop(); continue; }
    const [x, y] = free[(rng() * free.length) | 0], k = y * cols + x;
    seen[k] = 1; parent[k] = c; depth[k] = depth[c] + 1; stack.push(k);
  }

  let best = { score: -1, path: null }, fallback = { score: -1, path: null };
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const u = y * cols + x;
    for (const [dx, dy] of [[1, 0], [0, 1]]) {
      const nx = x + dx, ny = y + dy;
      if (nx >= cols || ny >= rows) continue;
      const path = treePath(u, ny * cols + nx, parent, depth);
      if (path.length > fallback.score) fallback = { score: path.length, path };
      if (path.length >= MAZE_MIN_CELLS && path.length <= MAZE_MAX_CELLS && path.length > best.score) best = { score: path.length, path };
    }
  }
  const cycle = (best.path ?? fallback.path);
  const onCycle = new Uint8Array(n);
  for (const c of cycle) onCycle[c] = 1;

  // Distance (in cells) from the loop, walking only real maze passages.
  const dist = new Int16Array(n).fill(-1);
  const queue = cycle.slice();
  for (const c of queue) dist[c] = 0;
  for (let qi = 0; qi < queue.length; qi++) {
    const c = queue[qi], cx = c % cols, cy = (c / cols) | 0;
    for (const [dx, dy] of MAZE_DIRS) {
      const x = cx + dx, y = cy + dy;
      if (x < 0 || y < 0 || x >= cols || y >= rows) continue;
      const k = y * cols + x;
      if (onCycle[k] || dist[k] >= 0 || (parent[k] !== c && parent[c] !== k)) continue;
      dist[k] = dist[c] + 1; queue.push(k);
    }
  }

  // Every non-loop cell hangs off exactly one loop cell; walk its passage chain to the leaf.
  const branches = [];
  for (const c of cycle) {
    const cx = c % cols, cy = (c / cols) | 0;
    for (const [dx, dy] of MAZE_DIRS) {
      const x = cx + dx, y = cy + dy;
      if (x < 0 || y < 0 || x >= cols || y >= rows) continue;
      const k = y * cols + x;
      if (onCycle[k] || dist[k] !== 1 || !(parent[k] === c || parent[c] === k)) continue;
      const path = [c, k];
      let cur = k, prev = c;
      while (path.length < MAZE_BRANCH_CELLS) {
        const ux = cur % cols, uy = (cur / cols) | 0;
        let next = -1;
        for (const [ex, ey] of MAZE_DIRS) {
          const nx = ux + ex, ny = uy + ey;
          if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
          const q = ny * cols + nx;
          if (q === prev || onCycle[q] || (parent[q] !== cur && parent[cur] !== q)) continue;
          if (next < 0 || dist[q] > dist[next]) next = q;
        }
        if (next < 0) break;
        prev = cur; cur = next; path.push(cur);
      }
      branches.push(path);
    }
  }
  branches.sort((a, b) => b.length - a.length);
  return { cycle, branches: branches.slice(0, MAZE_BRANCHES) };
}

// Collapse collinear grid points, then replace every 90-degree corner with a circular arc.
function roundCorners(points, radius, closed) {
  const pts = [];
  for (let i = 0; i < points.length; i++) {
    const a = points[(i - 1 + points.length) % points.length], b = points[i], c = points[(i + 1) % points.length];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if ((!closed && (i === 0 || i === points.length - 1)) || cross !== 0) pts.push(b);
  }
  const n = pts.length, out = [];
  for (let i = 0; i < n; i++) {
    const b = pts[i];
    if (!closed && (i === 0 || i === n - 1)) { out.push(b); continue; }
    const a = pts[(i - 1 + n) % n], c = pts[(i + 1) % n];
    const l1 = Math.hypot(b.x - a.x, b.y - a.y), l2 = Math.hypot(c.x - b.x, c.y - b.y);
    const d1x = (b.x - a.x) / l1, d1y = (b.y - a.y) / l1, d2x = (c.x - b.x) / l2, d2y = (c.y - b.y) / l2;
    const cross = d1x * d2y - d1y * d2x;
    const turn = Math.acos(clamp(d1x * d2x + d1y * d2y, -1, 1));
    if (cross === 0 || turn < 1e-3) { out.push(b); continue; }
    const cornerRadius = Array.isArray(radius) ? radius[points.indexOf(b)] : radius;
    const t = Math.min(cornerRadius * Math.tan(turn / 2), l1 * 0.45, l2 * 0.45);
    const r = t / Math.tan(turn / 2);
    const p1x = b.x - d1x * t, p1y = b.y - d1y * t;
    const cx = p1x - Math.sign(cross) * d1y * r, cy = p1y + Math.sign(cross) * d1x * r;
    const a0 = Math.atan2(p1y - cy, p1x - cx);
    const a1 = Math.atan2(b.y + d2y * t - cy, b.x + d2x * t - cx);
    let sweep = a1 - a0;
    while (sweep > Math.PI) sweep -= TAU;
    while (sweep < -Math.PI) sweep += TAU;
    const steps = Math.max(2, Math.ceil((Math.abs(sweep) * r) / 8));
    for (let k = 0; k <= steps; k++) {
      const ang = a0 + (sweep * k) / steps;
      out.push({ x: cx + Math.cos(ang) * r, y: cy + Math.sin(ang) * r });
    }
  }
  return out;
}

function mazeTrack({ cols, rows, spacing, radius, seed, halfWidth }) {
  const { cycle, branches } = mazeCells(cols, rows, mulberry32(seed));
  const cell = (id) => ({ x: spacing + (id % cols) * spacing, y: spacing + ((id / cols) | 0) * spacing });
  return new Track(roundCorners(cycle.map(cell), radius, true), halfWidth, {
    branches: branches.map((path) => roundCorners(path.map(cell), radius, false)),
  });
}

// Validation happens before allocating either field; invalid edits never produce a fallback loop.
/** @param {{halfWidth?: number, radius?: number | number[], zones?: SurfaceZone[], name?: string, obstacles?: {x: number, y: number, r: number}[]}} [options] */
export function editableTrack(controlPoints, options = {}) {
  let { halfWidth = 34, radius = 75, zones = [], name = 'Custom', obstacles = [] } = options;
  zones = surfaceZones(zones);
  const controls = validateControls(controlPoints, halfWidth, radius, zones);
  const points = roundCorners(controls, radius, true);
  const { segs, length } = makeSegs(points);
  const maxWidth = Math.max(halfWidth, ...zones.map((z) => z.width ?? halfWidth));
  const minRadius = Math.max(50, maxWidth * 1.35);
  if (minCurveRadius(points) < minRadius - 1e-6) throw new Error(`Corners are too tight for this road; minimum viable radius is ${Math.round(minRadius)} pixels. Move controls farther apart or increase the radius.`);
  validateRoad(segs, length, (s) => surfaceValue(zones, length, s, 'width', halfWidth), maxWidth);
  if (!Array.isArray(obstacles) || !obstacles.every((o) => [o.x, o.y, o.r].every(Number.isFinite) && o.r > 0)) throw new Error('Obstacles need finite x/y and a positive radius r.');
  return new Track(points, halfWidth, { zones, name, obstacles: obstacles.map((o) => ({ ...o })), controlPoints: controls,
    metadata: { kind: 'rounded', radius: Array.isArray(radius) ? [...radius] : radius } });
}

function courseTrack(name) {
  const course = COURSES[name];
  const track = editableTrack(course.points.map(([x, y]) => ({ x, y })), { ...course, name });
  track.metadata.description = course.description;
  return track;
}

// Affine variations preserve each circuit's useful straight/complex geometry rather than
// re-rolling radial harmonics. The same seed (number/string), or seeded RNG, reproduces a course.
/** @param {number | string | (() => number)} [seedOrRng] */
export function randomChallenge(seedOrRng = Math.random) {
  let seed = seedOrRng;
  if (typeof seed === 'string') {
    let hash = 2166136261;
    for (let i = 0; i < seed.length; i++) hash = Math.imul(hash ^ seed.charCodeAt(i), 16777619);
    seed = hash >>> 0;
  }
  if (typeof seed !== 'function' && !Number.isFinite(seed)) throw new Error('Challenge seed must be a finite number, string, or RNG function.');
  const source = typeof seed === 'function' ? seed : mulberry32(seed);
  const rng = () => {
    const value = source();
    if (!Number.isFinite(value) || value < 0 || value >= 1) throw new Error('Challenge RNG must return a value in [0, 1).');
    return value;
  };
  const names = Object.keys(COURSES), layout = names[Math.floor(rng() * names.length)], course = COURSES[layout];
  const sx = 0.96 + rng() * 0.12, sy = 0.96 + rng() * 0.12, shear = (rng() - 0.5) * 0.05;
  const angle = rng() * TAU, cos = Math.cos(angle), sin = Math.sin(angle), mirror = rng() < 0.5 ? -1 : 1;
  const points = course.points.map(([x, y]) => {
    const px = (x - 580) * sx * mirror + (y - 370) * shear, py = (y - 370) * sy;
    return { x: 580 + px * cos - py * sin, y: 370 + px * sin + py * cos };
  });
  const scale = Math.min(sx, sy), halfWidth = 32 + rng() * 4;
  const radius = Array.isArray(course.radius) ? course.radius.map((r) => r * scale) : course.radius * scale;
  const zones = course.zones.map((z) => ({ ...z, ...(z.width === undefined ? {} : { width: Math.max(24, z.width + (rng() - 0.5) * 3) }),
    ...(z.grip === undefined ? {} : { grip: clamp(z.grip + (rng() - 0.5) * 0.16, 0.5, 1) }) }));
  const track = editableTrack(points, { halfWidth, radius, zones, name: 'Challenge' });
  track.metadata.layout = layout;
  return track;
}

// Star-shaped loops (r as a function of angle), so they can never self-intersect.
const SHAPE = { cx: 500, cy: 360, radius: 235, samples: 720 };
const PRESETS = {
  Speedway: { halfWidth: 44, waves: [[22, 2, 0.0]] },
  Serpent: { halfWidth: 34, waves: [[45, 2, 0.5], [18, 3, 2.0]] },
  Twister: { halfWidth: 30, waves: [[38, 3, 1.0], [16, 4, 2.2]] },
  Hairpins: { halfWidth: 30, waves: [[58, 2, 1.2], [26, 3, 0.3]] },
  // Wide and round: nothing to steer around, so it is the one track about throttle only.
  Orbit: { halfWidth: 40, waves: [[10, 2, 0]] },
  // Gentle corners but a narrow ribbon: precision without the tight turns.
  Corridor: { halfWidth: 30, waves: [[28, 2, 0.2]] },
  // Three harmonics, so the corners are all different sizes rather than one repeated bend.
  'Grand Prix': { halfWidth: 34, waves: [[30, 2, 0.9], [16, 3, 2.4], [8, 5, 0.6]] },
  // A pure four-lobe slalom: same corner over and over, so a rhythm can be learned.
  Slalom: { halfWidth: 30, waves: [[26, 4, 0.7]] },
  // The only self-intersecting track: both passes meet at the centre, so a car that turns hard
  // there can skip a whole lobe (half a lap). That shortcut is the point of this one.
  'Figure 8': { halfWidth: 34, fig8: { ax: 300, by: 190 } },
  Labyrinth: { halfWidth: 32, maze: { cols: 7, rows: 5, spacing: 175, radius: 72, seed: 3 } },
  Catacombs: { halfWidth: 30, maze: { cols: 9, rows: 6, spacing: 160, radius: 65, seed: 11 } },
  Gauntlet: {
    halfWidth: 48,
    waves: [[20, 2, 0]],
    obstacles: [{ at: 0.22, side: -1, radius: 14 }, { at: 0.4, side: 1, radius: 14 }, { at: 0.58, side: -1, radius: 14 }],
  },
  // Same idea as Gauntlet but every corner has something in it.
  Pinball: {
    halfWidth: 44,
    waves: [[22, 2, 0.3]],
    obstacles: [
      { at: 0.12, side: -1, radius: 14 }, { at: 0.24, side: 1, radius: 12 }, { at: 0.36, side: -1, radius: 13 },
      { at: 0.48, side: 1, radius: 14 }, { at: 0.6, side: -1, radius: 12 }, { at: 0.72, side: 1, radius: 13 },
      { at: 0.84, side: -1, radius: 14 },
    ],
  },
};
export const TRACK_NAMES = [...Object.keys(PRESETS), 'Random', ...Object.keys(COURSES), 'Challenge'];
const MIN_TURN_RADIUS = 90; // tighter than this and the cars cannot make the corner

// Random loops are re-rolled until the tightest corner is drivable. Amplitudes are picked from a
// curvature budget (sum of amp*k^2), which is what actually controls how sharp a loop gets.
function randomPreset(rng) {
  let best = null, bestRadius = 0;
  for (let attempt = 0; attempt < 20; attempt++) {
    const ks = Array.from({ length: 2 + ((rng() * 2) | 0) }, (_, i) => i + 2 + ((rng() * 2) | 0));
    const shares = ks.map(() => 0.2 + rng());
    const total = shares.reduce((a, b) => a + b, 0);
    const budget = 380 + rng() * 180;
    const waves = ks.map((k, i) => [(shares[i] / total) * budget / (k * k), k, rng() * Math.PI * 2]);
    const preset = { halfWidth: 32 + Math.round(rng() * 10), waves };
    const radius = minCurveRadius(radialPoints({ ...SHAPE, ...preset }));
    if (radius > bestRadius) { best = preset; bestRadius = radius; }
    if (radius >= MIN_TURN_RADIUS) break;
  }
  return best;
}

// Figure-eight (Lissajous x = sin t, y = sin 2t): the only shape that crosses itself.
function figure8Points({ ax, by, cx = 500, cy = 360, samples = 720 }) {
  return Array.from({ length: samples }, (_, i) => {
    const t = Math.PI / 2 + (i / samples) * TAU; // start on a lobe tip, not in the crossing
    return { x: cx + ax * Math.sin(t), y: cy + by * Math.sin(2 * t) };
  });
}

function placeObstacles(track, specs) {
  return specs.map(({ at = 0.5, side = 0, radius = 14 }) => {
    const p = track.pointAt(at * track.length);
    const off = side * (track.halfWidth - radius - 18); // leave a car-sized gap on the far side
    return { x: p.x - Math.sin(p.angle) * off, y: p.y + Math.cos(p.angle) * off, r: radius };
  });
}

export function makeTrack(name = 'Serpent', rng = Math.random) {
  if (name === 'Challenge') return randomChallenge(rng);
  if (COURSES[name]) return courseTrack(name);
  const preset = PRESETS[name] ?? randomPreset(rng);
  if (preset.maze) {
    const track = mazeTrack({ ...preset.maze, halfWidth: preset.halfWidth });
    track.name = name;
    return track;
  }
  const track = preset.fig8
    ? new Track(figure8Points(preset.fig8), preset.halfWidth)
    : new Track(radialPoints({ ...SHAPE, ...preset }), preset.halfWidth);
  track.obstacles = placeObstacles(track, preset.obstacles ?? []);
  track.name = PRESETS[name] ? name : 'Random';
  return track;
}

export const defaultTrack = () => makeTrack();
