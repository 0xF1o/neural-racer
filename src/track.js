const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function makeSegs(points) {
  const segs = [];
  let s = 0;
  for (let i = 0; i < points.length; i++) {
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

// Star-shaped loop: guaranteed not to self-intersect.
export class Track {
  constructor(points, halfWidth) {
    this.points = points;
    this.halfWidth = halfWidth;
    ({ segs: this.segs, length: this.length } = makeSegs(points));
    this.coarse = makeSegs(points.filter((_, i) => i % 4 === 0)).segs;
    this.field = this.#buildField(4);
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

  fieldAt(x, y) {
    const f = this.field;
    const gx = (x - f.minX) / f.res, gy = (y - f.minY) / f.res;
    if (gx < 0 || gy < 0 || gx >= f.cols - 1 || gy >= f.rows - 1) return 1e3;
    const x0 = gx | 0, y0 = gy | 0, tx = gx - x0, ty = gy - y0;
    const i = y0 * f.cols + x0;
    const top = f.data[i] * (1 - tx) + f.data[i + 1] * tx;
    const bot = f.data[i + f.cols] * (1 - tx) + f.data[i + f.cols + 1] * tx;
    return top * (1 - ty) + bot * ty;
  }

  bounds() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of this.points) {
      minX = Math.min(minX, p.x); minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x); maxY = Math.max(maxY, p.y);
    }
    const pad = this.halfWidth + 20;
    return { minX: minX - pad, minY: minY - pad, width: maxX - minX + pad * 2, height: maxY - minY + pad * 2 };
  }

  #buildField(res) {
    const b = this.bounds();
    const cols = Math.ceil(b.width / res) + 1;
    const rows = Math.ceil(b.height / res) + 1;
    const data = new Float32Array(cols * rows);
    const segs = this.coarse;
    for (let r = 0; r < rows; r++) {
      const y = b.minY + r * res;
      for (let c = 0; c < cols; c++) {
        const x = b.minX + c * res;
        let best = Infinity;
        for (let k = 0; k < segs.length; k++) {
          const sg = segs[k];
          const t = clamp(((x - sg.x) * sg.dx + (y - sg.y) * sg.dy) / (sg.len * sg.len), 0, 1);
          const px = sg.x + sg.dx * t - x, py = sg.y + sg.dy * t - y;
          const d2 = px * px + py * py;
          if (d2 < best) best = d2;
        }
        data[r * cols + c] = Math.sqrt(best);
      }
    }
    return { minX: b.minX, minY: b.minY, res, cols, rows, data };
  }
}

// Star-shaped loops (r as a function of angle), so they can never self-intersect.
const SHAPE = { cx: 500, cy: 360, radius: 235, samples: 720 };
const PRESETS = {
  Speedway: { halfWidth: 44, waves: [[22, 2, 0.0]] },
  Serpent: { halfWidth: 34, waves: [[45, 2, 0.5], [18, 3, 2.0]] },
  Twister: { halfWidth: 30, waves: [[38, 3, 1.0], [16, 4, 2.2]] },
  Hairpins: { halfWidth: 30, waves: [[58, 2, 1.2], [26, 3, 0.3]] },
  // The only self-intersecting track: both passes meet at the centre, so a car that turns hard
  // there can skip a whole lobe (half a lap). That shortcut is the point of this one.
  'Figure 8': { halfWidth: 34, fig8: { ax: 300, by: 190 } },
};
export const TRACK_NAMES = [...Object.keys(PRESETS), 'Random'];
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

export function makeTrack(name = 'Serpent', rng = Math.random) {
  const preset = PRESETS[name] ?? randomPreset(rng);
  if (preset.fig8) return new Track(figure8Points(preset.fig8), preset.halfWidth);
  return Track.radial({ ...SHAPE, ...preset });
}

export const defaultTrack = () => makeTrack();
