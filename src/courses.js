// Unlike the legacy radial presets, these are straight sections joined by tangent circular arcs.
export const COURSES = {
  Brakepoint: {
    points: [[160, 160], [860, 160], [860, 310], [360, 310], [360, 550], [160, 550]],
    radius: 75, halfWidth: 36,
    zones: [{ name: 'Hairpin approach', from: 0.26, to: 0.48, width: 30, transition: 0.04 }],
    description: 'A long acceleration straight ends in a tight return hairpin.',
  },
  Switchback: {
    points: [[130, 160], [420, 160], [560, 300], [730, 300], [870, 160], [1060, 160], [1060, 600], [130, 600]],
    radius: 80, halfWidth: 36,
    zones: [{ name: 'Narrow esses', from: 0.12, to: 0.42, width: 25, transition: 0.05 }],
    description: 'Alternating esses narrow before a fast outer return.',
  },
  Alpine: {
    points: [[130, 150], [900, 150], [1020, 270], [1020, 530], [880, 650], [620, 650], [620, 440], [390, 440], [390, 650], [130, 650]],
    radius: [100, 100, 85, 75, 65, 58, 70, 80, 85, 90], halfWidth: 35,
    zones: [{ name: 'Low-grip descent', from: 0.3, to: 0.59, width: 28, grip: 0.62, transition: 0.05 }, { name: 'Cold tarmac', from: 0.69, to: 0.88, grip: 0.8, transition: 0.03 }],
    description: 'Decreasing-radius mountain corners and low-grip sectors reward early braking.',
  },
};

export function validateControls(controlPoints, halfWidth, radius, zones) {
  if (!Array.isArray(controlPoints) || controlPoints.length < 4 || controlPoints.length > 64) throw new Error('A circuit needs 4–64 control points.');
  if (!controlPoints.every((p) => p && Number.isFinite(p.x) && Number.isFinite(p.y) && Math.abs(p.x) <= 10000 && Math.abs(p.y) <= 10000)) throw new Error('Control points must have finite x/y coordinates within ±10000.');
  if (!Number.isFinite(halfWidth) || halfWidth < 24 || halfWidth > 80) throw new Error('Circuit half-width must be between 24 and 80 pixels.');
  if (zones.some((z) => z.width !== undefined && (z.width < 22 || z.width > 80))) throw new Error('Surface zone half-width must be between 22 and 80 pixels.');
  const radii = Array.isArray(radius) ? radius : [radius];
  if ((Array.isArray(radius) && radius.length !== controlPoints.length) || !radii.every((r) => Number.isFinite(r) && r >= 50 && r <= 300)) throw new Error('Corner radius must be 50–300 pixels (one radius per control point if an array).');
  const points = controlPoints.map(({ x, y }) => ({ x, y }));
  for (let i = 0; i < points.length; i++) {
    const a = points[i], b = points[(i + 1) % points.length];
    if (Math.hypot(a.x - b.x, a.y - b.y) < 40) throw new Error('Adjacent control points must be at least 40 pixels apart.');
    for (let j = i + 2; j < points.length; j++) {
      if (i === 0 && j === points.length - 1) continue;
      if (segmentGap(a, b, points[j], points[(j + 1) % points.length]).dist < 1e-6) throw new Error('Control polygon self-intersects; move the crossing control points.');
    }
  }
  return points;
}

function segmentGap(a, b, c, d) {
  const dx = b.x - a.x, dy = b.y - a.y, ex = d.x - c.x, ey = d.y - c.y;
  const cross = dx * ey - dy * ex;
  if (Math.abs(cross) > 1e-9) {
    const t = ((c.x - a.x) * ey - (c.y - a.y) * ex) / cross;
    const u = ((c.x - a.x) * dy - (c.y - a.y) * dx) / cross;
    if (t >= 0 && t <= 1 && u >= 0 && u <= 1) return { dist: 0, t, u };
  }
  let best = { dist: Infinity, t: 0, u: 0 };
  const candidate = (p, q, r, swapped, end) => {
    const vx = r.x - q.x, vy = r.y - q.y, len2 = vx * vx + vy * vy;
    const t = Math.max(0, Math.min(1, ((p.x - q.x) * vx + (p.y - q.y) * vy) / len2));
    const dist = Math.hypot(p.x - q.x - t * vx, p.y - q.y - t * vy);
    if (dist < best.dist) best = { dist, t: swapped ? t : end, u: swapped ? end : t };
  };
  candidate(a, c, d, false, 0); candidate(b, c, d, false, 1);
  candidate(c, a, b, true, 0); candidate(d, a, b, true, 1);
  return best;
}

export function validateRoad(segs, length, widthAt, maxWidth) {
  if (length < 1200 || length > 4000) throw new Error(`Circuit length must be 1200–4000 pixels (got ${Math.round(length)}).`);
  for (let i = 0; i < segs.length; i++) {
    const a = segs[i], b = { x: a.x + a.dx, y: a.y + a.dy };
    for (let j = i + 2; j < segs.length; j++) {
      if (i === 0 && j === segs.length - 1) continue;
      const c = segs[j], d = { x: c.x + c.dx, y: c.y + c.dy };
      const near = segmentGap(a, b, c, d);
      if (near.dist >= maxWidth * 2 + 8) continue;
      const sa = a.s + near.t * a.len, sb = c.s + near.u * c.len;
      const gap = Math.min(Math.abs(sb - sa), length - Math.abs(sb - sa));
      if (gap > Math.PI * maxWidth + 10 && near.dist < widthAt(sa) + widthAt(sb) + 8) throw new Error('Nonadjacent road sections overlap or are too close; leave room for both road widths.');
    }
  }
}
