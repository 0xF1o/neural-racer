import { CAR } from './car.js';

// Plain hex keeps every canvas backend happy (some ignore hsl()).
const CAR_COLORS = ['#ff6b6b', '#ffd166', '#4ecdc4', '#a78bfa', '#f472b6', '#7fd4ff', '#9ae66e', '#ff9f43'];

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.cells = [];
    /** @type {import('./car.js').Car | null} */
    this.selected = null;
    this.options = { trails: true, ghost: true, heatmap: false };
    this.resize();
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.floor(window.innerWidth * dpr);
    this.canvas.height = Math.floor(window.innerHeight * dpr);
    const panel = document.getElementById('left'); // keep the tracks out from under the HUD
    this.gutter = panel ? (panel.getBoundingClientRect().right + 12) * dpr : 0;
    this.bottom = 70 * dpr; // and above the speed controls
  }

  // One cell per track, in as many columns as keeps the cells roughly square.
  #layout(tracks) {
    const { canvas } = this;
    const cols = tracks.length <= 3 ? tracks.length : Math.ceil(Math.sqrt(tracks.length));
    const rows = Math.ceil(tracks.length / cols);
    const left = Math.min(this.gutter, canvas.width * 0.4);
    const cw = (canvas.width - left) / cols, ch = (canvas.height - this.bottom) / rows;
    return tracks.map((track, i) => {
      const b = track.bounds();
      const scale = Math.min(cw / b.width, ch / b.height) * 0.92;
      const x = left + (i % cols) * cw, y = Math.floor(i / cols) * ch;
      return {
        track, index: i, x, y, w: cw, h: ch, scale,
        offsetX: x + (cw - b.width * scale) / 2 - b.minX * scale,
        offsetY: y + (ch - b.height * scale) / 2 - b.minY * scale,
      };
    });
  }

  draw(sim) {
    const { ctx, canvas } = this;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#070a12';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    this.cells = this.#layout(sim.tracks);
    const leaders = sim.leaders();
    for (const cell of this.cells) {
      ctx.setTransform(cell.scale, 0, 0, cell.scale, cell.offsetX, cell.offsetY);
      this.#drawTrack(cell.track);
      const key = cell.track.fingerprint();
      if (this.options.heatmap) this.#drawCrashes(sim.crashes?.get(key) ?? []);
      if (this.options.ghost) this.#drawGhost(sim.ghosts?.get(key), sim.time);
      if (this.options.trails) this.#drawTrail(this.selected?.track === cell.track ? this.selected : leaders[cell.index]);
      this.#drawCars(sim.carsOn(cell.index), leaders[cell.index], this.selected);
      ctx.fillStyle = '#7f93b8';
      ctx.font = '12px monospace';
      const start = cell.track.pointAt(0);
      ctx.fillText(cell.track.name ?? 'Circuit', start.x + 12, start.y - cell.track.halfWidth - 14);
    }
  }

  // Nearest alive car to a screen point, or null if the click was empty space.
  pick(clientX, clientY, sim, radius = 18) {
    const { canvas } = this;
    const dpr = canvas.width / (canvas.clientWidth || 1);
    const px = clientX * dpr, py = clientY * dpr;
    const cell = this.cells.find((c) => px >= c.x && px < c.x + c.w && py >= c.y && py < c.y + c.h);
    if (!cell) return null;
    const x = (px - cell.offsetX) / cell.scale, y = (py - cell.offsetY) / cell.scale;
    let best = null, bestD = (radius / cell.scale) ** 2;
    for (const car of sim.carsOn(cell.index)) {
      if (!car.alive) continue;
      const d = (car.x - x) ** 2 + (car.y - y) ** 2;
      if (d < bestD) { bestD = d; best = car; }
    }
    return best;
  }

  #tracePath(pts, closed = true) {
    const { ctx } = this;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    if (closed) ctx.closePath();
  }

  // Every path is stroked once per layer so branches merge into the loop without dark seams.
  #strokePaths(track, closed) {
    const { ctx } = this;
    for (const pts of track.paths) {
      this.#tracePath(pts, closed && pts === track.points);
      ctx.stroke();
    }
  }

  #drawTrack(track) {
    const { ctx } = this;
    const hw = track.halfWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    /** @type {[string, number][]} */
    const roadLayers = [['#101a30', hw * 2 + 18], ['#3a5a9a', hw * 2 + 6], ['#10161f', hw * 2]];
    for (const [color, width] of roadLayers) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (track.zones?.some((zone) => zone.width !== undefined)) {
        for (const sg of track.segs) {
          ctx.beginPath();
          ctx.moveTo(sg.x, sg.y);
          ctx.lineTo(sg.x + sg.dx, sg.y + sg.dy);
          ctx.lineWidth = track.widthAt(sg.s) * 2 + width - hw * 2;
          ctx.stroke();
        }
      } else this.#strokePaths(track, true);
    }

    for (const sg of track.segs) {
      if (track.gripAt(sg.s) >= 0.99) continue;
      ctx.beginPath();
      ctx.moveTo(sg.x, sg.y);
      ctx.lineTo(sg.x + sg.dx, sg.y + sg.dy);
      ctx.strokeStyle = '#183d4b';
      ctx.lineWidth = Math.max(2, track.widthAt(sg.s) * 2 - 4);
      ctx.stroke();
    }

    ctx.setLineDash([5, 16]);
    ctx.strokeStyle = 'rgba(160, 200, 255, 0.12)';
    ctx.lineWidth = 1.5;
    this.#strokePaths(track, true);
    ctx.setLineDash([]);

    for (const o of track.obstacles) {
      ctx.beginPath();
      ctx.arc(o.x, o.y, o.r, 0, Math.PI * 2);
      ctx.fillStyle = '#3a2418';
      ctx.fill();
      ctx.strokeStyle = '#ff9f43';
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(o.x - o.r * 0.3, o.y - o.r * 0.3, o.r * 0.35, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 200, 140, 0.35)';
      ctx.fill();
    }

    const start = track.pointAt(0);
    const ux = Math.cos(start.angle), uy = Math.sin(start.angle);
    const nx = -uy, ny = ux;
    const cells = 8, cell = (hw * 2) / cells, half = 3;
    const quad = (along, across) => [start.x + ux * along + nx * across, start.y + uy * along + ny * across];
    for (let i = 0; i < cells; i++) {
      const a = -hw + i * cell, b = a + cell;
      const pts = [quad(-half, a), quad(half, a), quad(half, b), quad(-half, b)];
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (const [x, y] of pts.slice(1)) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.fillStyle = i % 2 ? '#e8f0ff' : '#141b28';
      ctx.fill();
    }
  }

  #drawCrashes(crashes) {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(255, 80, 65, 0.12)';
    for (const crash of crashes) {
      ctx.beginPath();
      ctx.arc(crash.x, crash.y, 13, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  #drawTrail(car) {
    if (!car) return;
    const ctx = this.ctx, points = car.trail;
    ctx.lineWidth = 2.5;
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      ctx.strokeStyle = b.brake > 0.1 ? '#ff7a7a' : `hsl(${45 + b.speed / CAR.maxSpeed * 145}, 80%, 65%)`;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }

  #drawGhost(ghost, time) {
    if (!ghost?.trail.length) return;
    const ctx = this.ctx, points = ghost.trail;
    ctx.strokeStyle = 'rgba(255, 209, 102, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 8]);
    ctx.beginPath();
    points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.stroke();
    ctx.setLineDash([]);
    let i = points.findIndex((p) => p.time >= time);
    if (i < 0) i = points.length - 1;
    const b = points[i], a = points[Math.max(0, i - 1)];
    const t = Math.max(0, Math.min(1, (time - a.time) / Math.max(0.001, b.time - a.time)));
    ctx.beginPath();
    ctx.arc(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, 8, 0, Math.PI * 2);
    ctx.strokeStyle = '#ffd166';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  #drawCars(cars, leader, selected) {
    const { ctx } = this;

    if (leader && leader.alive) {
      ctx.strokeStyle = 'rgba(180, 220, 255, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < CAR.sensorAngles.length; i++) {
        const a = leader.angle + CAR.sensorAngles[i];
        const d = leader.sensors[i] * CAR.sensorMax;
        ctx.moveTo(leader.x, leader.y);
        ctx.lineTo(leader.x + Math.cos(a) * d, leader.y + Math.sin(a) * d);
      }
      ctx.stroke();
    }

    for (let i = 0; i < cars.length; i++) {
      const car = cars[i];
      if (!car.alive) continue;
      const cos = Math.cos(car.angle), sin = Math.sin(car.angle);
      const at = (fx, fy) => [car.x + fx * cos - fy * sin, car.y + fx * sin + fy * cos];
      ctx.beginPath();
      const [[x0, y0], [x1, y1], [x2, y2]] = [[12, 0], [-9, -7], [-9, 7]].map(([fx, fy]) => at(fx, fy));
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.closePath();
      ctx.fillStyle = CAR_COLORS[(car.net.kind === 'neat' ? car.net.species : i) % CAR_COLORS.length];
      ctx.fill();
      if (car === leader || car === selected) {
        ctx.strokeStyle = car === selected ? '#ffd166' : '#ffffff';
        ctx.lineWidth = car === selected ? 2.2 : 1.6;
        ctx.stroke();
      }
    }
  }
}
