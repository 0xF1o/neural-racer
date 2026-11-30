import { editableTrack } from './track.js';
import { readStorage, reportError, writeStorage } from './storage.js';

const KEY = 'neural-racer-circuit-v1';
const DEFAULT_POINTS = [{ x: 180, y: 120 }, { x: 640, y: 100 }, { x: 780, y: 220 }, { x: 740, y: 420 }, { x: 480, y: 490 }, { x: 200, y: 450 }, { x: 100, y: 280 }];

export class TrackEditor {
  constructor(dialog, onApply) {
    this.dialog = dialog;
    this.onApply = onApply;
    this.canvas = /** @type {HTMLCanvasElement} */ (dialog.querySelector('canvas'));
    this.ctx = this.canvas.getContext('2d');
    this.widthInput = /** @type {HTMLInputElement} */ (dialog.querySelector('#editor-width'));
    this.gripInput = /** @type {HTMLSelectElement} */ (dialog.querySelector('#editor-grip'));
    this.status = dialog.querySelector('#editor-status');
    this.points = DEFAULT_POINTS.map((p) => ({ ...p }));
    this.drag = -1;
    this.saved = null;
    const stored = readStorage(KEY);
    if (stored) {
      try {
        this.saved = editableTrack(stored.points, stored.options);
        this.points = stored.points;
        this.widthInput.value = String(stored.options.halfWidth);
        this.gripInput.value = String(stored.options.zones?.[0]?.grip ?? 1);
      } catch (error) {
        reportError('Saved custom circuit is invalid; open the editor to replace it.', error);
      }
    }
    this.canvas.addEventListener('pointerdown', (event) => {
      const p = this.#point(event);
      this.drag = this.points.findIndex((q) => Math.hypot(p.x - q.x, p.y - q.y) < 18);
      if (this.drag < 0 && this.points.length < 24) { this.points.push(p); this.drag = this.points.length - 1; }
      this.canvas.setPointerCapture(event.pointerId);
      this.draw();
    });
    this.canvas.addEventListener('pointermove', (event) => {
      if (this.drag < 0) return;
      this.points[this.drag] = this.#point(event);
      this.draw();
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) this.canvas.addEventListener(type, () => { this.drag = -1; });
    this.canvas.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      const p = this.#point(event), i = this.points.findIndex((q) => Math.hypot(p.x - q.x, p.y - q.y) < 18);
      if (i >= 0) this.points.splice(i, 1);
      this.draw();
    });
    dialog.querySelector('#editor-reset').addEventListener('click', () => { this.points = DEFAULT_POINTS.map((p) => ({ ...p })); this.draw(); });
    dialog.querySelector('#editor-undo').addEventListener('click', () => { this.points.pop(); this.draw(); });
    dialog.querySelector('#editor-apply').addEventListener('click', () => this.apply());
    dialog.querySelector('#editor-close').addEventListener('click', () => dialog.close());
    this.widthInput.addEventListener('input', () => this.draw());
  }

  #point(event) {
    const r = this.canvas.getBoundingClientRect();
    return { x: Math.max(40, Math.min(860, (event.clientX - r.left) * 900 / r.width)), y: Math.max(40, Math.min(510, (event.clientY - r.top) * 550 / r.height)) };
  }

  open() {
    this.status.textContent = 'Click to add points in driving order, drag to move, right-click to remove. At least 4 points.';
    this.dialog.showModal();
    this.draw();
  }

  apply() {
    try {
      const options = { halfWidth: +this.widthInput.value, zones: [{ from: 0.35, to: 0.65, grip: +this.gripInput.value }] };
      const track = editableTrack(this.points, options);
      if (!writeStorage(KEY, { points: this.points, options })) this.status.textContent = 'Circuit applied, but could not be saved to browser storage.';
      this.saved = track;
      this.onApply(track);
      this.dialog.close();
    } catch (error) {
      this.status.textContent = error instanceof Error ? error.message : String(error);
    }
  }

  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, 900, 550);
    if (!this.points.length) return;
    ctx.beginPath();
    this.points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath();
    ctx.strokeStyle = '#172b43';
    ctx.lineWidth = +this.widthInput.value * 2;
    ctx.lineJoin = 'round';
    ctx.stroke();
    ctx.strokeStyle = '#7fd4ff';
    ctx.lineWidth = 2;
    ctx.stroke();
    this.points.forEach((p, i) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 9, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#ffd166' : '#7fd4ff';
      ctx.fill();
      ctx.fillStyle = '#dbe7ff';
      ctx.font = '12px monospace';
      ctx.fillText(String(i + 1), p.x + 12, p.y - 12);
    });
  }
}
