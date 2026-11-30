import { Genome } from './neat.js';

const EXCITE = [127, 212, 255];
const INHIBIT = [255, 122, 122];
const BUCKETS = 4; // weight strengths are batched so a dense net stays a few stroke calls

/** @param {number[]} color @param {number} a */
const rgba = ([r, g, b], a) => `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const strengthOf = (bucket) => ((bucket % BUCKETS) + 0.5) / BUCKETS;

// Diagram of one car's brain: node brightness = activation, edge = weight.
export class NetView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.width = 0;
    this.height = 0;
  }

  #fit() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.canvas.width = Math.max(1, Math.round(w * dpr));
    this.canvas.height = Math.max(1, Math.round(h * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  /** @param {import('./net.js').Net} net @param {number[]} inputs @param {import('./net.js').BrainState} [state] */
  draw(net, inputs, state) {
    this.#fit();
    const { ctx, width: w, height: h } = this;
    ctx.clearRect(0, 0, w, h);
    if (!w || !h) return;

    const padX = 14, padY = 12;
    const layers = net.trace(inputs, state);
    const weights = net.plasticity && state ? state.weights : net.weights;
    const widest = Math.max(...layers.map((layer) => layer.length));
    const radius = Math.max(1.5, Math.min(5, (h - padY * 2) / (widest * 2.4)));
    const nodes = layers.map((values, l) => {
      const x = layers.length === 1 ? w / 2 : padX + (l * (w - padX * 2)) / (layers.length - 1);
      const gap = (h - padY * 2) / values.length;
      return values.map((value, i) => ({ x, y: padY + gap * (i + 0.5), value }));
    });

    if (net instanceof Genome) {
      const positions = new Map();
      net.layers.forEach((layer, l) => layer.forEach((index, i) => positions.set(net.nodes[index].id, nodes[l][i])));
      net.connections.forEach((edge, k) => {
        if (!edge.enabled) return;
        const from = positions.get(edge.from), to = positions.get(edge.to), weight = weights[k];
        const strength = clamp01(Math.abs(weight) / 2);
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
        ctx.strokeStyle = rgba(weight >= 0 ? EXCITE : INHIBIT, 0.1 + strength * 0.5);
        ctx.lineWidth = 0.3 + strength * 1.4;
        ctx.stroke();
      });
    } else {
      let offset = 0;
      for (let l = 0; l < nodes.length - 1; l++) {
        const from = nodes[l], to = nodes[l + 1], base = offset;
        const strokeBucket = (bucket) => {
          ctx.beginPath();
          let any = false;
          for (let j = 0; j < to.length; j++) {
            for (let i = 0; i < from.length; i++) {
              const weight = weights[base + j * from.length + i];
              const strength = clamp01(Math.abs(weight) / 2);
              const of = (weight >= 0 ? 0 : BUCKETS) + Math.min(BUCKETS - 1, (strength * BUCKETS) | 0);
              if (of !== bucket) continue;
              ctx.moveTo(from[i].x, from[i].y);
              ctx.lineTo(to[j].x, to[j].y);
              any = true;
            }
          }
          if (!any) return;
          ctx.strokeStyle = rgba(bucket < BUCKETS ? EXCITE : INHIBIT, 0.07 + strengthOf(bucket) * 0.5);
          ctx.lineWidth = 0.3 + strengthOf(bucket) * 1.4;
          ctx.stroke();
        };
        for (let bucket = 0; bucket < BUCKETS * 2; bucket++) strokeBucket(bucket);
        offset += from.length * to.length + to.length;
      }
    }
    for (const [l, layer] of nodes.entries()) {
      for (const node of layer) {
        if (net.memory && l > 0) {
          ctx.beginPath();
          ctx.arc(node.x + radius, node.y - radius, radius * 1.2, 0, Math.PI * 1.7);
          ctx.strokeStyle = 'rgba(255, 215, 120, 0.8)';
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = rgba(node.value >= 0 ? EXCITE : INHIBIT, 0.16 + clamp01(Math.abs(node.value)) * 0.84);
        ctx.fill();
      }
    }
  }
}
