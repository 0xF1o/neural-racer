import { defaultTrack } from './track.js';
import { Net } from './net.js';
import { Car, CAR } from './car.js';
import { mulberry32 } from './rng.js';
import { NeatEvolution, brainFromJSON } from './neat.js';

// sensors + speed + lateral offset + heading error -> `hidden` layers of `width` neurons -> steer, gas.
export const sizesFor = (hidden = 1, width = 8) => [CAR.inputs, ...new Array(hidden).fill(width), 2];
export const NET_SIZES = sizesFor();
/** @typedef {import('./track.js').Track} Track */
/** @typedef {import('./cmaes.js').Cmaes} Cmaes */
/** @typedef {import('./net.js').Net} NetType */
const HISTORY_CAP = 400;
// One generation of weights is popSize * netSize numbers (~43KB for the default brain), so only the
// last few are kept for rewinding.
const PAST_CAP = 24;

export class Simulation {
  // Every brain races once per track, so a generation has popSize * tracks.length cars and one
  // fitness per brain: the sum of what it did on each track.
  /** @param {{ track?: Track, tracks?: Track[], popSize?: number, seed?: number, targetLaps?: number, maxTime?: number, netSizes?: number[], breeding?: string, optimiser?: Cmaes | null, memory?: boolean, plasticity?: boolean, varied?: boolean, schedule?: (generation: number) => Track[] }} [options] */
  constructor({ track, tracks, popSize = 60, seed = 7, targetLaps = 1, maxTime = 20 * targetLaps, netSizes = NET_SIZES, breeding = 'ga', optimiser = null, memory = false, plasticity = false, varied = false, schedule } = {}) {
    this.tracks = tracks ?? [track ?? defaultTrack()];
    this.popSize = popSize;
    this.targetLaps = targetLaps;
    this.maxTime = maxTime;
    this.netSizes = netSizes;
    this.breeding = breeding; // 'ga' | 'neuro', ignored when an optimiser is set
    this.optimiser = optimiser; // null = genetic algorithm
    this.memory = memory;
    this.plasticity = plasticity;
    this.varied = varied;
    this.schedule = schedule;
    this.seed = seed;
    this.neat = breeding === 'neat' ? new NeatEvolution({ inputs: netSizes[0], outputs: 2, rng: mulberry32(seed), memory, plasticity }) : null;
    this.rng = mulberry32(seed);
    this.generation = 0;
    this.time = 0;
    this.history = [];
    this.done = false;
    this.nets = [];
    this.cars = [];
    /** @type {NetType[][]} */
    this.past = []; // earlier populations, oldest first, so a generation can be replayed
    /** @type {NetType[] | null} */
    this.preview = null; // nets being replayed; the live population in this.nets is untouched
    this.nextId = 0;
    this.lineage = [];
    this.milestones = [];
    this.crashes = new Map();
    this.ghosts = new Map();
    this.firstFinish = false;
    this.bestTime = Infinity;
    this.spawn(this.#initialNets());
  }

  get track() { return this.tracks[0]; }
  get lapDistance() { return this.tracks.reduce((sum, t) => sum + t.length, 0); }

  #initialNets() {
    const nets = this.neat ? this.neat.initial(this.popSize)
      : this.optimiser ? this.optimiser.ask().map((weights) => new Net(this.netSizes, weights, { memory: this.memory, plasticity: this.plasticity }))
        : Array.from({ length: this.popSize }, () => new Net(this.netSizes, Net.random(this.netSizes, this.rng).weights, { memory: this.memory, plasticity: this.plasticity }));
    return this.neat ? nets : nets.map((net) => this.#identify(net, [], 0));
  }

  #identify(net, parents, birthGeneration = this.generation + 1) {
    net.id = ++this.nextId;
    net.parentIds = parents.map((n) => n.id);
    net.birthGeneration = birthGeneration;
    net.species = 1;
    return net;
  }

  // Cars are ordered brain-major: the i-th brain's cars are cars[i*T .. i*T+T-1].
  spawn(nets) {
    this.nets = nets;
    this.preview = null;
    this.cars = this.#carsFor(nets);
    this.time = 0;
    this.done = false;
  }

  #carsFor(nets) {
    const rng = mulberry32(this.seed ^ Math.imul(this.generation + 1, 2246822519));
    const conditions = this.tracks.map(() => ({ start: this.varied ? rng() : 0, heading: this.varied ? (rng() - 0.5) * 0.18 : 0, lateral: this.varied ? (rng() - 0.5) * 8 : 0, grip: this.varied ? 0.8 + rng() * 0.4 : 1 }));
    return nets.flatMap((net) => this.tracks.map((track, i) => {
      const c = conditions[i], p = track.pointAt(c.start * track.length);
      const x = p.x - Math.sin(p.angle) * c.lateral, y = p.y + Math.cos(p.angle) * c.lateral;
      const car = new Car(net, x, y, p.angle + c.heading, c.start * track.length, track);
      car.hint = track.nearest(x, y).index;
      car.gripScale = c.grip;
      return car;
    }));
  }

  // ---- generation replay ----
  get rewindable() { return this.past.length; }

  // Race an earlier population without touching the live one. evolve() always resumes from this.nets.
  previewAt(index) {
    const nets = this.past[index];
    if (!nets) return false;
    this.cars = this.#carsFor(nets);
    this.preview = nets;
    this.time = 0;
    this.done = false;
    return true;
  }

  resume() {
    this.spawn(this.nets);
  }

  carsOn(trackIndex) {
    const step = this.tracks.length, out = [];
    for (let i = trackIndex; i < this.cars.length; i += step) out.push(this.cars[i]);
    return out;
  }

  // Keep the brains but change the task (tracks and/or number of laps). The race restarts and the
  // per-generation history starts over, because distances are not comparable across tasks.
  /** @param {{ track?: Track, tracks?: Track[], targetLaps?: number }} [options] */
  retask({ track, tracks, targetLaps = this.targetLaps } = {}) {
    this.tracks = tracks ?? (track ? [track] : this.tracks);
    this.targetLaps = targetLaps;
    this.maxTime = 20 * targetLaps; // a good lap is ~7s, so this never cuts a finisher off
    this.history = [];
    this.past = [];
    this.crashes.clear();
    this.ghosts.clear();
    this.firstFinish = false;
    this.bestTime = Infinity;
    this.spawn(this.nets);
  }

  retrack(track) {
    this.retask({ track });
  }

  // The generation is over once nobody is still racing: every car has crashed or finished the target.
  // maxTime is only a safety net for cars that survive but never finish.
  step(dt) {
    if (this.done) return;
    this.time += dt;
    let racing = 0;
    for (const car of this.cars) {
      if (!car.alive || car.finished) continue;
      car.update(dt);
      if (car.alive && car.progress >= this.targetLaps * car.track.length) {
        car.finish();
      }
      if (car.alive && !car.finished) racing++;
    }
    if (racing === 0 || this.time >= this.maxTime) this.done = true;
  }

  // Finishers always outrank non-finishers; among finishers, the quicker lap wins.
  // Distance alone saturates at maxSpeed * maxTime, which stalls evolution once cars survive.
  score(car) {
    if (!car.finished) return Math.max(0, Math.min(1, car.progress / (this.targetLaps * car.track.length)));
    return 2 + Math.max(0, 1 - car.finishTime / this.maxTime);
  }

  // One entry per brain, summing its cars. `time` is only set when it finished every track.
  #results() {
    const n = this.tracks.length;
    return this.nets.map((net, i) => {
      const cars = this.cars.slice(i * n, (i + 1) * n);
      let progress = 0, time = 0, finished = true, completed = 0;
      const fractions = [];
      for (const car of cars) {
        progress += Math.max(0, car.progress);
        fractions.push(car.finished ? 1 : Math.max(0, Math.min(1, car.progress / (this.targetLaps * car.track.length))));
        if (car.finished) { time += car.finishTime; completed++; } else finished = false;
      }
      const worst = Math.min(...fractions), mean = fractions.reduce((sum, f) => sum + f, 0) / n;
      const score = finished ? 3 + Math.max(0, 1 - time / (this.maxTime * n)) : 2 * completed / n + 0.5 * worst + 0.5 * mean;
      return { net, cars, score, progress, finished, completion: completed / n, worst, time: finished ? time : null };
    });
  }

  get results() { return this.#results(); }
  get completionRate() { return this.#results().filter((r) => r.finished).length / this.nets.length; }
  get speciesCount() { return this.neat?.speciesCount ?? 1; }

  get alive() {
    let n = 0;
    for (const car of this.cars) if (car.alive && !car.finished) n++;
    return n;
  }
  get bestProgress() {
    return Math.max(0, ...this.#results().map((r) => r.progress));
  }
  get bestLap() {
    let best = null;
    for (const r of this.#results()) if (r.time != null && (best === null || r.time < best)) best = r.time;
    return best;
  }

  // Name for the target, used by the HUD.
  get targetLabel() {
    return this.targetLaps === 1 ? '1 lap' : `${this.targetLaps} laps`;
  }

  get recordLap() {
    let best = null;
    for (const h of this.history) if (h.lapTime != null && (best === null || h.lapTime < best)) best = h.lapTime;
    return best;
  }

  // The best car on each track: the brain that is leading overall, or a racing car if one exists.
  leaders() {
    const results = this.#results();
    return this.tracks.map((_, t) => {
      const racing = results.filter((r) => r.cars[t].alive && !r.cars[t].finished);
      const pool = racing.length ? racing : results;
      return pool.reduce((a, b) => (b.score > a.score ? b : a)).cars[t];
    });
  }

  // The n best brains of the current race, best first. Used to field rivals in play mode.
  rankedNets(n = this.nets.length) {
    return this.#results().slice().sort((a, b) => b.score - a.score).slice(0, n).map((r) => r.net);
  }

  get leader() { return this.leaders()[0]; }

  get bestEver() {
    let best = 0;
    for (const h of this.history) if (h.best > best) best = h.best;
    return best;
  }

  // The best brain seen so far, with what it was trained for. Updated on every new record lap.
  champion() {
    if (this.varied || this.schedule || this.preview) return null;
    let best = null;
    for (const r of this.#results()) {
      if (r.time == null) continue;
      if (!best || r.time < best.lapTime) best = {
        weights: r.net.weights.slice(), sizes: r.net.sizes.slice(), brain: r.net.toJSON(), lapTime: r.time, laps: this.targetLaps,
        ghosts: r.cars.map((car) => ({ key: car.track.fingerprint(), time: car.finishTime, trail: car.trail.slice(), sectors: car.sectors.slice() })),
      };
    }
    return best;
  }

  // Put a saved brain into this run, ahead of the current population.
  loadChampion(saved) {
    if (Array.isArray(saved) && saved.length !== Net.sizeOf(this.netSizes)) return false;
    let net = Array.isArray(saved) ? new Net(this.netSizes, saved.slice(), { memory: this.memory, plasticity: this.plasticity }) : brainFromJSON(saved);
    if (net.sizes[0] !== this.netSizes[0] || net.sizes.at(-1) !== 2 || (!this.neat && net.sizes.join() !== this.netSizes.join()) || (!!this.neat !== (net.kind === 'neat'))) return false;
    if (this.neat) net = this.neat.adopt(net);
    else this.#identify(net, [], this.generation);
    this.spawn(this.nets.map((old, i) => i === 0 ? net : old));
    if (this.optimiser) this.optimiser.replace(0, net.weights);
    return true;
  }

  #pick(ranked) {
    const n = Math.min(ranked.length, Math.max(2, Math.ceil(ranked.length / 2)));
    let best = ranked[(this.rng() * n) | 0];
    for (let i = 0; i < 2; i++) {
      const other = ranked[(this.rng() * n) | 0];
      if (other.score > best.score) best = other;
    }
    return best;
  }

  #breed(ranked) {
    const nets = ranked.slice(0, Math.min(2, this.popSize)).map((r) => r.net.clone());
    while (nets.length < this.popSize) {
      const a = this.#pick(ranked), b = this.#pick(ranked);
      const child = Net.crossover(a.net, b.net, this.rng);
      child.mutate(child.mutationRate, child.mutationSigma, this.rng);
      nets.push(this.#identify(child, [a.net, b.net]));
    }
    return nets;
  }

  // FlappyLearning's scheme: elites unchanged, 20% fresh random brains, and every other child is a
  // ranked partner crossed with the champion. No tournament, so weak parents are never simply ignored.
  #neuroBreed(ranked) {
    const nets = [];
    const fresh = Math.round(0.2 * this.popSize);
    const partner = (i) => ranked[Math.min(ranked.length - 1, 1 + (i % Math.max(1, ranked.length - 1)))];
    for (let i = 0; i < Math.round(0.2 * this.popSize); i++) nets.push(ranked[i % ranked.length].net.clone());
    while (nets.length < this.popSize - fresh) {
      const other = partner(nets.length).net;
      nets.push(this.#identify(Net.crossover(ranked[0].net, other, this.rng).mutate(0.1, 0.5, this.rng), [ranked[0].net, other]));
    }
    while (nets.length < this.popSize) nets.push(this.#identify(new Net(this.netSizes, Net.random(this.netSizes, this.rng).weights, { memory: this.memory, plasticity: this.plasticity }), []));
    return nets;
  }

  evolve() {
    // Evolving while a past generation is on screen would score the live brains against cars that
    // never drove, so drop the preview and let the caller start over instead.
    if (this.preview) return this.resume();
    const results = this.#results();
    const scores = results.map((r) => r.score); // ask order, for the optimiser
    const ranked = results.slice().sort((a, b) => b.score - a.score);
    this.#recordRace(ranked);
    const mean = ranked.reduce((sum, r) => sum + r.progress, 0) / ranked.length;
    this.history.push({ gen: this.generation, best: Math.max(0, ...results.map((r) => r.progress)), mean, lapTime: this.bestLap, completion: this.completionRate, worst: ranked[0].worst, species: this.speciesCount });
    if (this.history.length > HISTORY_CAP) this.#thin();

    const nets = this.neat ? this.neat.breed(ranked, this.popSize) : this.optimiser ? this.#nextFromOptimiser(scores) : this.breeding === 'neuro' ? this.#neuroBreed(ranked) : this.#breed(ranked);
    const changes = this.neat?.latestStructuralChanges ?? [];
    if (changes.length) this.milestones.unshift(`Gen ${this.generation + 1}: ${changes.filter((e) => e.type === 'add-node').length} new neurons, ${changes.filter((e) => e.type === 'add-connection').length} new links`);
    this.milestones = this.milestones.slice(0, 6);
    this.generation++;
    this.lineage.push({ generation: this.generation, id: ranked[0].net.id, parents: ranked[0].net.parentIds.slice(), species: ranked[0].net.species, score: ranked[0].score, nodes: ranked[0].net.sizes.reduce((a, b) => a + b, 0) });
    if (this.lineage.length > 24) this.lineage.shift();
    this.past.push(this.nets);
    if (this.past.length > PAST_CAP) this.past.shift();
    if (this.schedule && this.generation % 5 === 0) {
      this.tracks = this.schedule(this.generation);
      this.crashes.clear();
      this.ghosts.clear();
    }
    this.spawn(nets);
  }

  #recordRace(ranked) {
    if (!this.firstFinish && ranked.some((r) => r.finished)) {
      this.firstFinish = true;
      this.milestones.unshift(`Gen ${this.generation}: first clean championship`);
    }
    const best = ranked[0];
    if (this.neat && this.lineage.length && this.lineage.at(-1).species !== best.net.species) this.milestones.unshift(`Gen ${this.generation}: species ${best.net.species} takes the lead`);
    if (!this.varied && !this.schedule && best.time != null && best.time < this.bestTime) {
      this.bestTime = best.time;
      this.milestones.unshift(`Gen ${this.generation}: record ${best.time.toFixed(2)}s (family ${best.net.species})`);
    }
    for (let t = 0; t < this.tracks.length; t++) {
      const track = this.tracks[t], key = track.fingerprint();
      const old = this.ghosts.get(key);
      const finisher = ranked.map((r) => r.cars[t]).filter((c) => c.finished).sort((a, b) => a.finishTime - b.finishTime)[0];
      if (finisher && !this.varied && (!old || finisher.finishTime < old.time)) this.ghosts.set(key, { time: finisher.finishTime, trail: finisher.trail.slice(), sectors: finisher.sectors.slice() });
      const crashes = this.crashes.get(key) ?? [];
      for (const r of ranked) if (r.cars[t].crashReason === 'wall' || r.cars[t].crashReason === 'obstacle') crashes.push({ x: r.cars[t].x, y: r.cars[t].y });
      this.crashes.set(key, crashes.slice(-400));
    }
    this.milestones = this.milestones.slice(0, 6);
  }

  // CMA-ES candidates for the next generation. Nothing is swapped in here: substituting a candidate
  // after ask() would hand tell() a fitness for a point that was never driven.
  #nextFromOptimiser(scores) {
    const parent = this.rankedNets(1)[0];
    this.optimiser.tell(scores);
    return this.optimiser.ask().map((weights) => this.#identify(new Net(this.netSizes, weights, { memory: this.memory, plasticity: this.plasticity }), [parent]));
  }

  // Long sessions should not accumulate unbounded chart points, so drop every other old entry - but
  // keep the entries the record and the chart axis are read from, or decimation would lose them.
  #thin() {
    let lap = -1, far = -1;
    this.history.forEach((h, i) => {
      if (h.lapTime != null && (lap < 0 || h.lapTime < this.history[lap].lapTime)) lap = i;
      if (far < 0 || h.best > this.history[far].best) far = i;
    });
    this.history = this.history.filter((_, i) => i % 2 === 0 || i === lap || i === far);
  }
}
