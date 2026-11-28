import { defaultTrack } from './track.js';
import { Net } from './net.js';
import { Car, CAR } from './car.js';
import { mulberry32 } from './rng.js';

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
  /** @param {{ track?: Track, tracks?: Track[], popSize?: number, seed?: number, targetLaps?: number, maxTime?: number, netSizes?: number[], breeding?: string, optimiser?: Cmaes | null }} [options] */
  constructor({ track, tracks, popSize = 60, seed = 7, targetLaps = 1, maxTime = 20 * targetLaps, netSizes = NET_SIZES, breeding = 'ga', optimiser = null } = {}) {
    this.tracks = tracks ?? [track ?? defaultTrack()];
    this.popSize = popSize;
    this.targetLaps = targetLaps;
    this.maxTime = maxTime;
    this.netSizes = netSizes;
    this.breeding = breeding; // 'ga' | 'neuro', ignored when an optimiser is set
    this.optimiser = optimiser; // null = genetic algorithm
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
    this.spawn(this.#initialNets());
  }

  get track() { return this.tracks[0]; }
  get lapDistance() { return this.tracks.reduce((sum, t) => sum + t.length, 0); }

  #initialNets() {
    if (!this.optimiser) return Array.from({ length: this.popSize }, () => Net.random(this.netSizes, this.rng));
    return this.optimiser.ask().map((weights) => new Net(this.netSizes, weights));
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
    return nets.flatMap((net) => this.tracks.map((track) => {
      const p = track.pointAt(0);
      return new Car(net, p.x, p.y, p.angle, track.nearest(p.x, p.y).s, track);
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
        car.finished = true;
        car.finishTime = car.age;
      }
      if (car.alive && !car.finished) racing++;
    }
    if (racing === 0 || this.time >= this.maxTime) this.done = true;
  }

  // Finishers always outrank non-finishers; among finishers, the quicker lap wins.
  // Distance alone saturates at maxSpeed * maxTime, which stalls evolution once cars survive.
  score(car) {
    if (!car.finished) return Math.max(0, car.progress);
    return this.targetLaps * car.track.length + (this.maxTime - car.finishTime) * 1000;
  }

  // One entry per brain, summing its cars. `time` is only set when it finished every track.
  #results() {
    const n = this.tracks.length;
    return this.nets.map((net, i) => {
      const cars = this.cars.slice(i * n, (i + 1) * n);
      let score = 0, progress = 0, time = 0, finished = true;
      for (const car of cars) {
        score += this.score(car);
        progress += Math.max(0, car.progress);
        if (car.finished) time += car.finishTime; else finished = false;
      }
      return { net, cars, score, progress, finished, time: finished ? time : null };
    });
  }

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
    let best = null;
    for (const r of this.#results()) {
      if (r.time == null) continue;
      if (!best || r.time < best.lapTime) best = { weights: r.net.weights.slice(), sizes: r.net.sizes.slice(), lapTime: r.time, laps: this.targetLaps };
    }
    return best;
  }

  // Put a saved brain into this run, ahead of the current population.
  loadChampion(weights) {
    if (weights.length !== Net.sizeOf(this.netSizes)) return false;
    this.spawn(this.nets.map((net, i) => (i === 0 ? new Net(this.netSizes, weights.slice()) : net)));
    if (this.optimiser) this.optimiser.replace(0, weights);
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
    const nets = ranked.slice(0, 2).map((r) => r.net.clone());
    while (nets.length < this.popSize) {
      const a = this.#pick(ranked), b = this.#pick(ranked);
      nets.push(Net.crossover(a.net, b.net, this.rng).mutate(0.12, 0.4, this.rng));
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
    while (nets.length < this.popSize - fresh) nets.push(Net.crossover(ranked[0].net, partner(nets.length).net, this.rng).mutate(0.1, 0.5, this.rng));
    while (nets.length < this.popSize) nets.push(Net.random(this.netSizes, this.rng));
    return nets;
  }

  evolve() {
    // Evolving while a past generation is on screen would score the live brains against cars that
    // never drove, so drop the preview and let the caller start over instead.
    if (this.preview) return this.resume();
    const results = this.#results();
    const scores = results.map((r) => r.score); // ask order, for the optimiser
    const ranked = results.slice().sort((a, b) => b.score - a.score);
    const mean = ranked.reduce((sum, r) => sum + r.progress, 0) / ranked.length;
    this.history.push({ gen: this.generation, best: Math.max(0, ...results.map((r) => r.progress)), mean, lapTime: this.bestLap });
    if (this.history.length > HISTORY_CAP) this.#thin();

    const nets = this.optimiser ? this.#nextFromOptimiser(scores) : this.breeding === 'neuro' ? this.#neuroBreed(ranked) : this.#breed(ranked);
    this.generation++;
    this.past.push(this.nets);
    if (this.past.length > PAST_CAP) this.past.shift();
    this.spawn(nets);
  }

  // CMA-ES candidates for the next generation. Nothing is swapped in here: substituting a candidate
  // after ask() would hand tell() a fitness for a point that was never driven.
  #nextFromOptimiser(scores) {
    this.optimiser.tell(scores);
    return this.optimiser.ask().map((weights) => new Net(this.netSizes, weights));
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
