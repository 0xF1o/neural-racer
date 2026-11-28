import { defaultTrack } from './track.js';
import { Net } from './net.js';
import { Car, CAR } from './car.js';
import { mulberry32 } from './rng.js';

// 8 inputs (5 sensors, speed, lateral offset, heading error) -> `hidden` layers of `width` neurons
// -> steer, gas.
export const sizesFor = (hidden = 1, width = 8) => [CAR.inputs, ...new Array(hidden).fill(width), 2];
export const NET_SIZES = sizesFor();
const HISTORY_CAP = 400;

export class Simulation {
  constructor({ track = defaultTrack(), popSize = 60, seed = 7, targetLaps = 1, maxTime = 20 * targetLaps, netSizes = NET_SIZES, breeding = 'ga', optimiser = null } = {}) {
    this.track = track;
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
    this.cars = [];
    this.spawn(this.#initialNets());
  }

  #initialNets() {
    if (!this.optimiser) return Array.from({ length: this.popSize }, () => Net.random(this.netSizes, this.rng));
    return this.optimiser.ask().map((weights) => new Net(this.netSizes, weights));
  }

  // Every car starts in the same state so fitness is comparable and elites are stable.
  spawn(nets) {
    const p = this.track.pointAt(0);
    const s = this.track.nearest(p.x, p.y).s;
    this.cars = nets.map((net) => new Car(net, p.x, p.y, p.angle, s, this.track));
    this.time = 0;
    this.done = false;
  }

  // Keep the brains but change the task (track and/or number of laps). The race restarts and the
  // per-generation history starts over, because distances are not comparable across tasks.
  retask({ track = this.track, targetLaps = this.targetLaps } = {}) {
    this.track = track;
    this.targetLaps = targetLaps;
    this.maxTime = 20 * targetLaps; // a good lap is ~7s, so this never cuts a finisher off
    this.history = [];
    this.spawn(this.cars.map((car) => car.net));
  }

  retrack(track) {
    this.retask({ track });
  }

  // The generation is over once nobody is still racing: every car has crashed or finished the target.
  // maxTime is only a safety net for cars that survive but never finish.
  step(dt) {
    if (this.done) return;
    this.time += dt;
    const target = this.targetLaps * this.track.length;
    let racing = 0;
    for (const car of this.cars) {
      if (!car.alive || car.finished) continue;
      car.update(dt);
      if (car.alive && car.progress >= target) {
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
    return this.targetLaps * this.track.length + (this.maxTime - car.finishTime) * 1000;
  }

  get alive() {
    let n = 0;
    for (const car of this.cars) if (car.alive && !car.finished) n++;
    return n;
  }
  get bestLap() {
    let best = null;
    for (const car of this.cars) if (car.finished && (best === null || car.finishTime < best)) best = car.finishTime;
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

  get leader() {
    let best = null;
    for (const car of this.cars) {
      if (!car.alive || car.finished) continue;
      if (!best || car.progress > best.progress) best = car;
    }
    return best ?? this.cars.reduce((a, b) => (this.score(b) > this.score(a) ? b : a));
  }

  get bestEver() {
    let best = 0;
    for (const h of this.history) if (h.best > best) best = h.best;
    return best;
  }

  // The best brain seen so far, with what it was trained for. Updated on every new record lap.
  champion() {
    let best = null;
    for (const car of this.cars) {
      if (!car.finished) continue;
      if (!best || car.finishTime < best.lapTime) best = car;
    }
    if (!best) return null;
    return { weights: best.net.weights.slice(), sizes: best.net.sizes.slice(), lapTime: best.finishTime, laps: this.targetLaps };
  }

  // Put a saved brain into this run, ahead of the current population.
  loadChampion(weights) {
    if (weights.length !== Net.sizeOf(this.netSizes)) return false;
    this.spawn(this.cars.map((car, i) => (i === 0 ? new Net(this.netSizes, weights.slice()) : car.net)));
    if (this.optimiser) this.optimiser.replace(0, weights);
    return true;
  }

  #pick(ranked) {
    const n = Math.min(ranked.length, Math.max(2, Math.ceil(ranked.length / 2)));
    let best = ranked[(this.rng() * n) | 0];
    for (let i = 0; i < 2; i++) {
      const other = ranked[(this.rng() * n) | 0];
      if (this.score(other) > this.score(best)) best = other;
    }
    return best;
  }

  #breed(ranked) {
    const nets = ranked.slice(0, 2).map((car) => car.net.clone());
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
    const scores = this.cars.map((car) => this.score(car)); // ask order, for the optimiser
    const ranked = this.cars.slice().sort((a, b) => this.score(b) - this.score(a));
    const mean = ranked.reduce((sum, c) => sum + Math.max(0, c.progress), 0) / ranked.length;
    this.history.push({ gen: this.generation, best: Math.max(0, ranked[0].progress), mean, lapTime: this.bestLap });
    if (this.history.length > HISTORY_CAP) this.#thin();

    const nets = this.optimiser ? this.#nextFromOptimiser(scores) : this.breeding === 'neuro' ? this.#neuroBreed(ranked) : this.#breed(ranked);
    this.generation++;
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
