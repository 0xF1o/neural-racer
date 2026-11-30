import { Car } from './car.js';

export const RIVAL_COUNT = 7;

// Human and neural controllers share steering and signed drive: negative brakes, positive accelerates.
export const humanController = (keys) => ({
  forward: () => {
    const k = keys();
    return [(k.right ? 1 : 0) - (k.left ? 1 : 0), k.brake ? -1 : k.gas ? 1 : 0];
  },
});

// One track, one human car and a field of trained brains. Reuses Car, so the physics and the sensors
// are exactly the ones the population was trained with. Shaped like a Simulation for the renderer:
// tracks, carsOn() and leaders().
export class Race {
  constructor({ track, nets = [], keys = () => ({}) }) {
    this.tracks = [track];
    this.keys = keys;
    this.ghosts = new Map();
    this.start(nets);
  }

  start(nets) {
    const track = this.tracks[0];
    const p = track.pointAt(0), s = track.nearest(p.x, p.y).s;
    const make = (net) => new Car(net, p.x, p.y, p.angle, s, track);
    this.player = make(humanController(this.keys));
    this.cars = [...nets.map(make), this.player]; // player last, so it is drawn on top
    this.time = 0;
    this.done = false;
    this.result = null;
  }

  get leader() { return this.player; }
  leaders() { return [this.player]; }
  carsOn(index) { return index === 0 ? this.cars : []; }
  get rivals() { return this.cars.length - 1; }
  get alive() { return this.cars.filter((c) => c.alive && !c.finished).length; }
  get rivalsRacing() { return this.cars.filter((c) => c !== this.player && c.alive && !c.finished).length; }
  get lapPercent() { return Math.min(100, Math.round((100 * this.player.progress) / this.player.track.length)); }

  // Place among the finishers, 1-based, or null until the player finishes.
  get place() {
    if (!this.player.finished) return null;
    return this.cars.filter((c) => c.finished && c.finishTime <= this.player.finishTime).length;
  }

  step(dt) {
    if (this.done) return;
    this.time += dt;
    for (const car of this.cars) {
      if (!car.alive || car.finished) continue;
      car.update(dt);
      if (car.alive && car.progress >= car.track.length) car.finish();
    }
    if (this.player.finished) { this.done = true; this.result = 'finished'; }
    else if (!this.player.alive) { this.done = true; this.result = 'crashed'; }
  }
}
