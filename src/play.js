import { Car } from './car.js';

export const RIVAL_COUNT = 7;

// The human is a controller shaped like a brain: the same [steer, throttle] a Net returns. The brake
// is extra, and no brain has one — giving the brains a brake would change the input shape and
// invalidate every saved champion, so the human keeps that advantage to make the race winnable.
export const humanController = (keys) => ({
  forward: () => {
    const k = keys();
    return [(k.right ? 1 : 0) - (k.left ? 1 : 0), k.gas ? 1 : -1];
  },
});

// One track, one human car and a field of trained brains. Reuses Car, so the physics and the sensors
// are exactly the ones the population was trained with. Shaped like a Simulation for the renderer:
// tracks, carsOn() and leaders().
export class Race {
  constructor({ track, nets = [], keys = () => ({}) }) {
    this.tracks = [track];
    this.keys = keys;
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
    const brake = this.keys().brake ? 1 : 0;
    for (const car of this.cars) {
      if (!car.alive || car.finished) continue;
      car.update(dt, car === this.player ? brake : 0);
      if (car.alive && car.progress >= car.track.length) { car.finished = true; car.finishTime = car.age; }
    }
    if (this.player.finished) { this.done = true; this.result = 'finished'; }
    else if (!this.player.alive) { this.done = true; this.result = 'crashed'; }
  }
}
