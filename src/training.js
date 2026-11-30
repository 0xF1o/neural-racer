import { makeTrack } from './track.js';
import { mulberry32 } from './rng.js';
import { Car } from './car.js';

const TEST_SEEDS = [900001, 900019, 900041];

export function trainingBatch(generation, seed = 7) {
  const rng = mulberry32((seed ^ Math.imul(1 + Math.floor(generation / 5), 2654435761)) >>> 0);
  return [makeTrack('Speedway'), makeTrack('Challenge', rng)];
}

export const testTracks = () => TEST_SEEDS.map((seed) => makeTrack('Challenge', mulberry32(seed)));

// Evaluation owns its cars and controller state and never feeds results back to breeding.
export class Evaluation {
  constructor(nets, { tracks = testTracks(), maxTime = 30 } = {}) {
    this.tracks = tracks;
    this.maxTime = maxTime;
    this.time = 0;
    this.done = false;
    this.entries = nets.map((net) => ({
      net,
      cars: tracks.map((track) => {
        const p = track.pointAt(0);
        return new Car(net, p.x, p.y, p.angle, 0, track);
      }),
    }));
  }

  step(dt) {
    if (this.done) return;
    this.time += dt;
    let active = 0;
    for (const { cars } of this.entries) for (const car of cars) {
      if (!car.alive || car.finished) continue;
      car.update(dt);
      if (car.alive && car.progress >= car.track.length) {
        car.finish();
      } else if (car.alive) active++;
    }
    this.done = active === 0 || this.time >= this.maxTime;
  }

  get results() {
    return this.entries.map(({ net, cars }) => {
      const completion = cars.filter((c) => c.finished).length / cars.length;
      const worst = Math.min(...cars.map((c) => Math.max(0, Math.min(1, c.progress / c.track.length))));
      const time = completion === 1 ? cars.reduce((sum, c) => sum + c.finishTime, 0) : null;
      return { net, completion, worst, time };
    }).sort((a, b) => b.completion - a.completion || b.worst - a.worst || (a.time ?? Infinity) - (b.time ?? Infinity));
  }
}
