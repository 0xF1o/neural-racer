import test from 'node:test';
import assert from 'node:assert/strict';
import { defaultTrack, makeTrack, minCurveRadius, TRACK_NAMES } from '../src/track.js';
import { Net } from '../src/net.js';
import { Car, CAR } from '../src/car.js';
import { Simulation, NET_SIZES, sizesFor } from '../src/sim.js';
import { mulberry32 } from '../src/rng.js';

const track = defaultTrack();

function spawnCar(lateral = 0) {
  const p = track.pointAt(0);
  const nx = -Math.sin(p.angle), ny = Math.cos(p.angle);
  const x = p.x + nx * lateral, y = p.y + ny * lateral;
  return new Car({ forward: () => [0, 1] }, x, y, p.angle, track.nearest(x, y).s, track);
}

test('track is a closed loop with a sane distance field', () => {
  assert.ok(track.length > 1200, `track length ${track.length}`);
  const a = track.pointAt(0), b = track.pointAt(track.length);
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 0.01, 'pointAt wraps');
  assert.ok(track.nearest(a.x, a.y).dist < 0.5);
  const nx = -Math.sin(a.angle), ny = Math.cos(a.angle);
  assert.ok(Math.abs(track.fieldAt(a.x + nx * 20, a.y + ny * 20) - 20) < 1.5);
  assert.ok(track.fieldAt(a.x + nx * 200, a.y + ny * 200) > 100);
});

test('network forward pass, clone and mutation', () => {
  const rng = mulberry32(1);
  const net = Net.random(NET_SIZES, rng);
  assert.equal(net.weights.length, Net.sizeOf(NET_SIZES));
  const out = net.forward(new Array(CAR.inputs).fill(0.5));
  assert.equal(out.length, 2);
  for (const v of out) assert.ok(v >= -1 && v <= 1);

  const clone = net.clone();
  assert.deepEqual(clone.weights, net.weights);
  clone.mutate(1, 0.5, rng);
  assert.notDeepEqual(clone.weights, net.weights);
  assert.equal(clone.weights.length, net.weights.length);

  const inputs = new Array(CAR.inputs).fill(0.5);
  const layers = net.trace(inputs);
  assert.deepEqual(layers.map((l) => l.length), NET_SIZES);
  assert.equal(layers[0], inputs);
  assert.deepEqual(layers.at(-1), net.forward(inputs));
});

test('sensors read the wall and the car crashes when it leaves the track', () => {
  const centre = spawnCar();
  centre.update(1 / 60);
  assert.equal(centre.sensors.length, CAR.sensorAngles.length);
  for (const v of centre.sensors) assert.ok(v >= 0 && v <= 1);
  assert.ok(Math.min(...centre.sensors) > 0.1, `centre sensors ${centre.sensors}`);

  const wall = spawnCar(28);
  wall.update(1 / 60);
  assert.ok(Math.min(...wall.sensors) < 0.1, `wall sensors ${wall.sensors}`);

  const off = spawnCar(200);
  off.update(1 / 60);
  assert.equal(off.alive, false);
});

test('evolution learns to complete laps', () => {
  const sim = new Simulation({ seed: 42, popSize: 50, maxTime: 15 });
  const generation = () => {
    while (!sim.done) sim.step(1 / 60);
    return sim.bestLap;
  };
  const firstBest = generation();
  for (let g = 0; g < 40; g++) { sim.evolve(); generation(); }
  assert.ok(sim.recordLap != null, 'nobody ever finished a lap');
  assert.ok(firstBest == null || sim.recordLap < firstBest, `lap ${sim.recordLap} vs first ${firstBest}`);
  assert.ok(sim.recordLap < 15, `record lap ${sim.recordLap}`);
  assert.equal(sim.history.length, 40);
});

test('the lap-time objective keeps refining braking on a technical circuit', () => {
  // Distance-in-a-time-box caps at maxSpeed * maxTime, which is what used to stall evolution.
  const sim = new Simulation({ track: makeTrack('Brakepoint'), seed: 7, popSize: 60, maxTime: 25 });
  const laps = [];
  for (let g = 0; g < 100; g++) {
    while (!sim.done) sim.step(1 / 60);
    laps.push(sim.bestLap);
    sim.evolve();
  }
  const early = Math.min(...laps.slice(20, 40).filter((t) => t != null));
  const late = Math.min(...laps.slice(60).filter((t) => t != null));
  assert.ok(late < early, `lap time went ${early} -> ${late}`);
});

test('a generation ends when everyone has finished, not just on the clock', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 5, popSize: 6, maxTime: 20 });
  const [keep, ...rest] = sim.cars;
  for (const car of rest) { car.finished = true; car.finishTime = 9; }
  sim.step(1 / 60);
  assert.equal(sim.done, false, 'one car is still racing');
  assert.equal(sim.alive, 1);

  keep.finished = true;
  keep.finishTime = 8;
  sim.step(1 / 60);
  assert.equal(sim.done, true, 'generation should end without waiting for maxTime');
  assert.ok(sim.time < 1, `ended at ${sim.time}s, so it was not the clock`);
  assert.equal(sim.bestLap, 8);
});

test('a fast lap outranks a slow lap, and finishing outranks not finishing', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 5, popSize: 4 });
  const [fast, slow, nearly, crashed] = sim.cars;
  Object.assign(fast, { finished: true, finishTime: 8 });
  Object.assign(slow, { finished: true, finishTime: 12 });
  Object.assign(nearly, { finished: false, progress: sim.track.length * 0.99 });
  Object.assign(crashed, { finished: false, progress: sim.track.length * 0.5 });
  assert.ok(sim.score(fast) > sim.score(slow), 'faster lap must win');
  assert.ok(sim.score(slow) > sim.score(nearly), 'finishing must beat nearly finishing');
  assert.ok(sim.score(nearly) > sim.score(crashed), 'further must beat nearer');
});

test('custom architectures build, run and breed', () => {
  assert.deepEqual(sizesFor(0, 8), [CAR.inputs, 2]);
  assert.deepEqual(sizesFor(2, 4), [CAR.inputs, 4, 4, 2]);
  for (const netSizes of [sizesFor(0, 8), sizesFor(1, 1), sizesFor(3, 16)]) {
    const sim = new Simulation({ seed: 3, popSize: 12, maxTime: 1, netSizes });
    assert.deepEqual(sim.cars[0].net.sizes, netSizes);
    while (!sim.done) sim.step(1 / 60);
    sim.evolve();
    assert.deepEqual(sim.cars[0].net.sizes, netSizes);
    assert.equal(sim.cars[0].net.weights.length, Net.sizeOf(netSizes));
    assert.equal(sim.cars[0].net.trace(new Array(CAR.inputs).fill(0.5)).length, netSizes.length);
  }
});

test('every track is a drivable closed loop', () => {
  for (const name of ['Speedway', 'Serpent', 'Twister', 'Hairpins', 'Orbit', 'Corridor', 'Grand Prix', 'Slalom', 'Figure 8', 'Labyrinth', 'Catacombs', 'Gauntlet', 'Pinball', 'Random', 'Brakepoint', 'Switchback', 'Alpine', 'Challenge']) assert.ok(TRACK_NAMES.includes(name), `missing ${name}`);
  const rng = mulberry32(11);
  for (const name of TRACK_NAMES) {
    const t = makeTrack(name, rng);
    assert.ok(t.length > 1200, `${name} length ${t.length}`);
    assert.ok(minCurveRadius(t.points) >= 50, `${name} tightest corner ${minCurveRadius(t.points)}`);
    assert.ok(t.halfWidth >= 30, `${name} width ${t.halfWidth}`);
    const start = t.pointAt(0);
    assert.ok(t.nearest(start.x, start.y).dist < 0.5, `${name} start is not on the centreline`);
    const nx = -Math.sin(start.angle), ny = Math.cos(start.angle);
    assert.ok(t.fieldAt(start.x, start.y) < 2, `${name} field is not zero on the centreline`);
    assert.ok(t.fieldAt(start.x + nx * 15, start.y + ny * 15) > 10, `${name} field does not grow across the ribbon`);

    const sim = new Simulation({ track: t, seed: 2, popSize: 10, maxTime: 1 });
    assert.equal(sim.cars.filter((c) => c.alive).length, 10, `${name} cars die on spawn`);
  }
});

test('maze tracks keep dead ends that are drivable but make no progress', () => {
  const a = makeTrack('Labyrinth'), b = makeTrack('Labyrinth');
  assert.deepEqual(a.points, b.points, 'a named maze must be the same track every load');
  assert.ok(a.paths.length > 1, 'no dead-end branches');
  const branch = a.paths[1];
  const end = branch.at(-1), prev = branch.at(-2);
  const dx = end.x - prev.x, dy = end.y - prev.y, len = Math.hypot(dx, dy);
  assert.ok(a.fieldAt(end.x, end.y) < 5, 'branch tip is not drivable');
  assert.ok(a.fieldAt(end.x + (dx / len) * (a.halfWidth + 10), end.y + (dy / len) * (a.halfWidth + 10)) > a.halfWidth, 'dead end has no end wall');

  const sim = new Simulation({ track: a, seed: 2, popSize: 4, maxTime: 1 });
  const car = sim.cars[0];
  Object.assign(car, { x: end.x, y: end.y, angle: Math.atan2(dy, dx), sPrev: a.nearest(end.x, end.y).s });
  car.update(1 / 60);
  assert.equal(car.alive, true, 'the dead end itself is drivable');
  assert.equal(car.progress, 0, 'a dead end must not count as lap progress');
});

test('obstacles sit on the track, are visible to sensors and kill cars', () => {
  const t = makeTrack('Gauntlet');
  assert.ok(t.obstacles.length >= 2);
  const start = t.pointAt(0);
  for (const o of t.obstacles) {
    assert.ok(t.fieldAt(o.x, o.y) < t.halfWidth - o.r, 'obstacle is not inside the ribbon');
    assert.ok(Math.hypot(o.x - start.x, o.y - start.y) > 100, 'obstacle is parked on the start line');
  }

  const p = t.pointAt(0);
  const car = new Car({ forward: () => [0, 1] }, p.x, p.y, p.angle, 0, t);
  car.update(1 / 60);
  const before = car.sensors[2];
  t.obstacles = [{ x: p.x + Math.cos(p.angle) * 30, y: p.y + Math.sin(p.angle) * 30, r: 10 }];
  car.update(1 / 60);
  assert.equal(car.alive, true);
  assert.ok(car.sensors[2] < before, `sensor did not see the obstacle: ${car.sensors[2]} vs ${before}`);

  const hit = new Car({ forward: () => [0, 1] }, car.track.obstacles[0].x, car.track.obstacles[0].y, 0, 0, t);
  hit.update(1 / 60);
  assert.equal(hit.alive, false, 'driving into an obstacle must crash');
});

test('random tracks always have a drivable corner', () => {
  const rng = mulberry32(99);
  for (let i = 0; i < 25; i++) {
    const t = makeTrack('Random', rng);
    assert.ok(minCurveRadius(t.points) >= 90, `random track ${i} corner ${minCurveRadius(t.points)}`);
  }
  assert.notEqual(makeTrack('Random', rng).length, makeTrack('Random', rng).length);
});

test('the figure 8 crosses itself and lets a car skip half a lap', () => {
  const t = makeTrack('Figure 8');
  const L = t.length;
  // Both passes go through the centre, so the crossing is one point visited at s = L/4 and 3L/4.
  const a = t.pointAt(L / 4), b = t.pointAt((3 * L) / 4);
  assert.ok(Math.hypot(a.x - b.x, a.y - b.y) < 1, 'crossing passes do not meet');
  assert.ok(Math.abs(a.angle - b.angle) > 0.5, 'passes are not at an angle');

  const car = new Car({ forward: () => [0, 0] }, a.x, a.y, a.angle, t.nearest(a.x, a.y).s, t);
  car.update(1 / 60);
  assert.equal(car.alive, true);
  assert.ok(Math.abs(car.progress) < 1, `no progress yet, got ${car.progress}`);

  // Hop to just past the crossing on the far pass, pointing the way that pass runs: the shortcut.
  const past = t.pointAt((3 * L) / 4 + 60);
  car.x = past.x;
  car.y = past.y;
  car.angle = past.angle;
  car.update(1 / 60);
  assert.equal(car.alive, true, 'crossing must not count as a wall');
  assert.ok(Math.abs(car.progress - L / 2) < 120, `shortcut gave ${car.progress}, expected ~${L / 2}`);
});

test('switching track keeps the brains, a new run does not', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 8, popSize: 12, maxTime: 2 });
  for (let g = 0; g < 3; g++) { while (!sim.done) sim.step(1 / 60); sim.evolve(); }
  const brains = sim.cars.map((c) => c.net.weights.slice());
  const generation = sim.generation;
  assert.equal(sim.history.length, 3);

  const other = makeTrack('Twister');
  sim.retrack(other);
  assert.equal(sim.track, other);
  assert.equal(sim.generation, generation, 'generation must survive a track switch');
  assert.deepEqual(sim.cars.map((c) => c.net.weights), brains, 'brains must survive a track switch');
  assert.equal(sim.history.length, 0, 'history is track specific');
  assert.equal(sim.alive, 12, 'cars spawn alive on the new track');

  const fresh = new Simulation({ track: other, seed: 8, popSize: 12, maxTime: 2 });
  assert.equal(fresh.generation, 0);
  assert.notDeepEqual(fresh.cars.map((c) => c.net.weights), brains);
});

test('neuroevo carries the ranked elites over and injects fresh random brains', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 11, popSize: 20, maxTime: 4, breeding: 'neuro' });
  while (!sim.done) sim.step(1 / 60);
  const ranked = sim.cars.slice().sort((a, b) => sim.score(b) - sim.score(a));
  const elites = ranked.slice(0, 4).map((c) => c.net.weights.slice());
  sim.evolve();
  assert.equal(sim.cars.length, 20);
  assert.deepEqual(sim.cars.slice(0, 4).map((c) => c.net.weights), elites, 'top 20% is copied unchanged');
  const fresh = sim.cars.slice(-4).map((c) => c.net.weights);
  assert.ok(fresh.every((w) => w.some((v, i) => v !== elites[0][i])), 'last 20% are fresh brains');
});

test('same seed reproduces the same run', () => {
  const run = () => {
    const sim = new Simulation({ seed: 5, popSize: 20, maxTime: 3 });
    while (!sim.done) sim.step(1 / 60);
    return sim.cars.map((c) => Math.round(c.progress));
  };
  assert.deepEqual(run(), run());
});

test('a longer target scales the time cap and keeps the brains', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 4, popSize: 8 });
  assert.equal(sim.targetLaps, 1);
  assert.equal(sim.maxTime, 20);
  const brains = sim.cars.map((c) => c.net.weights.slice());
  sim.retask({ targetLaps: 5 });
  assert.equal(sim.targetLaps, 5);
  assert.equal(sim.maxTime, 100, 'cap must scale with the target');
  assert.deepEqual(sim.cars.map((c) => c.net.weights), brains, 'brains must survive');
  assert.equal(sim.targetLabel, '5 laps');
  sim.retask({ targetLaps: 1 });
  assert.equal(sim.targetLabel, '1 lap');
});

test('a finisher on a multi-lap target is parked and scored', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 4, popSize: 3, targetLaps: 3 });
  const target = 3 * sim.track.length;
  const car = sim.cars[0];
  car.progress = target + 1; // pretend it just crossed the line
  sim.step(1 / 60);
  assert.equal(car.finished, true);
  assert.ok(car.finishTime > 0);
  assert.equal(sim.alive, 2, 'finished cars stop racing');
  assert.ok(sim.score(car) > 1, 'finishing beats normalised incomplete progress');
});

test('history is decimated instead of growing without bound', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 3, popSize: 6, maxTime: 1 });
  for (let g = 0; g < 900; g++) { while (!sim.done) sim.step(1 / 60); sim.evolve(); }
  assert.ok(sim.history.length <= 400, `history grew to ${sim.history.length}`);
  assert.ok(sim.history.length > 100, 'history should still hold a useful curve');
});

test('decimating the history cannot lose the record lap', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 3, popSize: 4, maxTime: 0.02 });
  sim.history = Array.from({ length: 399 }, (_, i) => ({ gen: i, best: 100, mean: 50, lapTime: 8 + (i % 7) * 0.1 }));
  sim.history.push({ gen: 399, best: 100, mean: 50, lapTime: 5 }); // the record, on an index due to be dropped
  for (let g = 0; g < 2; g++) { while (!sim.done) sim.step(1 / 60); sim.evolve(); }
  assert.ok(sim.history.length <= 402, `history was not decimated: ${sim.history.length}`);
  assert.equal(sim.recordLap, 5, 'dropping the best entry made the record get worse');
  assert.equal(sim.bestEver, 100, 'the chart axis keeps its maximum too');
});

test('a population of one breeds instead of running off the end of the ranking', () => {
  for (const breeding of ['ga', 'neuro']) {
    const sim = new Simulation({ track: makeTrack('Serpent'), seed: 4, popSize: 1, maxTime: 0.1, breeding });
    while (!sim.done) sim.step(1 / 60);
    sim.evolve();
    assert.equal(sim.cars.length, 1, `${breeding} must keep the population size`);
    assert.equal(sim.cars[0].net.weights.length, Net.sizeOf(sim.netSizes));
  }
});

test('champion can be saved from a run and loaded into another', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 9, popSize: 4, maxTime: 3 });
  const car = sim.cars[0];
  car.finished = true;
  car.finishTime = 9.5;
  const champ = sim.champion();
  assert.equal(champ.lapTime, 9.5);
  assert.equal(champ.sizes.join(), sim.netSizes.join());
  assert.equal(champ.weights.length, Net.sizeOf(sim.netSizes));

  const other = new Simulation({ track: makeTrack('Twister'), seed: 10, popSize: 4 });
  assert.equal(other.loadChampion(champ.weights), true);
  assert.deepEqual(other.cars[0].net.weights, champ.weights, 'champion must be car 0');
  assert.equal(other.loadChampion(new Array(champ.weights.length + 1).fill(0)), false, 'wrong shape is rejected');
});

test('one population trains on several tracks at once', () => {
  const tracks = [makeTrack('Serpent'), makeTrack('Gauntlet')];
  const sim = new Simulation({ tracks, seed: 6, popSize: 8, maxTime: 2 });
  assert.equal(sim.tracks.length, 2);
  assert.equal(sim.cars.length, 16, 'one car per brain per track');
  assert.equal(sim.carsOn(0).length, 8);
  assert.equal(sim.cars[0].track, tracks[0]);
  assert.equal(sim.cars[1].track, tracks[1]);
  assert.equal(sim.cars[0].net, sim.cars[1].net, 'both tracks drive the same brain');
  assert.notEqual(sim.cars[0].net, sim.cars[2].net, 'every brain gets a car on every track');

  const shapes = sim.nets.map((n) => n.weights.length);
  while (!sim.done) sim.step(1 / 60);
  sim.evolve();
  assert.equal(sim.generation, 1);
  assert.equal(sim.cars.length, 16, 'the population size is per brain, not per car');
  assert.deepEqual(sim.nets.map((n) => n.weights.length), shapes);
  assert.equal(sim.history.length, 1);
});

test('retask can add tracks without losing the brains', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 8, popSize: 4, maxTime: 0.5 });
  const brains = sim.nets.map((n) => n.weights.slice());
  sim.retask({ tracks: [makeTrack('Serpent'), makeTrack('Twister'), makeTrack('Gauntlet')] });
  assert.equal(sim.tracks.length, 3);
  assert.equal(sim.cars.length, 12);
  assert.deepEqual(sim.nets.map((n) => n.weights), brains, 'brains must survive');
  assert.equal(sim.alive, 12, 'cars spawn alive on every track');
});

test('a brain only counts as finished when it finished every track', () => {
  const tracks = [makeTrack('Serpent'), makeTrack('Twister')];
  const sim = new Simulation({ tracks, seed: 5, popSize: 2 });
  const [a0, a1, b0, b1] = sim.cars; // brain A on both tracks, then brain B
  Object.assign(a0, { finished: true, finishTime: 7 });
  Object.assign(a1, { finished: true, finishTime: 8 });
  Object.assign(b0, { finished: true, finishTime: 6 }); // b1 never finishes
  assert.equal(sim.bestLap, 15, 'the total of the brain that finished both tracks');
  assert.ok(sim.score(a0) + sim.score(a1) > sim.score(b0) + sim.score(b1), 'finishing every track wins');
  const champ = sim.champion();
  assert.equal(champ.lapTime, 15);
  assert.deepEqual(champ.weights, a0.net.weights);
  assert.equal(b1.finished, false);
});

test('past generations can be replayed without touching the live population', () => {
  const sim = new Simulation({ track: makeTrack('Serpent'), seed: 12, popSize: 4, maxTime: 0.3 });
  const finish = () => { while (!sim.done) sim.step(1 / 60); };

  assert.equal(sim.rewindable, 0, 'nothing to rewind before the first evolve');
  assert.equal(sim.previewAt(0), false, 'no past generation yet');

  finish(); sim.evolve();
  finish(); sim.evolve();
  assert.equal(sim.rewindable, 2);
  const live = sim.nets.slice();
  const liveGen = sim.generation;

  assert.equal(sim.previewAt(0), true);
  assert.equal(sim.preview, sim.past[0]);
  assert.notEqual(sim.nets, sim.past[0], 'the live population is untouched by a preview');
  assert.deepEqual(sim.nets, live);
  assert.equal(sim.generation, liveGen, 'previewing must not move the generation counter');
  assert.equal(sim.cars.length, 4);
  assert.equal(sim.cars[0].net, sim.past[0][0], 'the previewed cars drive the old brains');

  sim.resume();
  assert.equal(sim.preview, null);
  assert.deepEqual(sim.nets, live, 'resume keeps the live population');
  finish(); sim.evolve();
  assert.deepEqual(sim.past[2], live, 'the live population is what got bred');
  assert.equal(sim.generation, liveGen + 1);
});

test('only the last generations are kept, so a long run cannot grow forever', () => {
  const sim = new Simulation({ track: makeTrack('Speedway'), seed: 13, popSize: 2, maxTime: 0.05 });
  for (let i = 0; i < 30; i++) {
    while (!sim.done) sim.step(1 / 60);
    sim.evolve();
  }
  assert.equal(sim.generation, 30);
  assert.equal(sim.rewindable, 24, 'the history is capped');
  assert.equal(sim.previewAt(23), true, 'the newest kept generation is the one before the live one');
  assert.equal(sim.previewAt(24), false);

  // Evolving during a preview must not breed from it.
  sim.previewAt(0);
  const live = sim.nets;
  sim.evolve();
  assert.equal(sim.generation, 30, 'no generation is produced from a preview');
  assert.equal(sim.preview, null);
  assert.equal(sim.nets, live, 'the live population survives');
});
