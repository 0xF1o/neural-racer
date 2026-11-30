import test from 'node:test';
import assert from 'node:assert/strict';
import { Simulation } from '../src/sim.js';
import { Evaluation, trainingBatch, testTracks } from '../src/training.js';
import { makeTrack } from '../src/track.js';

test('finishing all tracks strictly outranks an arbitrarily fast partial championship', () => {
  const sim = new Simulation({ tracks: [makeTrack('Serpent'), makeTrack('Speedway')], popSize: 2 });
  const [a0, a1, b0, b1] = sim.cars;
  Object.assign(a0, { finished: true, finishTime: 19.9 });
  Object.assign(a1, { finished: true, finishTime: 19.9 });
  Object.assign(b0, { finished: true, finishTime: 0.01 });
  b1.progress = b1.track.length * 0.999;
  assert.equal(sim.rankedNets(1)[0], a0.net);
  assert.equal(sim.completionRate, 0.5);
});

test('training variations are reproducible and identical for competing brains', () => {
  const track = makeTrack('Speedway');
  const options = { track, popSize: 3, varied: true, seed: 56 };
  const a = new Simulation(options), b = new Simulation(options);
  const conditions = (c) => [c.x, c.y, c.angle, c.gripScale];
  assert.deepEqual(a.cars.map(conditions), b.cars.map(conditions));
  assert.deepEqual(conditions(a.cars[0]), conditions(a.cars[1]));
  assert.notDeepEqual(conditions(a.cars[0]), conditions(new Simulation({ track, popSize: 1 }).cars[0]));
  assert.equal(a.champion(), null, 'random starts must not produce comparable lap records');
});

test('challenge batches share seeds within a block and exclude holdout layouts', () => {
  const a = trainingBatch(0, 7), b = trainingBatch(4, 7), c = trainingBatch(5, 7);
  assert.deepEqual(a.map((t) => t.fingerprint()), b.map((t) => t.fingerprint()));
  assert.notEqual(a[1].fingerprint(), c[1].fingerprint());
  const holdouts = testTracks().map((t) => t.fingerprint());
  assert.ok(!holdouts.includes(a[1].fingerprint()));
  assert.ok(!holdouts.includes(c[1].fingerprint()));
});

test('held-out evaluation never evolves or changes population genomes', () => {
  const track = makeTrack('Speedway');
  const sim = new Simulation({ track, popSize: 3, memory: true, plasticity: true });
  const before = sim.nets.map((n) => n.toJSON());
  const evaluation = new Evaluation(sim.nets, { tracks: [track], maxTime: 0.2 });
  for (let i = 0; i < 20; i++) evaluation.step(1 / 60);
  assert.equal(evaluation.done, true);
  assert.equal(sim.generation, 0);
  assert.equal(sim.time, 0);
  assert.deepEqual(sim.nets.map((n) => n.toJSON()), before);
  assert.equal(evaluation.results.length, 3);
  assert.notEqual(evaluation.entries[0].cars[0].brainState, sim.cars[0].brainState);
});

test('NEAT drives, breeds, saves and reloads a full topology', () => {
  const sim = new Simulation({ track: makeTrack('Speedway'), breeding: 'neat', popSize: 12, maxTime: 0.2, seed: 8 });
  for (let g = 0; g < 3; g++) {
    for (let i = 0; !sim.done && i < 30; i++) sim.step(1 / 60);
    sim.evolve();
  }
  assert.equal(sim.nets.length, 12);
  assert.ok(sim.speciesCount > 0);
  Object.assign(sim.cars[0], { finished: true, finishTime: 10 });
  const champion = sim.champion();
  assert.equal(champion.brain.kind, 'neat');
  assert.equal(sim.loadChampion(champion.brain), true);
  assert.deepEqual(sim.cars[0].net.toJSON().weights, champion.brain.weights);
  const other = new Simulation({ track: sim.track, breeding: 'neat', popSize: 12, maxTime: 0.1, seed: 99 });
  assert.equal(other.loadChampion(champion.brain), true);
  for (let g = 0; g < 3; g++) {
    for (let i = 0; !other.done && i < 30; i++) other.step(1 / 60);
    other.evolve();
  }
  assert.equal(new Set(other.nets.map((n) => n.id)).size, 12, 'imported ancestry cannot collide with newborn IDs');
  for (const net of other.nets) assert.ok(net.forward(new Array(other.netSizes[0]).fill(0)).every(Number.isFinite));
});
