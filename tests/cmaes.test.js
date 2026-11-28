import test from 'node:test';
import assert from 'node:assert/strict';
import { Cmaes } from '../src/cmaes.js';
import { Simulation, NET_SIZES, sizesFor } from '../src/sim.js';
import { makeTrack } from '../src/track.js';
import { Net } from '../src/net.js';

test('ask returns one candidate per lambda, each with dim weights', () => {
  const opt = new Cmaes({ dim: 7, popSize: 10, seed: 1 });
  const cands = opt.ask();
  assert.equal(cands.length, 10);
  for (const c of cands) assert.equal(c.length, 7);
  assert.notDeepEqual(cands[0], cands[1], 'candidates must be independent samples');
});

test('tell before ask is an error rather than silent nonsense', () => {
  const opt = new Cmaes({ dim: 3, popSize: 4, seed: 1 });
  assert.throws(() => opt.tell([1, 2, 3, 4]), /before ask/);
});

test('minimises a sphere in 74 dimensions', () => {
  const dim = 74;
  const target = Float64Array.from({ length: dim }, (_, i) => Math.sin(i) * 2);
  // Restarts off: this test is about convergence, and IPOP deliberately trades generations for escape.
  const opt = new Cmaes({ dim, popSize: 20, seed: 3, sigma: 0.8, patience: Infinity });
  let best = Infinity;
  for (let g = 0; g < 700; g++) {
    const fit = opt.ask().map((x) => -x.reduce((s, v, i) => s + (v - target[i]) ** 2, 0));
    opt.tell(fit);
    best = Math.min(best, -Math.max(...fit));
  }
  assert.ok(Math.sqrt(best) < 1e-6, `distance to optimum ${Math.sqrt(best)}`);
});

test('restarts when it stagnates, widening the population', () => {
  // Constant fitness: nothing can ever improve, so the optimiser must notice and restart.
  const opt = new Cmaes({ dim: 4, popSize: 10, seed: 1, patience: 5, maxLambda: 40 });
  for (let g = 0; g < 40; g++) opt.tell(opt.ask().map(() => 1));
  assert.ok(opt.restarts > 0, 'no restart on a completely flat landscape');
  assert.ok(opt.lambda > 10, `lambda did not widen: ${opt.lambda}`);
  assert.ok(opt.lambda <= 40, 'lambda must respect the cap');
});

test('does not restart while it is still improving', () => {
  const opt = new Cmaes({ dim: 6, popSize: 12, seed: 2, patience: 1000 });
  let best = Infinity;
  for (let g = 0; g < 120; g++) {
    const fit = opt.ask().map((x) => -x.reduce((s, v) => s + v * v, 0));
    opt.tell(fit);
    best = Math.min(best, -Math.max(...fit));
  }
  assert.equal(opt.restarts, 0);
  assert.ok(Math.sqrt(best) < 1e-4, `converged to ${Math.sqrt(best)}`);
});

test('minimises rosenbrock (needs a non-diagonal covariance)', () => {
  const opt = new Cmaes({ dim: 2, popSize: 20, seed: 2, sigma: 0.5, patience: Infinity });
  let best = Infinity;
  for (let g = 0; g < 400; g++) {
    const fit = opt.ask().map(([x, y]) => -((1 - x) ** 2 + 100 * (y - x * x) ** 2));
    opt.tell(fit);
    best = Math.min(best, -Math.max(...fit));
  }
  assert.ok(best < 1e-6, `rosenbrock value ${best}`);
});

test('the evolution path drives the rank-one update instead of staying at zero', () => {
  // hSigma gates the rank-one term and compares ||ps|| against chiN * (1.4 + 2/(dim+1)). Scaling chiN
  // only one side of it pins hSigma at 0, which leaves pc at exactly zero and runs CMA-ES rank-mu only.
  const dim = Net.sizeOf(NET_SIZES);
  const opt = new Cmaes({ dim, popSize: 20, seed: 3, patience: Infinity });
  for (let g = 0; g < 20; g++) opt.tell(opt.ask().map((x) => -x.reduce((s, v) => s + v * v, 0)));
  let norm = 0;
  for (let i = 0; i < dim; i++) norm += opt.pc[i] ** 2;
  assert.ok(Math.sqrt(norm) > 1e-9, 'pc never moved, so the rank-one update is dead');
});

test('an IPOP restart continues from the best point instead of a random mean', () => {
  const opt = new Cmaes({ dim: 4, popSize: 10, seed: 1, patience: 3, maxLambda: 40 });
  for (let g = 0; g < 20; g++) {
    const fit = opt.ask().map(() => 1); // flat: nothing can improve, so a restart is owed
    const best = Array.from(opt.lastAsked[0]);
    const restartsBefore = opt.restarts;
    opt.tell(fit);
    if (opt.restarts > restartsBefore) {
      assert.deepEqual(Array.from(opt.mean), best, 'restart mean must be the best point of the last generation');
      return;
    }
  }
  assert.fail('no restart on a completely flat landscape');
});

test('replace() makes tell() reward the point that was actually driven', () => {
  const run = (swap) => {
    const opt = new Cmaes({ dim: 3, popSize: 4, seed: 1 });
    opt.ask();
    if (swap) opt.replace(2, [7, 7, 7]);
    opt.tell([1, 2, 3, 0]); // candidate 2 was the winner
    return opt.mean;
  };
  const distance = (mean) => Math.hypot(mean[0] - 7, mean[1] - 7, mean[2] - 7);
  assert.ok(distance(run(true)) < distance(run(false)), 'the substituted point must be the one recombined');
});

test('loading a champion under CMA-ES keeps ask() and tell() describing the same cars', () => {
  const sizes = sizesFor(1, 8);
  const opt = new Cmaes({ dim: Net.sizeOf(sizes), popSize: 6, seed: 2, patience: Infinity });
  const sim = new Simulation({ track: makeTrack('Serpent'), popSize: 6, seed: 2, netSizes: sizes, optimiser: opt });
  const weights = new Array(Net.sizeOf(sizes)).fill(0.25);
  assert.equal(sim.loadChampion(weights), true);
  assert.deepEqual(Array.from(opt.lastAsked[0]), weights, 'the injected brain must be the candidate tell() scores');
});

test('drives a simulation, improving lap time and keeping the net shape', () => {
  const sizes = sizesFor(1, 8);
  const optimiser = new Cmaes({ dim: Net.sizeOf(sizes), popSize: 20, seed: 42 });
  const sim = new Simulation({ track: makeTrack('Serpent'), popSize: 20, seed: 42, netSizes: sizes, optimiser });
  assert.deepEqual(sim.cars[0].net.sizes, sizes);
  const laps = [];
  for (let g = 0; g < 30; g++) {
    while (!sim.done) sim.step(1 / 60);
    laps.push(sim.bestLap);
    sim.evolve();
    assert.deepEqual(sim.cars[0].net.sizes, sizes, 'shape must survive breeding');
  }
  const finished = laps.filter((t) => t != null);
  assert.ok(finished.length > 0, 'CMA-ES never finished a lap');
  assert.ok(Math.min(...finished) < Math.max(...finished), 'no improvement at all');
  assert.equal(optimiser.generation, 30);
});
