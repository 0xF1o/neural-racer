import test from 'node:test';
import assert from 'node:assert/strict';
import { Champion } from '../src/champion.js';
import { Net } from '../src/net.js';
import { NeatEvolution } from '../src/neat.js';
import { mulberry32 } from '../src/rng.js';

const KEY = 'neural-racer-champions-v3';
const memory = () => {
  const data = new Map();
  globalThis.localStorage = /** @type {any} */ ({
    getItem: (k) => data.get(k) ?? null,
    setItem: (k, v) => data.set(k, String(v)),
  });
  return data;
};
const record = (lapTime, brain = Net.random([8, 8, 2], mulberry32(4))) => ({ lapTime, laps: 1, track: 'Serpent', brain: brain.toJSON() });

test('each layout/task keeps its own complete champion genome', () => {
  memory();
  Champion.save('Serpent|1', record(7));
  const neat = new NeatEvolution({ inputs: 8, outputs: 2, rng: mulberry32(1) });
  const brain = neat.initial(2)[0];
  Champion.save('Custom-geometry-hash|1', record(9, brain));
  assert.equal(Champion.load('Serpent|1').lapTime, 7);
  assert.deepEqual(Champion.load('Custom-geometry-hash|1').brain, brain.toJSON());
  Champion.clear('Serpent|1');
  assert.equal(Champion.load('Serpent|1'), null);
  assert.equal(Champion.load('Custom-geometry-hash|1').lapTime, 9);
});

test('old saves are not migrated and damaged new records can be forgotten', (t) => {
  const warning = t.mock.method(console, 'warn', () => {});
  const data = memory();
  data.set('neural-racer-champions-v2', JSON.stringify({ task: { lapTime: 1 } }));
  assert.equal(Champion.load('task'), null);
  for (const value of [
    { lapTime: 7, laps: 1, track: 'x', brain: { kind: 'dense', sizes: [8, 2], weights: [1] } },
    { ...record(7), lapTime: -1 },
    { ...record(7), ghosts: [{ key: 'x', time: 7, sectors: [], trail: [{ x: 'bad' }] }] },
    null,
  ]) {
    data.set(KEY, JSON.stringify({ task: value }));
    assert.equal(Champion.load('task'), null);
    assert.equal(Champion.has('task'), true);
    assert.equal(Champion.clear('task'), true);
    assert.equal(Champion.has('task'), false);
  }
  assert.equal(warning.mock.calls.length, 4);
});

test('blocked storage reports the failure and never claims a successful save', (t) => {
  const warning = t.mock.method(console, 'warn', () => {});
  memory();
  globalThis.localStorage.setItem = () => { throw new Error('quota exceeded'); };
  assert.equal(Champion.save('task', record(7)), false);
  assert.equal(warning.mock.calls.length, 1);
});
