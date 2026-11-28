import test from 'node:test';
import assert from 'node:assert/strict';
import { Champion } from '../src/champion.js';

const KEY = 'neural-racer-champions-v2';
const OLD_KEY = 'neural-racer-champion-v1';

// champion.js only touches localStorage inside its functions, so a stub is enough for Node.
const memory = () => {
  const data = new Map();
  globalThis.localStorage = /** @type {any} */ ({
    getItem: (k) => (data.has(k) ? data.get(k) : null),
    setItem: (k, v) => data.set(k, String(v)),
    removeItem: (k) => data.delete(k),
  });
  return data;
};

const record = (lapTime, over = {}) => ({ lapTime, laps: 1, track: 'Serpent', sizes: [8, 8, 2], weights: [0.5, -0.5], ...over });

test('each task keeps its own champion', () => {
  memory();
  Champion.save('Serpent|1', record(7));
  Champion.save('Figure 8|1', record(4));
  assert.equal(Champion.load('Serpent|1').lapTime, 7, 'a faster lap on another track must not overwrite it');
  assert.equal(Champion.load('Figure 8|1').lapTime, 4);
  assert.equal(Champion.load('Twister|1'), null, 'an unseen task has no champion');
  Champion.clear('Serpent|1');
  assert.equal(Champion.load('Serpent|1'), null);
  assert.equal(Champion.load('Figure 8|1').lapTime, 4, 'forgetting one task leaves the others');
});

test('a malformed record is ignored instead of thrown at startup', () => {
  const data = memory();
  for (const body of [
    '{"Serpent|1":{"lapTime":"fast"}}',
    '{"Serpent|1":{"lapTime":7,"sizes":[8,8,2],"weights":[0.5,"x"]}}',
    '{"Serpent|1":{"lapTime":7,"sizes":[8,8,2]}}',
    '{"Serpent|1":null}',
    'not json at all',
    '[1,2,3]',
  ]) {
    data.set(KEY, body);
    assert.equal(Champion.load('Serpent|1'), null, `accepted ${body}`);
  }
});

test('the old single-slot champion is migrated to its task', () => {
  const data = memory();
  data.set(OLD_KEY, JSON.stringify(record(6.5, { laps: 3, track: 'Twister' })));
  assert.equal(Champion.load('Twister|3').lapTime, 6.5);
  assert.equal(data.has(OLD_KEY), false, 'the old key is cleaned up');
  assert.equal(Champion.load('Serpent|1'), null);
  assert.equal(Champion.load('Twister|3').lapTime, 6.5, 'a second read still sees it');
});

test('a malformed old record does not stop the migration', () => {
  const data = memory();
  data.set(OLD_KEY, '{"lapTime":null}');
  assert.equal(Champion.load('Serpent|1'), null);
  Champion.save('Serpent|1', record(9));
  assert.equal(Champion.load('Serpent|1').lapTime, 9);
});
