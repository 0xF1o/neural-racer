import test from 'node:test';
import assert from 'node:assert/strict';
import { nextSteps, MAX_STEPS } from '../src/pace.js';

test('a slow frame banks at most one frame of work', () => {
  // 0.25s at Max asks for 9000 steps. Banking the excess is what kept Max running for seconds
  // after a slower speed was picked.
  const [steps, bank] = nextSteps(0, 0.25, 600);
  assert.equal(steps, MAX_STEPS);
  assert.ok(bank < 1, `bank ${bank} would keep the old speed alive`);
  for (let i = 0; i < 100; i++) {
    const [s, b] = nextSteps(bank, 0.25, 600);
    assert.equal(s, MAX_STEPS);
    assert.ok(b < 1, `bank grew to ${b}`);
  }
});

test('the bank cannot be refilled by a speed change', () => {
  let bank = 0;
  for (let i = 0; i < 20; i++) [, bank] = nextSteps(bank, 0.25, 600);
  const [steps] = nextSteps(bank, 1 / 60, 25);
  assert.ok(steps <= 25, `25x ran ${steps} steps in its first frame`);
});

test('a normal frame runs exactly the requested steps', () => {
  assert.deepEqual(nextSteps(0, 1 / 60, 1), [1, 0]);
  const [steps, bank] = nextSteps(0, 1 / 60, 25);
  assert.equal(steps, 25);
  assert.ok(bank < 1);
  // leftover fractions accumulate instead of being dropped
  assert.equal(nextSteps(0.9, 1 / 60, 1)[0], 1);
});
