import test from 'node:test';
import assert from 'node:assert/strict';
import { defaultTrack } from '../src/track.js';
import { Car, CAR, SENSORS, setSensors } from '../src/car.js';
import { sizesFor } from '../src/sim.js';

const track = defaultTrack();
const spawn = () => {
  const p = track.pointAt(0);
  return new Car({ forward: () => [0, 1] }, p.x, p.y, p.angle, track.nearest(p.x, p.y).s, track);
};

test('every sensor set sizes the brain inputs it describes', () => {
  for (const [name, set] of Object.entries(SENSORS)) {
    assert.equal(setSensors(name), name);
    assert.equal(CAR.sensorAngles, set.angles);
    assert.equal(CAR.sensorMax, set.max);
    assert.equal(CAR.inputs, set.angles.length + 3, `${name} input count`);
    assert.deepEqual(sizesFor(2, 4), [set.angles.length + 3, 4, 4, 2], `${name} net shape`);

    const car = spawn();
    assert.equal(car.sensors.length, set.angles.length, `${name} sensor count`);
    car.update(1 / 60);
    for (const v of car.sensors) assert.ok(v >= 0 && v <= 1, `${name} sensor out of range: ${v}`);
    assert.ok(Math.min(...car.sensors) > 0.1, `${name} centre car sees a wall: ${car.sensors}`);
  }
  assert.equal(setSensors('nonsense'), 'Normal', 'unknown names fall back to the default');
  assert.equal(CAR.inputs, 8);
});

test('a longer reach reports the same wall as a smaller normalised distance', () => {
  setSensors('Normal');
  const near = spawn().readSensors();
  setSensors('Far');
  const far = spawn().readSensors();
  assert.equal(near.length, far.length);
  for (let i = 0; i < near.length; i++) assert.ok(far[i] <= near[i] + 1e-9, `ray ${i}: ${far[i]} > ${near[i]}`);
  assert.ok(Math.min(...far) < Math.min(...near), 'the far set must not saturate on the same wall');
  setSensors('Normal');
});
