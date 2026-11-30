import test from 'node:test';
import assert from 'node:assert/strict';
import { Car } from '../src/car.js';
import { makeTrack } from '../src/track.js';

const track = makeTrack('Speedway');
const carAt = (drive, steer = 0, speed = 120) => {
  const p = track.pointAt(0);
  const car = new Car({ forward: () => [steer, drive] }, p.x, p.y, p.angle, 0, track);
  car.speed = speed;
  return car;
};

test('signed drive accelerates, coasts with drag and brakes without reversing', () => {
  const gas = carAt(1), coast = carAt(0), brake = carAt(-1);
  for (const car of [gas, coast, brake]) car.update(1 / 60);
  assert.ok(gas.speed > 120);
  assert.ok(coast.speed < 120);
  assert.ok(brake.speed < coast.speed);
  const stopped = carAt(-1, 0, 0);
  stopped.update(1 / 60);
  assert.equal(stopped.speed, 0);
});

test('grip limits high speed turning and low grip causes more understeer', () => {
  const dry = carAt(0, 1, 240), wet = carAt(0, 1, 240);
  wet.gripScale = 0.45;
  const heading = dry.angle;
  dry.update(1 / 60);
  wet.update(1 / 60);
  assert.ok(dry.slip > 0);
  assert.ok(wet.slip > dry.slip);
  assert.ok(wet.angle - heading < dry.angle - heading);
  assert.ok(wet.speed < dry.speed);
  const stopped = carAt(0, 1, 0), before = stopped.angle;
  stopped.update(1 / 60);
  assert.equal(stopped.angle, before, 'steering cannot rotate a parked car');
});

test('car records bounded driving telemetry and an explicit crash reason', () => {
  const car = carAt(1);
  for (let i = 0; i < 10; i++) car.update(1 / 60);
  assert.ok(car.trail.length > 0);
  assert.equal(car.trail[0].brake, 0);
  const first = car.trail[0];
  car.trail = Array.from({ length: 3000 }, () => ({ ...first }));
  car.update(0.1);
  assert.ok(car.trail.length <= 3000, 'long runs must decimate telemetry instead of growing indefinitely');
  assert.deepEqual(car.trail[0], first, 'decimation preserves the start of the trajectory');
  car.finish();
  assert.equal(car.trail.at(-1).time, car.finishTime);
  assert.equal(car.trail.at(-1).x, car.x, 'the ghost includes the finish position');
  car.x += 1000;
  car.update(1 / 60);
  assert.equal(car.alive, false);
  assert.equal(car.crashReason, 'wall');
});
