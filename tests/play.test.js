import test from 'node:test';
import assert from 'node:assert/strict';
import { makeTrack } from '../src/track.js';
import { Car, CAR } from '../src/car.js';
import { Net } from '../src/net.js';
import { mulberry32 } from '../src/rng.js';
import { Race, RIVAL_COUNT, humanController } from '../src/play.js';
import { NET_SIZES, Simulation } from '../src/sim.js';

const track = makeTrack('Serpent');
const keys = () => ({ left: false, right: false, gas: false, brake: false });
const rivals = (n = 3) => Array.from({ length: n }, () => Net.random(NET_SIZES, mulberry32(1)));

test('a race puts the human and the rivals on one track', () => {
  const race = new Race({ track, nets: rivals(), keys: keys });
  assert.equal(race.tracks.length, 1);
  assert.equal(race.cars.length, 4);
  assert.equal(race.rivals, 3);
  assert.equal(race.player, race.cars.at(-1), 'the player is drawn last');
  assert.deepEqual(race.carsOn(0), race.cars, 'the renderer asks for one cell');
  assert.deepEqual(race.leaders(), [race.player], 'the player is who the sensors are drawn for');
  assert.equal(race.leader, race.player);
  for (const car of race.cars) assert.equal(car.alive, true);
  assert.equal(race.lapPercent, 0);
});

test('the human controller turns key state into steer and throttle', () => {
  const k = keys();
  const controller = humanController(() => k);
  assert.deepEqual(controller.forward(), [0, 0], 'nothing pressed means coast');

  k.right = true; k.gas = true;
  assert.deepEqual(controller.forward(), [1, 1]);
  k.right = false; k.left = true;
  assert.deepEqual(controller.forward(), [-1, 1]);

  const p = track.pointAt(0);
  const car = new Car(controller, p.x, p.y, p.angle, 0, track);
  car.update(1 / 60);
  assert.ok(car.speed > 0, 'gas must accelerate');
  assert.ok(car.alive);
});

test('human and neural controllers can brake without reversing', () => {
  const p = track.pointAt(0);
  const at = (speed) => {
    const car = new Car({ forward: () => [0, 0] }, p.x, p.y, p.angle, 0, track);
    car.speed = speed;
    return car;
  };

  const braked = at(120);
  braked.update(1 / 60, 1);
  assert.ok(braked.speed < 120, `brake must slow the car, got ${braked.speed}`);

  const coasting = at(120);
  coasting.update(1 / 60, 0);
  assert.ok(coasting.speed < 120 && coasting.speed > braked.speed, 'coasting loses speed more slowly than braking');

  const stopped = at(0);
  stopped.update(1 / 60, 1);
  assert.equal(stopped.speed, 0, 'the brake must not drive the car backwards');
  const k = { ...keys(), brake: true };
  assert.deepEqual(humanController(() => k).forward(), [0, -1]);
  const ai = new Car({ forward: () => [0, -1] }, p.x, p.y, p.angle, 0, track);
  ai.speed = 120;
  ai.update(1 / 60);
  assert.equal(ai.speed, braked.speed, 'AI and human have the same braking force');
});

test('driving physics remain deterministic', () => {
  const run = (dt) => {
    const p = track.pointAt(0);
    const car = new Car(Net.random(NET_SIZES, mulberry32(7)), p.x, p.y, p.angle, 0, track);
    for (let i = 0; i < 40; i++) car.update(dt);
    return { speed: car.speed, x: car.x, y: car.y, angle: car.angle };
  };
  assert.deepEqual(run(1 / 60), run(1 / 60));
});

test('the race ends when the player finishes or crashes', () => {
  const race = new Race({ track, nets: rivals(2), keys: keys });
  Object.assign(race.player, { progress: track.length + 1 });
  race.step(1 / 60);
  assert.equal(race.done, true);
  assert.equal(race.result, 'finished');
  assert.equal(race.place, 1, 'nobody else finished');

  const crashed = new Race({ track, nets: rivals(2), keys: keys });
  crashed.player.alive = false;
  crashed.step(1 / 60);
  assert.equal(crashed.done, true);
  assert.equal(crashed.result, 'crashed');
});

test('restarting a race puts everyone back on the line', () => {
  const race = new Race({ track, nets: rivals(2), keys: keys });
  for (let i = 0; i < 60; i++) race.step(1 / 60);
  const moved = race.player.progress;
  race.start(rivals(2));
  assert.equal(race.time, 0);
  assert.equal(race.done, false);
  assert.equal(race.player.progress, 0, `player must reset, was ${moved}`);
  assert.equal(race.cars.length, 3);
});

test('rivals come from the trained population, best first', () => {
  const sim = new Simulation({ track, seed: 4, popSize: 6, maxTime: 0.5 });
  while (!sim.done) sim.step(1 / 60);
  const nets = sim.rankedNets(RIVAL_COUNT);
  assert.equal(nets.length, Math.min(RIVAL_COUNT, 6));
  assert.equal(nets[0], sim.leader.net, 'the front slot is the leader');
  assert.equal(sim.rankedNets(2).length, 2);
});

test('the race runs with whatever sensor set is active', () => {
  const k = keys();
  k.gas = true;
  const race = new Race({ track, nets: rivals(1), keys: () => k });
  for (let i = 0; i < 30; i++) race.step(1 / 60);
  assert.ok(race.player.speed > 0, 'the player must move on gas');
  assert.equal(race.player.inputs.length, CAR.inputs);
  assert.ok(race.rivalsRacing <= race.rivals);
});
