import test from 'node:test';
import assert from 'node:assert/strict';
import { Track, editableTrack, makeTrack, minCurveRadius, randomChallenge, TRACK_NAMES } from '../src/track.js';
import { mulberry32 } from '../src/rng.js';

const rectangle = [{ x: 100, y: 100 }, { x: 900, y: 100 }, { x: 900, y: 600 }, { x: 100, y: 600 }];
const zones = [{ from: 0.1, to: 0.3, width: 24, grip: 0.6, transition: 0.04 }];
const near = (a, b, tolerance = 0.1) => assert.ok(Math.abs(a - b) < tolerance, `${a} differs from ${b}`);

test('uniform road clearance retains centerline distance semantics', () => {
  const track = new Track(rectangle, 40);
  assert.equal(track.widthAt(-100), 40);
  assert.equal(track.gripAt(track.length + 100), 1);
  for (const offset of [0, 20, 39, 45]) {
    near(track.fieldAt(500, 100 + offset), offset);
    near(track.clearanceAt(500, 100 + offset), 40 - offset);
  }
  assert.ok(track.clearanceAt(-1000, -1000) < 0);
});

test('width and grip ramp through explicit lap-fraction sectors and wrap', () => {
  const track = new Track(rectangle, 40, { zones });
  for (const [fraction, width, grip] of [[0.08, 40, 1], [0.1, 40, 1], [0.12, 32, 0.8], [0.14, 24, 0.6], [0.2, 24, 0.6], [0.28, 32, 0.8], [0.3, 40, 1]]) {
    near(track.widthAt(fraction * track.length), width);
    near(track.gripAt(fraction * track.length), grip);
    near(track.widthAt((fraction - 1) * track.length), width);
  }
});

test('variable-width edge and sensor clearance use local width, not the base width', () => {
  const track = new Track(rectangle, 40, { zones });
  const narrow = track.pointAt(track.length * 0.2), wide = track.pointAt(track.length * 0.05);
  near(track.fieldAt(narrow.x, narrow.y + 30), 30);
  assert.ok(track.clearanceAt(narrow.x, narrow.y + 30) < -5);
  assert.ok(track.clearanceAt(wide.x, wide.y + 30) > 9);
  near(track.clearanceAt(narrow.x, narrow.y + 23), 1);
  const sensor = (p) => {
    let distance = 0;
    for (let i = 0; i < 80; i++) {
      const clearance = track.clearanceAt(p.x, p.y + distance) - 6;
      if (clearance < 0.2) return distance;
      distance += Math.min(20, Math.max(0.1, clearance * 0.95));
    }
    assert.fail('sensor did not find the road edge');
  };
  near(sensor(narrow), 18, 0.5);
  near(sensor(wide), 34, 0.5);
  const taper = track.pointAt(track.length * 0.12);
  assert.ok(track.clearanceAt(taper.x, taper.y + 20) > 10);
  assert.ok(track.clearanceAt(taper.x, taper.y + 38) < 0);
});

test('abrupt zones and widening retain finite, queryable fields', () => {
  const track = new Track(rectangle, 30, { zones: [{ from: 0.1, to: 0.3, width: 50, transition: 0 }] });
  const p = track.pointAt(track.length * 0.2);
  assert.equal(track.widthAt(track.length * 0.2), 50);
  near(track.clearanceAt(p.x, p.y + 45), 5);
  assert.ok(Number.isFinite(track.clearanceAt(360, 145)));
  assert.ok(track.bounds().minY <= 30, 'bounds must include the widest sector');
});

test('named challenge circuits contain real straights and viable rounded corners', () => {
  for (const name of ['Brakepoint', 'Switchback', 'Alpine']) {
    assert.ok(TRACK_NAMES.includes(name));
    const track = makeTrack(name);
    assert.ok(track.length >= 1200 && track.length <= 4000, `${name}: ${track.length}`);
    assert.ok(track.segs.some((s) => s.len > 180), `${name} has no long straight`);
    assert.ok(minCurveRadius(track.points) >= 50 - 1e-6);
    assert.ok(track.controlPoints.length >= 4);
    assert.ok(track.zones.length > 0);
    for (let i = 0; i < 40; i++) {
      const p = track.pointAt(track.length * i / 40);
      assert.ok(track.clearanceAt(p.x, p.y) >= 21, `${name} has an undrivable centreline`);
    }
  }
  const alpine = makeTrack('Alpine');
  assert.ok(alpine.gripAt(alpine.length * 0.4) < 0.7);
  const radius = alpine.metadata.radius;
  assert.ok(radius[1] > radius[3] && radius[3] > radius[5], 'Alpine corners should tighten');
});

test('challenge layouts are deterministic by seed and diverse across seeds', () => {
  const a = randomChallenge(42), b = randomChallenge(42), c = makeTrack('Challenge', mulberry32(42));
  assert.equal(a.fingerprint(), b.fingerprint());
  assert.equal(a.fingerprint(), c.fingerprint());
  assert.equal(randomChallenge('alpine practice').fingerprint(), randomChallenge('alpine practice').fingerprint());
  const fingerprints = new Set(), layouts = new Set();
  for (let seed = 0; seed < 12; seed++) {
    const track = randomChallenge(seed);
    fingerprints.add(track.fingerprint());
    layouts.add(track.metadata.layout);
    assert.ok(track.length >= 1200 && track.length <= 4000);
    assert.ok(minCurveRadius(track.points) >= 50 - 1e-6);
  }
  assert.equal(fingerprints.size, 12);
  assert.equal(layouts.size, 3);
  assert.throws(() => randomChallenge(() => 1), /RNG/);
});

test('editable circuits validate before construction and preserve independent controls', () => {
  const controls = rectangle.map((p) => ({ ...p }));
  const track = editableTrack(controls, { halfWidth: 34, zones });
  controls[0].x += 10;
  assert.equal(track.controlPoints[0].x, 100);
  assert.equal(track.metadata.kind, 'rounded');
  assert.throws(() => editableTrack(rectangle.slice(0, 3)), /4–64/);
  assert.throws(() => editableTrack([{ x: NaN, y: 0 }, ...rectangle.slice(1)]), /finite/);
  assert.throws(() => editableTrack([rectangle[0], rectangle[2], rectangle[1], rectangle[3]]), /self-intersects/);
  assert.throws(() => editableTrack([rectangle[0], { x: 101, y: 100 }, ...rectangle.slice(2)]), /40 pixels/);
  assert.throws(() => editableTrack(rectangle, { halfWidth: 15 }), /half-width/);
  assert.throws(() => editableTrack(rectangle, { radius: 20 }), /radius/);
  assert.throws(() => editableTrack(rectangle, { zones: [{ from: 0.5, to: 0.2 }] }), /Surface zones/);
  assert.throws(() => editableTrack(rectangle, { zones: [{ from: 0.1, to: 0.3, grip: 0 }] }), /grip/);
  const tiny = rectangle.map((p) => ({ x: p.x / 5, y: p.y / 5 }));
  assert.throws(() => editableTrack(tiny), /tight|length/);
  const neck = [[100, 100], [400, 100], [400, 300], [700, 300], [700, 100], [1000, 100], [1000, 650], [700, 650], [700, 370], [400, 370], [400, 650], [100, 650]].map(([x, y]) => ({ x, y }));
  assert.throws(() => editableTrack(neck, { halfWidth: 38 }), /overlap|too close/);
});

test('fingerprints reflect geometry, width, grip, branches and obstacles, not object identity', () => {
  const base = new Track(rectangle, 40);
  assert.equal(base.fingerprint(), new Track(structuredClone(rectangle), 40, { name: 'Different label' }).fingerprint());
  const variants = [
    new Track(rectangle.map((p) => ({ x: p.x + 1, y: p.y })), 40),
    new Track(rectangle, 39),
    new Track(rectangle, 40, { zones }),
    new Track(rectangle, 40, { zones: [{ from: 0.1, to: 0.3, grip: 0.6 }] }),
    new Track(rectangle, 40, { branches: [[{ x: 300, y: 100 }, { x: 300, y: 200 }]] }),
    new Track(rectangle, 40, { obstacles: [{ x: 300, y: 100, r: 12 }] }),
  ];
  assert.equal(new Set([base, ...variants].map((t) => t.fingerprint())).size, variants.length + 1);
  const before = base.fingerprint();
  base.obstacles.push({ x: 400, y: 100, r: 12 });
  assert.notEqual(base.fingerprint(), before, 'later obstacle placement must be reflected');
});
