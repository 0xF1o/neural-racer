import test from 'node:test';
import assert from 'node:assert/strict';
import { Net } from '../src/net.js';
import { Genome, NeatEvolution, brainFromJSON, compatibilityDistance } from '../src/neat.js';
import { NetView } from '../src/netview.js';
import { mulberry32 } from '../src/rng.js';

test('dense adaptive parameters are inherited, evolved, clamped and serialized', () => {
  const rng = mulberry32(34);
  const net = Net.random([3, 4, 2], rng, 0.8, { mutationRate: 0.3, mutationSigma: 0.4, memory: true, plasticity: true });
  const copy = net.clone();
  assert.equal(copy.mutationRate, net.mutationRate);
  assert.equal(copy.mutationSigma, net.mutationSigma);
  copy.mutate(copy.mutationRate, copy.mutationSigma, rng);
  assert.notEqual(copy.mutationRate, net.mutationRate);
  assert.notEqual(copy.mutationSigma, net.mutationSigma);
  copy.mutate(1000, 1000, rng);
  assert.equal(copy.mutationRate, 1);
  assert.equal(copy.mutationSigma, 2);
  copy.mutate(0, 0, rng);
  assert.equal(copy.mutationRate, 0.001);
  assert.equal(copy.mutationSigma, 0.01);
  const child = Net.crossover(net, copy, rng);
  assert.ok([net.mutationRate, copy.mutationRate].includes(child.mutationRate));
  assert.deepEqual(child.parentIds, [net.id, copy.id]);
  const restored = brainFromJSON(JSON.parse(JSON.stringify(net)));
  assert.deepEqual(restored.toJSON(), net.toJSON());
  assert.deepEqual(restored.forward([0.3, 0.2, 0.1]), net.forward([0.3, 0.2, 0.1]));
});

for (const kind of ['dense', 'neat']) {
  test(`${kind} memory and bounded plasticity are isolated per car, never modifying the genome`, () => {
    const net = kind === 'dense'
      ? new Net([1, 2], [0.5, 0.4, 0, 0], { memory: true, plasticity: true })
      : new NeatEvolution({ inputs: 1, outputs: 2, rng: mulberry32(56), memory: true, plasticity: true }).initial(1)[0];
    const before = net.toJSON(), left = net.createState(), right = net.createState();
    const first = net.forward([0.8], left);
    assert.deepEqual(net.forward([0.8], right), first);
    const idle = structuredClone(right);
    const second = net.forward([0.8], left);
    assert.notDeepEqual(first, second, 'recurrent activations feed the next step');
    for (let i = 0; i < 400; i++) net.forward([0.8], left);
    assert.notDeepEqual(left.weights, net.weights);
    for (let i = 0; i < left.weights.length; i++) assert.ok(Math.abs(left.weights[i] - net.weights[i]) <= net.plasticityLimit + 1e-12);
    assert.deepEqual(right, idle);
    assert.deepEqual(net.toJSON(), before);
    const fresh = net.createState();
    assert.deepEqual(net.forward([0.8], fresh), first);
    assert.notEqual(left.weights, right.weights);
    assert.notEqual(left.memory, right.memory);
  });
}

test('NEAT splits retain historical innovations and evaluate an acyclic grown topology', () => {
  const evolution = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(123) });
  const [base] = evolution.initial(6);
  assert.ok(base instanceof Genome);
  const a = base.clone(), b = base.clone();
  assert.equal(a.splitConnection(() => 0), true);
  assert.equal(b.splitConnection(() => 0), true);
  assert.deepEqual(a.nodes, b.nodes);
  assert.deepEqual(a.connections.map((edge) => edge.innovation), b.connections.map((edge) => edge.innovation));
  assert.equal(a.addConnection(() => 0), true);
  assert.ok(compatibilityDistance(base, a) > 0);
  assert.equal(compatibilityDistance(a, a), 0);
  const out = a.forward([0.25, -0.5]);
  assert.equal(out.length, 2);
  assert.ok(out.every((value) => Number.isFinite(value) && Math.abs(value) <= 1));
  const copy = brainFromJSON(JSON.parse(JSON.stringify(a)));
  assert.deepEqual(copy.toJSON(), a.toJSON());
  assert.deepEqual(copy.forward([0.25, -0.5]), out);
  const child = Genome.crossover(a, base, mulberry32(9));
  assert.deepEqual(child.connections.map((edge) => edge.innovation), a.connections.map((edge) => edge.innovation));
  assert.ok(child.forward([0.25, -0.5]).every(Number.isFinite));
});

test('NEAT structural growth stays bounded and every intermediate graph evaluates', () => {
  const [net] = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(18) }).initial(1);
  assert.ok(net instanceof Genome);
  const rng = mulberry32(190);
  for (let i = 0; i < 260; i++) {
    net.splitConnection(rng);
    net.addConnection(rng);
    assert.ok(net.nodes.filter((node) => node.type === 'hidden').length <= 32);
    assert.ok(net.connections.filter((edge) => edge.enabled).length <= 160);
    assert.ok(net.forward([0.3, -0.1]).every(Number.isFinite));
  }
  assert.equal(net.nodes.filter((node) => node.type === 'hidden').length, 32);
  assert.deepEqual(brainFromJSON(net.toJSON()).forward([0.3, -0.1]), net.forward([0.3, -0.1]));
});

test('NEAT breeds structural diversity and protects even low-scoring species champions', () => {
  const evolution = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(543) });
  let population = evolution.initial(18);
  const minority = population[0];
  assert.ok(minority instanceof Genome);
  minority.splitConnection(() => 0);
  minority.splitConnection(() => 0);
  let sawGrowth = false, sawSpecies = false;
  for (let generation = 0; generation < 12; generation++) {
    population = evolution.breed(population.map((net, i) => ({ net, score: -i - 1 })), 18);
    assert.equal(population.length, 18);
    assert.ok(population.every((net) => net instanceof Genome && net.forward([0.2, -0.2]).every(Number.isFinite)));
    sawGrowth ||= evolution.events.some((event) => event.type === 'add-node');
    sawSpecies ||= evolution.speciesCount > 1;
  }
  assert.ok(sawGrowth, 'breeding actually introduces hidden nodes');
  assert.ok(sawSpecies, 'structurally different brains occupy separate species');
  const ranked = population.map((net, i) => ({ net, score: i }));
  const groups = evolution.classify(population);
  const champions = groups.map((group) => group.members.reduce((a, b) => population.indexOf(a) > population.indexOf(b) ? a : b).id);
  const next = evolution.breed(ranked, 18);
  for (const id of champions) assert.ok(next.some((net) => net.id === id), `species champion ${id} survives`);
});

test('adoption rebases independent histories without confusing colliding node or innovation IDs', () => {
  const rng = mulberry32(221);
  const evolution = new NeatEvolution({ inputs: 2, outputs: 2, rng });
  const population = evolution.initial(9), local = population[0];
  const [foreign] = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(222), memory: true, plasticity: true }).initial(1);
  local.splitConnection(() => 0);
  foreign.splitConnection(() => 0.999);
  assert.equal(local.nodes.at(-1).id, foreign.nodes.at(-1).id, 'independent histories collide before rebasing');
  assert.throws(() => Genome.crossover(local, foreign, rng), /adopt/);
  const restored = brainFromJSON(JSON.parse(JSON.stringify(foreign))), snapshot = restored.toJSON();
  const adopted = evolution.adopt(restored);
  assert.notEqual(adopted.nodes.at(-1).id, local.nodes.at(-1).id, 'different splits are not homologous');
  assert.deepEqual(adopted.forward([0.3, -0.8]), foreign.forward([0.3, -0.8]));
  assert.equal(adopted.memory, true);
  assert.equal(adopted.plasticity, true);
  assert.deepEqual(restored.toJSON(), snapshot, 'adoption does not mutate the source');
  assert.equal(evolution.adopt(adopted), adopted, 'already owned genomes keep their identity');
  for (const edge of adopted.connections) {
    const match = local.connections.find((candidate) => candidate.innovation === edge.innovation);
    if (match) assert.deepEqual([edge.from, edge.to], [match.from, match.to]);
  }
  const [sameHistory] = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(223) }).initial(1);
  sameHistory.splitConnection(() => 0);
  const homologous = evolution.adopt(brainFromJSON(sameHistory.toJSON()));
  assert.equal(homologous.nodes.at(-1).id, local.nodes.at(-1).id, 'the same split remains homologous across runs');
  assert.deepEqual(homologous.connections.map((edge) => edge.innovation), local.connections.map((edge) => edge.innovation));
  const legacy = foreign.toJSON();
  for (const node of legacy.nodes) { delete node.splitFrom; delete node.splitTo; }
  const legacyAdopted = evolution.adopt(brainFromJSON(legacy));
  assert.deepEqual(legacyAdopted.forward([0.3, -0.8]), foreign.forward([0.3, -0.8]));
  assert.notEqual(legacyAdopted.nodes.at(-1).id, local.nodes.at(-1).id, 'legacy hidden nodes use conservative fresh identities');
  assert.notEqual(legacyAdopted.nodes.at(-1).id, adopted.nodes.at(-1).id);
  assert.equal(adopted.splitConnection(rng), true);
  assert.equal(local.splitConnection(rng), true);
  const crossed = Genome.crossover(adopted, local, rng);
  assert.ok(crossed.forward([0.3, -0.8]).every(Number.isFinite));
  let next = [...population.slice(0, 6), adopted, homologous, legacyAdopted];
  for (let generation = 0; generation < 5; generation++) {
    next = evolution.breed(next.map((net, i) => ({ net, score: -i })), 9);
    assert.ok(next.every((net) => net.forward([0.3, -0.8]).every(Number.isFinite)));
    for (const net of next) for (const edge of net.connections) assert.equal(evolution.innovations.edges.get(`${edge.from}:${edge.to}`), edge.innovation);
  }
  const freshEvolution = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(224) });
  const importedFirst = freshEvolution.adopt(foreign);
  const afterImport = freshEvolution.initial(3);
  assert.ok(!afterImport.some((net) => net.id === importedFirst.id), 'adoption also works before initial population creation');
});

test('NEAT owns unique newborn IDs and records actual crossover parents and structural event identities', () => {
  const evolution = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(321) });
  let population = evolution.initial(12);
  const [foreign] = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(322) }).initial(1);
  const imported = evolution.adopt(brainFromJSON(foreign.toJSON()));
  assert.ok(!population.some((net) => net.id === imported.id));
  assert.deepEqual(imported.parentIds, [], 'foreign lineage IDs are not mistaken for local ancestors');
  population[0] = imported;
  const seen = new Set(population.map((net) => net.id)), actualParents = new Map();
  const crossover = Genome.crossover;
  let sawStructure = false;
  Genome.crossover = (a, b, rng) => {
    const child = crossover(a, b, rng);
    actualParents.set(child.id, [a.id, b.id]);
    return child;
  };
  try {
    for (let generation = 0; generation < 8; generation++) {
      const parents = new Set(population.map((net) => net.id));
      population = evolution.breed(population.map((net, i) => ({ net, score: population.length - i })), 12);
      assert.equal(new Set(population.map((net) => net.id)).size, population.length);
      for (const net of population) {
        if (parents.has(net.id)) continue;
        assert.ok(!seen.has(net.id), 'newborn IDs are never reused');
        assert.deepEqual(net.parentIds, actualParents.get(net.id));
        assert.ok(net.parentIds.every((id) => parents.has(id) && id !== net.id));
        seen.add(net.id);
      }
      for (const event of evolution.latestStructuralChanges) {
        sawStructure = true;
        const child = population.find((net) => net.id === event.netId);
        assert.ok(child, 'structural events refer to the actual child');
        assert.deepEqual(child.parentIds, actualParents.get(child.id));
        assert.equal(child.birthGeneration, event.generation);
      }
    }
    assert.ok(sawStructure);
  } finally {
    Genome.crossover = crossover;
  }
});

test('natural NEAT divergence maintains useful species with normalized large-genome distances', () => {
  const evolution = new NeatEvolution({ inputs: 19, outputs: 2, rng: mulberry32(431) });
  let population = evolution.initial(60), sawGrowth = false;
  const counts = [], inputs = Array.from({ length: 19 }, (_, i) => Math.sin(i));
  for (let generation = 0; generation < 45; generation++) {
    population = evolution.breed(population.map((net) => {
      const [steer, drive] = net.forward(inputs);
      return { net, score: -Math.abs(steer - 0.25) - Math.abs(drive - 0.75) };
    }), 60);
    counts.push(evolution.speciesCount);
    sawGrowth ||= evolution.events.some((event) => event.type === 'add-node');
  }
  assert.ok(sawGrowth);
  assert.ok(counts.every((count) => count >= 1 && count <= 8), 'species remain bounded');
  assert.ok(counts.slice(-15).filter((count) => count >= 3).length >= 10, `natural diversity persists: ${counts}`);
});

test('brain loading rejects malformed dimensions, nonfinite parameters and cyclic graphs', () => {
  assert.throws(() => brainFromJSON({ sizes: [1, 0], weights: [] }), /dimensions/);
  assert.throws(() => brainFromJSON({ sizes: [1, 2], weights: [1, 2, 3, NaN] }), /finite/);
  assert.throws(() => brainFromJSON({ sizes: [1, 2], weights: [1, 2, 3, 4], mutationSigma: Infinity }), /mutationSigma/);
  const [net] = new NeatEvolution({ inputs: 1, outputs: 2, rng: mulberry32(8) }).initial(1);
  assert.ok(net instanceof Genome);
  net.splitConnection(() => 0);
  net.splitConnection(() => 0);
  const data = net.toJSON(), hidden = data.nodes.filter((node) => node.type === 'hidden');
  data.connections.push(
    { innovation: 1000, from: hidden[0].id, to: hidden[1].id, weight: 1, enabled: true },
    { innovation: 1001, from: hidden[1].id, to: hidden[0].id, weight: 1, enabled: true });
  delete data.weights;
  assert.throws(() => brainFromJSON(data), /acyclic|unique endpoints/);
  const invalid = net.toJSON();
  invalid.connections[0].weight = Infinity;
  assert.throws(() => brainFromJSON(invalid), /finite/);
});

test('trace and both network diagrams observe activations without advancing state', () => {
  const previousWindow = globalThis.window;
  let lines = 0, arcs = 0;
  const ctx = {
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() { lines++; },
    stroke() {}, fill() {}, arc() { arcs++; }, strokeStyle: '', fillStyle: '', lineWidth: 0,
  };
  const canvas = { clientWidth: 320, clientHeight: 180, width: 0, height: 0, getContext: () => ctx };
  globalThis.window = /** @type {any} */ ({ devicePixelRatio: 1 });
  try {
    const view = new NetView(canvas);
    const dense = Net.random([2, 3, 2], mulberry32(4), 0.8, { memory: true, plasticity: true });
    const [graph] = new NeatEvolution({ inputs: 2, outputs: 2, rng: mulberry32(1), memory: true, plasticity: true }).initial(1);
    assert.ok(graph instanceof Genome);
    graph.splitConnection(() => 0);
    for (const net of [dense, graph]) {
      const state = net.createState(), unused = structuredClone(state), weights = net.weights.slice();
      net.trace([0.2, 0.4], state);
      view.draw(net, [0.2, 0.4], state);
      assert.deepEqual(state, unused, 'preview does not initialize runtime state');
      net.forward([0.2, 0.4], state);
      const before = structuredClone(state);
      for (let i = 0; i < 4; i++) {
        assert.deepEqual(net.trace([0.2, 0.4], state), before.activations);
        view.draw(net, [0.2, 0.4], state);
      }
      assert.deepEqual(state, before);
      assert.deepEqual(net.weights, weights);
    }
    assert.ok(lines > 0);
    assert.ok(arcs > 0);
  } finally {
    globalThis.window = previousWindow;
  }
});
