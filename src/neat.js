import { Net } from './net.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const gaussian = (rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
const MAX_HIDDEN = 32, MAX_EDGES = 160, MAX_GENES = MAX_EDGES + MAX_HIDDEN * 2;
/** @typedef {{id: number, type: 'input'|'bias'|'hidden'|'output', splitFrom?: number, splitTo?: number}} NodeGene */
/** @typedef {{innovation: number, from: number, to: number, weight: number, enabled: boolean}} ConnectionGene */
/** @typedef {import('./net.js').BrainOptions} BrainOptions */
/** @typedef {import('./net.js').BrainState} BrainState */

// Shared by an evolutionary run: the same historical change gets the same IDs.
export class Innovations {
  constructor() {
    this.nextNode = 0;
    this.nextEdge = 0;
    this.nextGenome = 1;
    this.edges = new Map();
    this.endpoints = new Map();
    this.splits = new Map();
  }

  observe(nodes, connections) {
    for (const node of nodes) this.nextNode = Math.max(this.nextNode, node.id + 1);
    for (const edge of connections) {
      const pair = `${edge.from}:${edge.to}`;
      if ((this.edges.has(pair) && this.edges.get(pair) !== edge.innovation) || (this.endpoints.has(edge.innovation) && this.endpoints.get(edge.innovation) !== pair)) throw new Error('Conflicting NEAT innovations; adopt foreign genomes before crossing');
      this.edges.set(pair, edge.innovation);
      this.endpoints.set(edge.innovation, pair);
      this.nextEdge = Math.max(this.nextEdge, edge.innovation + 1);
    }
  }

  edge(from, to) {
    const key = `${from}:${to}`;
    if (!this.edges.has(key)) {
      this.edges.set(key, this.nextEdge);
      this.endpoints.set(this.nextEdge++, key);
    }
    return this.edges.get(key);
  }

  split(edge) {
    if (!this.splits.has(edge.innovation)) {
      const node = this.nextNode++;
      this.splits.set(edge.innovation, { node, incoming: this.edge(edge.from, node), outgoing: this.edge(node, edge.to) });
    }
    return this.splits.get(edge.innovation);
  }

  observeSplits(nodes) {
    for (const node of nodes) {
      if (node.splitFrom === undefined) continue;
      const innovation = this.edge(node.splitFrom, node.splitTo);
      const existing = this.splits.get(innovation);
      if (existing && existing.node !== node.id) throw new Error('Conflicting NEAT split ancestry');
      this.splits.set(innovation, { node: node.id, incoming: this.edge(node.splitFrom, node.id), outgoing: this.edge(node.id, node.splitTo) });
    }
  }
}

export class Genome extends Net {
  /** @param {number} inputs @param {number} outputs @param {NodeGene[]} nodes @param {ConnectionGene[]} connections
   * @param {BrainOptions} [options] @param {Innovations} [innovations] */
  constructor(inputs, outputs, nodes, connections, options = {}, innovations = new Innovations()) {
    super([inputs, outputs], connections.map((edge) => edge.weight), { ...options, id: options.id ?? innovations.nextGenome++ });
    innovations.nextGenome = Math.max(innovations.nextGenome, this.id + 1);
    this.kind = 'neat';
    this.nodes = nodes.map((node) => ({ ...node }));
    this.connections = connections.map((edge) => ({ ...edge }));
    this.innovations = innovations;
    innovations.observe(this.nodes, this.connections);
    innovations.observeSplits(this.nodes);
    this.compile();
  }

  compile() {
    this.index = new Map(this.nodes.map((node, i) => [node.id, i]));
    this.incoming = this.nodes.map(() => []);
    const outgoing = this.nodes.map(() => []);
    const indegree = this.nodes.map(() => 0);
    this.connections.forEach((edge, k) => {
      if (!edge.enabled) return;
      const from = this.index.get(edge.from), to = this.index.get(edge.to);
      this.incoming[to].push(k);
      outgoing[from].push(to);
      indegree[to]++;
    });
    this.order = indegree.flatMap((n, i) => n === 0 ? [i] : []);
    this.depths = this.nodes.map(() => 0);
    for (let k = 0; k < this.order.length; k++) {
      const i = this.order[k];
      for (const j of outgoing[i]) {
        this.depths[j] = Math.max(this.depths[j], this.depths[i] + 1);
        if (--indegree[j] === 0) this.order.push(j);
      }
    }
    if (this.order.length !== this.nodes.length) throw new Error('NEAT graph must be acyclic');
    const last = Math.max(1, ...this.depths);
    this.nodes.forEach((node, i) => { if (node.type === 'output') this.depths[i] = last; });
    this.layers = Array.from({ length: last + 1 }, (_, depth) => this.nodes.flatMap((_, i) => this.depths[i] === depth ? [i] : []));
    this.weights = this.connections.map((edge) => edge.weight);
  }

  /** @param {number[]} inputs @param {BrainState} [state] */
  values(inputs, state) {
    const values = this.nodes.map(() => 0);
    const weights = this.plasticity && state ? state.weights : this.weights;
    let input = 0;
    for (const i of this.order) {
      const node = this.nodes[i];
      if (node.type === 'input') values[i] = inputs[input++];
      else if (node.type === 'bias') values[i] = 1;
      else {
        let sum = this.memory ? this.memoryStrength * (state?.memory[i] ?? 0) : 0;
        for (const k of this.incoming[i]) sum += weights[k] * values[this.index.get(this.connections[k].from)];
        values[i] = Math.tanh(sum);
      }
    }
    return values;
  }

  /** @param {number[]} inputs @param {BrainState} [state] */
  evaluate(inputs, state) {
    const values = this.values(inputs, state);
    return this.layers.map((layer) => layer.map((i) => values[i]));
  }

  /** @param {number[]} inputs @param {BrainState} [state] */
  forward(inputs, state) {
    const values = this.values(inputs, state);
    if (state) {
      state.activations = this.layers.map((layer) => layer.map((i) => values[i]));
      state.memory = values;
      if (this.plasticity) this.connections.forEach((edge, k) => {
        if (edge.enabled) state.weights[k] = this.learnWeight(edge.weight, state.weights[k], values[this.index.get(edge.from)], values[this.index.get(edge.to)]);
      });
    }
    return this.nodes.flatMap((node, i) => node.type === 'output' ? [values[i]] : []);
  }

  clone() {
    return new Genome(this.sizes[0], this.sizes[1], this.nodes, this.connections, this.options(), this.innovations);
  }

  mutate(rate = this.mutationRate, sigma = this.mutationSigma, rng = Math.random) {
    this.adapt(rate, sigma, rng);
    for (const edge of this.connections) if (rng() < this.mutationRate) edge.weight = clamp(edge.weight + gaussian(rng) * this.mutationSigma, -4, 4);
    this.weights = this.connections.map((edge) => edge.weight);
    return this;
  }

  addConnection(rng = Math.random) {
    if (this.connections.length >= MAX_GENES) return false;
    if (this.connections.filter((edge) => edge.enabled).length >= MAX_EDGES) return false;
    const candidates = [];
    for (const from of this.nodes) for (const to of this.nodes) {
      if (from.type === 'output' || to.type === 'input' || to.type === 'bias' || from.id === to.id) continue;
      if (this.connections.some((edge) => edge.from === from.id && edge.to === to.id)) continue;
      const seen = new Set([to.id]), pending = [to.id];
      while (pending.length) {
        const id = pending.pop();
        for (const edge of this.connections) if (edge.enabled && edge.from === id && !seen.has(edge.to)) { seen.add(edge.to); pending.push(edge.to); }
      }
      if (!seen.has(from.id)) candidates.push([from.id, to.id]);
    }
    if (!candidates.length) return false;
    const [from, to] = candidates[Math.floor(rng() * candidates.length)];
    this.connections.push({ innovation: this.innovations.edge(from, to), from, to, weight: rng() * 2 - 1, enabled: true });
    this.compile();
    return true;
  }

  splitConnection(rng = Math.random) {
    if (this.connections.length + 2 > MAX_GENES) return false;
    if (this.nodes.filter((node) => node.type === 'hidden').length >= MAX_HIDDEN) return false;
    if (this.connections.filter((edge) => edge.enabled).length >= MAX_EDGES) return false;
    const choices = this.connections.filter((edge) => edge.enabled && !this.nodes.some((node) => node.id === this.innovations.splits.get(edge.innovation)?.node));
    if (!choices.length) return false;
    const edge = choices[Math.floor(rng() * choices.length)], split = this.innovations.split(edge);
    edge.enabled = false;
    this.nodes.push({ id: split.node, type: 'hidden', splitFrom: edge.from, splitTo: edge.to });
    this.connections.push(
      { innovation: split.incoming, from: edge.from, to: split.node, weight: 1, enabled: true },
      { innovation: split.outgoing, from: split.node, to: edge.to, weight: edge.weight, enabled: true });
    this.compile();
    return true;
  }

  static crossover(a, b, rng) {
    if (a.innovations !== b.innovations || a.sizes.join() !== b.sizes.join()) throw new Error('NEAT crossover requires matching dimensions and registry; adopt foreign genomes first');
    const other = new Map(b.connections.map((edge) => [edge.innovation, edge]));
    const connections = a.connections.map((edge) => {
      const match = other.get(edge.innovation);
      const child = { ...(match && rng() < 0.5 ? match : edge) };
      if (match && (!edge.enabled || !match.enabled)) child.enabled = rng() >= 0.75;
      return child;
    });
    // a is the fitter parent; taking its disjoint genes also preserves its DAG.
    // Re-enabling disabled genes can close a historical cycle, so admit them one at a time.
    const child = new Genome(a.sizes[0], a.sizes[1], a.nodes, connections.map((edge) => ({ ...edge, enabled: false })),
      { ...(rng() < 0.5 ? a : b).options(), id: undefined, parentIds: [a.id, b.id], birthGeneration: Math.max(a.birthGeneration, b.birthGeneration) + 1 }, a.innovations);
    let enabled = 0;
    for (let k = 0; k < connections.length; k++) {
      if (!connections[k].enabled || enabled >= MAX_EDGES) continue;
      child.connections[k].enabled = true;
      try { child.compile(); enabled++; } catch { child.connections[k].enabled = false; }
    }
    child.compile();
    return child;
  }

  toJSON() {
    return { ...super.toJSON(), nodes: this.nodes.map((node) => ({ ...node })), connections: this.connections.map((edge) => ({ ...edge })) };
  }
}

export function compatibilityDistance(a, b) {
  const genes = new Map(b.connections.map((edge) => [edge.innovation, edge]));
  let matches = 0, difference = 0;
  for (const edge of a.connections) {
    const match = genes.get(edge.innovation);
    if (match) { matches++; difference += Math.abs(edge.weight - match.weight); }
  }
  const count = Math.max(a.connections.length, b.connections.length);
  const normalizer = count < 20 ? 1 : count;
  return (a.connections.length + b.connections.length - 2 * matches) / normalizer + (matches ? 0.4 * difference / matches : 0);
}

export class NeatEvolution {
  constructor({ inputs, outputs, rng = Math.random, memory = false, plasticity = false }) {
    validateSizes([inputs, outputs]);
    if ((inputs + 1) * outputs > MAX_EDGES) throw new Error('NEAT initial graph exceeds 160 enabled edges');
    this.inputs = inputs;
    this.outputs = outputs;
    this.rng = rng;
    this.options = { memory, plasticity };
    this.innovations = new Innovations();
    /** @type {NodeGene[]} */
    this.baseNodes = Array.from({ length: inputs }, (_, id) => ({ id, type: 'input' }));
    this.baseNodes.push({ id: inputs, type: 'bias' });
    for (let i = 0; i < outputs; i++) this.baseNodes.push({ id: inputs + 1 + i, type: 'output' });
    this.innovations.observe(this.baseNodes, []);
    /** @type {WeakMap<Innovations, Map<number, number>>} */
    this.imports = new WeakMap();
    this.speciesCount = 0;
    this.generation = 0;
    this.nextSpecies = 1;
    this.maxSpecies = 1;
    this.targetSpecies = 1;
    this.compatibilityThreshold = 0.65;
    /** @type {{id: number, representative: Genome}[]} */
    this.species = [];
    /** @type {{type: string, generation: number, netId: number}[]} */
    this.events = [];
    this.latestStructuralChanges = this.events;
  }

  initial(popSize) {
    validatePopulation(popSize);
    this.maxSpecies = Math.max(1, Math.min(8, Math.floor(popSize / 6)));
    this.targetSpecies = Math.min(6, this.maxSpecies);
    const nodes = this.baseNodes;
    const nets = Array.from({ length: popSize }, () => {
      /** @type {ConnectionGene[]} */
      const connections = [];
      for (let from = 0; from <= this.inputs; from++) for (let j = 0; j < this.outputs; j++) {
        const to = this.inputs + 1 + j;
        connections.push({ innovation: this.innovations.edge(from, to), from, to, weight: this.rng() * 2 - 1, enabled: true });
      }
      return new Genome(this.inputs, this.outputs, nodes, connections, this.options, this.innovations);
    });
    this.classify(nets);
    return nets;
  }

  // Saved IDs are local to another run. Rebase by I/O role and split ancestry;
  // legacy hidden nodes without ancestry get fresh IDs, never false homologues.
  /** @param {Net} net @returns {Genome} */
  adopt(net) {
    if (!(net instanceof Genome) || net.sizes[0] !== this.inputs || net.sizes[1] !== this.outputs) throw new Error('NEAT adoption requires matching graph dimensions');
    if (net.innovations === this.innovations) return net;
    let mapped = this.imports.get(net.innovations);
    if (!mapped) {
      mapped = new Map();
      this.imports.set(net.innovations, mapped);
    }
    for (const type of ['input', 'bias', 'output']) {
      const targets = this.baseNodes.filter((node) => node.type === type);
      net.nodes.filter((node) => node.type === type).forEach((node, i) => mapped.set(node.id, targets[i].id));
    }
    const nodesById = new Map(net.nodes.map((node) => [node.id, node])), visiting = new Set();
    const resolve = (id) => {
      if (mapped.has(id)) return mapped.get(id);
      if (visiting.has(id)) throw new Error('NEAT split ancestry must be acyclic');
      visiting.add(id);
      const node = nodesById.get(id);
      let local;
      if (node.splitFrom !== undefined) {
        const from = resolve(node.splitFrom), to = resolve(node.splitTo);
        local = this.innovations.split({ innovation: this.innovations.edge(from, to), from, to }).node;
      } else local = this.innovations.nextNode++;
      mapped.set(id, local);
      visiting.delete(id);
      return local;
    };
    const nodes = net.nodes.map((node) => node.splitFrom === undefined
      ? { ...node, id: resolve(node.id) }
      : { ...node, id: resolve(node.id), splitFrom: resolve(node.splitFrom), splitTo: resolve(node.splitTo) });
    if (new Set(nodes.map((node) => node.id)).size !== nodes.length) throw new Error('NEAT nodes have duplicate split ancestry');
    const connections = net.connections.map((edge) => {
      const from = resolve(edge.from), to = resolve(edge.to);
      return { ...edge, from, to, innovation: this.innovations.edge(from, to) };
    });
    return new Genome(this.inputs, this.outputs, nodes, connections,
      { ...net.options(), id: undefined, parentIds: [], birthGeneration: this.generation, species: 0 }, this.innovations);
  }

  /** @param {Genome[]} nets */
  classify(nets) {
    const groups = this.species.map((species) => ({ ...species, members: /** @type {Genome[]} */ ([]) }));
    for (const net of nets) {
      let group = groups.find((candidate) => compatibilityDistance(net, candidate.representative) < this.compatibilityThreshold);
      if (!group && groups.length < this.maxSpecies) {
        group = { id: this.nextSpecies++, representative: net.clone(), members: [] };
        groups.push(group);
      }
      if (!group) group = groups.reduce((best, candidate) => compatibilityDistance(net, candidate.representative) < compatibilityDistance(net, best.representative) ? candidate : best);
      group.members.push(net);
      net.species = group.id;
    }
    const alive = groups.filter((group) => group.members.length);
    this.species = alive.map((group) => ({ id: group.id, representative: group.members[0].clone() }));
    this.speciesCount = alive.length;
    return alive;
  }

  /** @param {{net: Net, score: number}[]} ranked @param {number} popSize @returns {Genome[]} */
  breed(ranked, popSize) {
    validatePopulation(popSize);
    this.maxSpecies = Math.max(this.species.length, 1, Math.min(8, Math.floor(popSize / 6)));
    this.targetSpecies = Math.min(6, this.maxSpecies);
    if (!ranked.length) throw new Error('NEAT breeding requires scored genomes');
    const entries = ranked.map(({ net, score }) => {
      if (!(net instanceof Genome) || net.sizes[0] !== this.inputs || net.sizes[1] !== this.outputs) throw new Error('NEAT breeding requires matching graph dimensions');
      if (!Number.isFinite(score)) throw new Error('NEAT fitness must be finite');
      return { net: this.adopt(net), score };
    }).sort((a, b) => b.score - a.score);
    this.generation++;
    this.events = [];
    this.latestStructuralChanges = this.events;
    const scores = new Map(entries.map(({ net, score }) => [net, score]));
    const groups = this.classify(entries.map(({ net }) => net)).sort((a, b) => scores.get(b.members[0]) - scores.get(a.members[0])).slice(0, popSize);
    const floor = Math.min(...entries.map(({ score }) => score));
    const scale = Math.max(1, ...entries.map(({ score }) => Math.abs(score)));
    const shares = groups.map((group) => group.members.reduce((sum, net) => sum + Math.max(1e-6, scores.get(net) / scale - floor / scale + 1e-6), 0) / group.members.length);
    const total = shares.reduce((a, b) => a + b, 0);
    // One unmutated champion per extant species protects innovations while they mature.
    const children = groups.map((group) => group.members[0].clone());
    while (children.length < popSize) {
      let ticket = this.rng() * total, group = groups.at(-1);
      for (let i = 0; i < groups.length; i++) { ticket -= shares[i]; if (ticket <= 0) { group = groups[i]; break; } }
      const pool = group.members.slice(0, Math.max(1, Math.ceil(group.members.length / 2)));
      const pick = () => pool[Math.floor(this.rng() * pool.length)];
      let a = pick(), b = pick();
      if (scores.get(a) < scores.get(b)) [a, b] = [b, a];
      const child = Genome.crossover(a, b, this.rng);
      child.birthGeneration = this.generation;
      child.mutate(child.mutationRate, child.mutationSigma, this.rng);
      if (this.rng() < 0.2 && child.addConnection(this.rng)) this.events.push({ type: 'add-connection', generation: this.generation, netId: child.id });
      if (this.rng() < 0.16 && child.splitConnection(this.rng)) this.events.push({ type: 'add-node', generation: this.generation, netId: child.id });
      children.push(child);
    }
    this.events.splice(0, Math.max(0, this.events.length - 100));
    this.classify(children);
    // Normalized structural distances shrink as brains grow. Keep a useful,
    // bounded set of niches rather than letting a fixed threshold erase them.
    if (this.speciesCount < this.targetSpecies) this.compatibilityThreshold = Math.max(0.02, this.compatibilityThreshold * 0.85);
    else if (this.speciesCount > this.targetSpecies) this.compatibilityThreshold = Math.min(1.5, this.compatibilityThreshold * 1.1);
    return children;
  }
}

function validatePopulation(size) {
  if (!Number.isInteger(size) || size < 1 || size > 10000) throw new Error('Population size must be an integer from 1 to 10000');
}

function validateSizes(sizes) {
  if (!Array.isArray(sizes) || sizes.length < 2 || sizes.length > 32 || sizes.some((n) => !Number.isInteger(n) || n < 1 || n > 256)) throw new Error('Brain dimensions must contain 2–32 positive integer layers of at most 256 nodes');
  if (Net.sizeOf(sizes) > 1000000) throw new Error('Brain dimensions exceed the weight budget');
}

function validateOptions(data) {
  for (const key of ['memory', 'plasticity']) if (data[key] !== undefined && typeof data[key] !== 'boolean') throw new Error(`Brain ${key} must be boolean`);
  const ranges = { mutationRate: [0.001, 1], mutationSigma: [0.01, 2], learningRate: [0, 0.1], plasticityDecay: [0, 1], plasticityLimit: [0, 2], memoryStrength: [-1, 1] };
  for (const [key, [lo, hi]] of Object.entries(ranges)) if (data[key] !== undefined && (!Number.isFinite(data[key]) || data[key] < lo || data[key] > hi)) throw new Error(`Brain ${key} must be finite and between ${lo} and ${hi}`);
  for (const key of ['species', 'id', 'birthGeneration']) if (data[key] !== undefined && (!Number.isSafeInteger(data[key]) || data[key] < 0)) throw new Error(`Brain ${key} must be a nonnegative integer`);
  if (data.parentIds !== undefined && (!Array.isArray(data.parentIds) || data.parentIds.length > 2 || data.parentIds.some((id) => !Number.isSafeInteger(id) || id < 0))) throw new Error('Brain parentIds must contain at most two nonnegative integers');
}

/** Restore data only; never executable functions. @param {any} data @returns {Net} */
export function brainFromJSON(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('Brain must be an object');
  if (data.version !== undefined && data.version !== 1) throw new Error('Unsupported brain version');
  validateSizes(data.sizes);
  validateOptions(data);
  if (data.kind === 'dense' || data.kind === undefined) {
    if (!Array.isArray(data.weights) || data.weights.length !== Net.sizeOf(data.sizes) || data.weights.some((w) => !Number.isFinite(w))) throw new Error('Dense weights must be finite and match brain dimensions');
    return new Net(data.sizes.slice(), data.weights.slice(), data);
  }
  if (data.kind !== 'neat') throw new Error('Unknown brain kind');
  if (data.sizes.length !== 2) throw new Error('NEAT dimensions must specify inputs and outputs');
  if (!Array.isArray(data.nodes) || !Array.isArray(data.connections)) throw new Error('NEAT nodes and connections must be arrays');
  const [inputs, outputs] = data.sizes;
  if (data.nodes.length > inputs + outputs + MAX_HIDDEN + 1 || data.connections.length > MAX_GENES) throw new Error('NEAT graph exceeds bounded genome size');
  const ids = new Map(), innovations = new Set(), pairs = new Set();
  for (const node of data.nodes) {
    if (!node || !Number.isSafeInteger(node.id) || node.id < 0 || !['input', 'output', 'hidden', 'bias'].includes(node.type) || ids.has(node.id)) throw new Error('NEAT nodes require unique integer IDs and valid types');
    ids.set(node.id, node.type);
  }
  const count = (type) => data.nodes.filter((node) => node.type === type).length;
  if (count('input') !== inputs || count('output') !== outputs || count('bias') !== 1 || count('hidden') > MAX_HIDDEN) throw new Error('NEAT node types do not match dimensions or hidden-node bound');
  const ancestors = new Map(data.nodes.map((node) => [node.id, node])), visiting = new Set(), visited = new Set();
  const checkAncestry = (id) => {
    if (visited.has(id)) return;
    if (visiting.has(id)) throw new Error('NEAT split ancestry must be acyclic');
    const node = ancestors.get(id);
    if (node.splitFrom !== undefined || node.splitTo !== undefined) {
      if (node.type !== 'hidden' || !Number.isSafeInteger(node.splitFrom) || !Number.isSafeInteger(node.splitTo) || !ids.has(node.splitFrom) || !ids.has(node.splitTo) || node.splitFrom === node.splitTo) throw new Error('NEAT split ancestry requires valid distinct node endpoints');
      visiting.add(id);
      checkAncestry(node.splitFrom);
      checkAncestry(node.splitTo);
      visiting.delete(id);
    }
    visited.add(id);
  };
  for (const node of data.nodes) checkAncestry(node.id);
  let enabled = 0;
  for (const edge of data.connections) {
    if (!edge || !Number.isSafeInteger(edge.innovation) || edge.innovation < 0 || innovations.has(edge.innovation)) throw new Error('NEAT connections require unique integer innovation IDs');
    if (!ids.has(edge.from) || !ids.has(edge.to) || edge.from === edge.to || ids.get(edge.from) === 'output' || ['input', 'bias'].includes(ids.get(edge.to))) throw new Error('NEAT connection has invalid endpoints');
    if (!Number.isFinite(edge.weight) || typeof edge.enabled !== 'boolean') throw new Error('NEAT connection weights must be finite and enabled must be boolean');
    const pair = `${edge.from}:${edge.to}`;
    if (pairs.has(pair)) throw new Error('NEAT connections must have unique endpoints');
    pairs.add(pair);
    innovations.add(edge.innovation);
    if (edge.enabled) enabled++;
  }
  if (enabled > MAX_EDGES) throw new Error('NEAT graph exceeds 160 enabled edges');
  if (data.weights !== undefined && (!Array.isArray(data.weights) || data.weights.length !== data.connections.length || data.weights.some((weight, i) => !Number.isFinite(weight) || weight !== data.connections[i].weight))) throw new Error('NEAT weights must be finite and agree with connection genes');
  return new Genome(inputs, outputs, data.nodes, data.connections, data);
}
