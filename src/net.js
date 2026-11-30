const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const gaussian = (rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(TAU * rng());
let nextId = 1;

/**
 * Runtime state belongs to one car, never to its shared genome. `weights` are the
 * car's learned weights; `memory` and `activations` are updated only by forward.
 * @typedef {{weights: number[], memory: number[], activations: number[][]}} BrainState
 * @typedef {{memory?: boolean, plasticity?: boolean, mutationRate?: number, mutationSigma?: number,
 * learningRate?: number, plasticityDecay?: number, plasticityLimit?: number, memoryStrength?: number,
 * species?: number, id?: number, parentIds?: number[], birthGeneration?: number}} BrainOptions
 */

// Fully connected feed-forward network, tanh activations, weights in a flat array:
// per layer: [in*out weights, out biases].
export class Net {
  /** @param {number[]} sizes @param {number[]} weights @param {BrainOptions} [options] */
  constructor(sizes, weights, options = {}) {
    this.kind = 'dense';
    this.sizes = sizes;
    this.weights = weights;
    this.memory = options.memory ?? false;
    this.plasticity = options.plasticity ?? false;
    this.mutationRate = clamp(options.mutationRate ?? 0.15, 0.001, 1);
    this.mutationSigma = clamp(options.mutationSigma ?? 0.3, 0.01, 2);
    this.learningRate = clamp(options.learningRate ?? 0.015, 0, 0.1);
    this.plasticityDecay = clamp(options.plasticityDecay ?? 0.995, 0, 1);
    this.plasticityLimit = clamp(options.plasticityLimit ?? 0.75, 0, 2);
    this.memoryStrength = clamp(options.memoryStrength ?? 0.5, -1, 1);
    this.species = options.species ?? 0;
    this.id = options.id ?? nextId++;
    nextId = Math.max(nextId, this.id + 1);
    this.parentIds = options.parentIds?.slice() ?? [];
    this.birthGeneration = options.birthGeneration ?? 0;
  }

  static sizeOf(sizes) {
    let n = 0;
    for (let l = 0; l < sizes.length - 1; l++) n += sizes[l] * sizes[l + 1] + sizes[l + 1];
    return n;
  }

  /** @param {number[]} sizes @param {() => number} rng @param {number} [scale] @param {BrainOptions} [options] */
  static random(sizes, rng, scale = 0.8, options = {}) {
    return new Net(sizes.slice(), Array.from({ length: Net.sizeOf(sizes) }, () => gaussian(rng) * scale), options);
  }

  /** @returns {BrainState} */
  createState() {
    return { weights: this.weights.slice(), memory: [], activations: [] };
  }

  /** @param {number[]} inputs @param {BrainState} [state] */
  forward(inputs, state) {
    const layers = this.evaluate(inputs, state);
    if (state) {
      state.activations = [layers[0].slice(), ...layers.slice(1)];
      state.memory = layers.slice(1).flat();
      if (this.plasticity) this.learn(layers, state);
    }
    return layers.at(-1);
  }

  // Reading a diagram is deliberately observational, even for a learning brain.
  /** @param {number[]} inputs @param {BrainState} [state] */
  trace(inputs, state) {
    return state?.activations.length ? state.activations : this.evaluate(inputs, state);
  }

  /** @param {number[]} inputs @param {BrainState} [state] */
  evaluate(inputs, state) {
    const layers = [inputs];
    let act = inputs;
    let offset = 0, memoryOffset = 0;
    const weights = this.plasticity && state ? state.weights : this.weights;
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nIn = this.sizes[l], nOut = this.sizes[l + 1];
      const out = new Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let sum = weights[offset + nIn * nOut + j];
        for (let i = 0; i < nIn; i++) sum += weights[offset + j * nIn + i] * act[i];
        if (this.memory) sum += this.memoryStrength * (state?.memory[memoryOffset + j] ?? 0);
        out[j] = Math.tanh(sum);
      }
      offset += nIn * nOut + nOut;
      memoryOffset += nOut;
      layers.push(out);
      act = out;
    }
    return layers;
  }

  /** @param {number[][]} layers @param {BrainState} state */
  learn(layers, state) {
    let offset = 0;
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nIn = this.sizes[l], nOut = this.sizes[l + 1];
      for (let j = 0; j < nOut; j++) for (let i = 0; i < nIn; i++) {
        const k = offset + j * nIn + i;
        state.weights[k] = this.learnWeight(this.weights[k], state.weights[k], layers[l][i], layers[l + 1][j]);
      }
      offset += nIn * nOut + nOut;
    }
  }

  learnWeight(base, weight, pre, post) {
    const delta = (weight - base) * this.plasticityDecay + this.learningRate * pre * post;
    return clamp(base + clamp(delta, -this.plasticityLimit, this.plasticityLimit), -4, 4);
  }

  /** @returns {BrainOptions} */
  options() {
    const { memory, plasticity, mutationRate, mutationSigma, learningRate, plasticityDecay, plasticityLimit,
      memoryStrength, species, id, parentIds, birthGeneration } = this;
    return { memory, plasticity, mutationRate, mutationSigma, learningRate, plasticityDecay, plasticityLimit,
      memoryStrength, species, id, parentIds: parentIds.slice(), birthGeneration };
  }

  clone() {
    return new Net(this.sizes.slice(), this.weights.slice(), this.options());
  }

  adapt(rate, sigma, rng) {
    this.mutationRate = clamp(rate * Math.exp(gaussian(rng) * 0.15), 0.001, 1);
    this.mutationSigma = clamp(sigma * Math.exp(gaussian(rng) * 0.15), 0.01, 2);
  }

  mutate(rate = this.mutationRate, sigma = this.mutationSigma, rng = Math.random) {
    this.adapt(rate, sigma, rng);
    for (let i = 0; i < this.weights.length; i++) {
      if (rng() < this.mutationRate) this.weights[i] = clamp(this.weights[i] + gaussian(rng) * this.mutationSigma, -4, 4);
    }
    return this;
  }

  static crossover(a, b, rng) {
    if (a.kind !== 'dense' || b.kind !== 'dense' || a.sizes.join() !== b.sizes.join()) throw new Error('Dense crossover requires matching dense dimensions');
    const options = (rng() < 0.5 ? a : b).options();
    delete options.id;
    return new Net(a.sizes.slice(), a.weights.map((w, i) => (rng() < 0.5 ? w : b.weights[i])),
      { ...options, parentIds: [a.id, b.id], birthGeneration: Math.max(a.birthGeneration, b.birthGeneration) + 1 });
  }

  toJSON() {
    return { version: 1, kind: this.kind, sizes: this.sizes.slice(), weights: this.weights.slice(), ...this.options() };
  }
}
