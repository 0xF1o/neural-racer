const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const gaussian = (rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(TAU * rng());

// Fully connected feed-forward network, tanh activations, weights in a flat array:
// per layer: [in*out weights, out biases].
export class Net {
  constructor(sizes, weights) {
    this.sizes = sizes;
    this.weights = weights;
  }

  static sizeOf(sizes) {
    let n = 0;
    for (let l = 0; l < sizes.length - 1; l++) n += sizes[l] * sizes[l + 1] + sizes[l + 1];
    return n;
  }

  static random(sizes, rng, scale = 0.8) {
    return new Net(sizes.slice(), Array.from({ length: Net.sizeOf(sizes) }, () => gaussian(rng) * scale));
  }

  forward(inputs) {
    return this.trace(inputs).at(-1);
  }

  // All layer activations, input layer first. Used by the network view.
  trace(inputs) {
    const layers = [inputs];
    let act = inputs;
    let offset = 0;
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nIn = this.sizes[l], nOut = this.sizes[l + 1];
      const out = new Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let sum = this.weights[offset + nIn * nOut + j];
        for (let i = 0; i < nIn; i++) sum += this.weights[offset + j * nIn + i] * act[i];
        out[j] = Math.tanh(sum);
      }
      offset += nIn * nOut + nOut;
      layers.push(out);
      act = out;
    }
    return layers;
  }

  clone() {
    return new Net(this.sizes.slice(), this.weights.slice());
  }

  mutate(rate, sigma, rng) {
    for (let i = 0; i < this.weights.length; i++) {
      if (rng() < rate) this.weights[i] = clamp(this.weights[i] + gaussian(rng) * sigma, -4, 4);
    }
    return this;
  }

  static crossover(a, b, rng) {
    return new Net(a.sizes.slice(), a.weights.map((w, i) => (rng() < 0.5 ? w : b.weights[i])));
  }
}
