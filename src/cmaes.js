import { mulberry32 } from './rng.js';

const gaussian = (rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
const clampEigen = (v) => Math.max(v, 1e-14);

// Jacobi eigenvalue decomposition of a symmetric matrix (row-major). Small and exact enough for the
// ~90x90 covariance of the default net, and it avoids pulling in a linear algebra dependency. Cost is
// O(sweeps * dim^3), so a wide brain gets expensive fast (see CMA_MAX_DIM in main.js).
function jacobi(source, n, sweeps = 12) {
  const a = Float64Array.from(source);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-18) continue;
        const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const kp = a[k * n + p], kq = a[k * n + q];
          a[k * n + p] = c * kp - s * kq;
          a[k * n + q] = s * kp + c * kq;
        }
        for (let k = 0; k < n; k++) {
          const pk = a[p * n + k], qk = a[q * n + k];
          a[p * n + k] = c * pk - s * qk;
          a[q * n + k] = s * pk + c * qk;
        }
        for (let k = 0; k < n; k++) {
          const kp = v[k * n + p], kq = v[k * n + q];
          v[k * n + p] = c * kp - s * kq;
          v[k * n + q] = s * kp + c * kq;
        }
      }
    }
  }
  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = a[i * n + i];
  return { values, vectors: v }; // vectors: column j is eigenvector j
}

// CMA-ES, (mu/mu_w, lambda) variant with full covariance, over a flat weight vector.
// Maximises the fitness it is told; internally everything is a minimisation of -fitness.
export class Cmaes {
  /** @param {{ dim: number, popSize?: number, seed?: number, sigma?: number, patience?: number, maxLambda?: number }} options */
  constructor({ dim, popSize = 60, seed = 1, sigma = 0.8, patience = 300, maxLambda = 120 }) {
    this.dim = dim;
    this.lambda = Math.max(2, popSize);
    this.baseLambda = this.lambda;
    this.maxLambda = maxLambda;
    this.patience = patience;
    this.sigma0 = sigma;
    this.rng = mulberry32(seed);
    this.restarts = 0;
    this.generation = 0;
    this.bestEver = -Infinity;
    this.stale = 0;
    this.#reset(sigma);
  }

  // Wider population, reset covariance and paths (IPOP). The mean continues from the best point
  // found so far when one is given, so a restart keeps what the search has learned.
  #reset(sigma, mean = null) {
    const { dim } = this;
    this.sigma = sigma;
    this.mean = mean
      ? Float64Array.from(mean)
      : Float64Array.from({ length: dim }, () => gaussian(this.rng) * 0.8);
    this.cov = new Float64Array(dim * dim);
    for (let i = 0; i < dim; i++) this.cov[i * dim + i] = 1;
    this.pc = new Float64Array(dim);
    this.ps = new Float64Array(dim);
    this.decomp = null;
    this.lastAsked = null;
    this.#setup(this.lambda);
  }

  #setup(lambda) {
    const dim = this.dim;
    const mu = (this.mu = Math.floor(lambda / 2));
    const raw = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
    const total = raw.reduce((a, b) => a + b, 0);
    this.weights = raw.map((w) => w / total);
    this.muEff = 1 / this.weights.reduce((sum, w) => sum + w * w, 0);

    const me = this.muEff;
    this.cSigma = (me + 2) / (dim + me + 5);
    this.dSigma = 1 + 2 * Math.max(0, Math.sqrt((me - 1) / (dim + 1)) - 1) + this.cSigma;
    this.cC = (4 + me / dim) / (dim + 4 + (2 * me) / dim);
    this.c1 = 2 / ((dim + 1.3) * (dim + 1.3) + me);
    this.cMu = Math.min(1 - this.c1, (2 * (me - 2 + 1 / me)) / ((dim + 2) * (dim + 2) + me));
    this.chiN = Math.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim * dim));
  }

  // C = B diag(values) B^T, decomposed once per generation and reused by tell().
  #decompose() {
    if (!this.decomp) this.decomp = jacobi(this.cov, this.dim);
    return this.decomp;
  }

  // Candidates as flat weight arrays.
  ask() {
    const { dim, lambda, mean, sigma } = this;
    const { values, vectors } = this.#decompose();
    const scale = new Float64Array(dim);
    for (let i = 0; i < dim; i++) scale[i] = Math.sqrt(clampEigen(values[i]));

    const candidates = [];
    for (let k = 0; k < lambda; k++) {
      const z = new Float64Array(dim);
      for (let i = 0; i < dim; i++) z[i] = gaussian(this.rng);
      const out = new Float64Array(dim);
      for (let i = 0; i < dim; i++) {
        let acc = 0;
        for (let j = 0; j < dim; j++) acc += vectors[i * dim + j] * scale[j] * z[j];
        out[i] = mean[i] + sigma * acc;
      }
      candidates.push(out);
    }
    this.lastAsked = candidates;
    return candidates.map((c) => Array.from(c));
  }

  // Swap one candidate of the last ask() before it is evaluated (e.g. injecting a saved brain), so
  // tell() still sees the point that was actually driven rather than the one ask() returned.
  replace(index, weights) {
    if (this.lastAsked) this.lastAsked[index] = Float64Array.from(weights);
  }

  // fitness: higher is better, in the same order as the last ask().
  tell(fitnesses) {
    if (!this.lastAsked) throw new Error('tell() before ask()');
    const { dim, mu, weights, mean, lastAsked } = this;
    const ranked = fitnesses.map((f, i) => ({ i, f })).sort((a, b) => b.f - a.f).slice(0, mu);

    const oldMean = Float64Array.from(mean);
    mean.fill(0);
    ranked.forEach(({ i }, r) => {
      const x = lastAsked[i];
      for (let k = 0; k < dim; k++) mean[k] += weights[r] * x[k];
    });
    const step = new Float64Array(dim);
    for (let i = 0; i < dim; i++) step[i] = (mean[i] - oldMean[i]) / this.sigma;

    const { values, vectors } = this.#decompose();
    const invSqrt = (vec) => {
      const tmp = new Float64Array(dim); // B^T vec
      for (let j = 0; j < dim; j++) {
        let acc = 0;
        for (let i = 0; i < dim; i++) acc += vectors[i * dim + j] * vec[i];
        tmp[j] = acc;
      }
      const out = new Float64Array(dim); // B diag(1/sqrt) tmp
      for (let i = 0; i < dim; i++) {
        let acc = 0;
        for (let j = 0; j < dim; j++) acc += vectors[i * dim + j] * (tmp[j] / Math.sqrt(clampEigen(values[j])));
        out[i] = acc;
      }
      return out;
    };
    const zStep = invSqrt(step);

    const me = this.muEff;
    for (let i = 0; i < dim; i++) {
      this.ps[i] = (1 - this.cSigma) * this.ps[i] + Math.sqrt(this.cSigma * (2 - this.cSigma) * me) * zStep[i];
    }
    let psNorm = 0;
    for (let i = 0; i < dim; i++) psNorm += this.ps[i] * this.ps[i];
    psNorm = Math.sqrt(psNorm);

    const gen = this.generation + 1;
    // The whole (1.4 + 2/(dim+1)) term is scaled by chiN: ||ps|| is ~chiN, so leaving chiN out of the
    // left factor keeps hSigma at 0 and kills the rank-one update.
    const hSigma = psNorm / Math.sqrt(1 - Math.pow(1 - this.cSigma, 2 * gen)) < (1.4 + 2 / (dim + 1)) * this.chiN ? 1 : 0;
    for (let i = 0; i < dim; i++) {
      this.pc[i] = (1 - this.cC) * this.pc[i] + hSigma * Math.sqrt(this.cC * (2 - this.cC) * me) * step[i];
    }

    const decay = 1 - this.c1 - this.cMu;
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        const c = this.cov[i * dim + j];
        this.cov[i * dim + j] = decay * c + this.c1 * (this.pc[i] * this.pc[j] + (1 - hSigma) * this.cC * (2 - this.cC) * c);
      }
    }
    ranked.forEach(({ i }, r) => {
      const w = weights[r];
      const x = lastAsked[i];
      const y = new Float64Array(dim);
      for (let k = 0; k < dim; k++) y[k] = (x[k] - oldMean[k]) / this.sigma;
      for (let a = 0; a < dim; a++) for (let b = 0; b < dim; b++) this.cov[a * dim + b] += this.cMu * w * y[a] * y[b];
    });

    this.sigma *= Math.exp((this.cSigma / this.dSigma) * (psNorm / this.chiN - 1));
    this.generation = gen;
    this.decomp = null; // covariance changed, re-decompose next ask()

    // IPOP restart: if nothing has improved for a while, start over around the best point seen, with
    // a wider population.
    const bestNow = Math.max(...fitnesses);
    const tol = 1e-9 * Math.max(1, Math.abs(this.bestEver));
    if (bestNow > this.bestEver + tol) {
      this.bestEver = bestNow;
      this.stale = 0;
    } else if (++this.stale >= this.patience) {
      let bestIndex = 0;
      fitnesses.forEach((f, i) => { if (f > fitnesses[bestIndex]) bestIndex = i; });
      this.stale = 0;
      this.restarts++;
      this.lambda = Math.min(this.maxLambda, this.lambda * 2);
      this.#reset(this.sigma0, lastAsked[bestIndex]);
    }
  }
}
