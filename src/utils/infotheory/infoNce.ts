// InfoNCE on correlated Gaussians, for InfoNceBound.astro and the information-theory post.
// Data: x ~ N(0, I_d) and y = ρ x + √(1 − ρ²) ε with ε ~ N(0, I_d), so every coordinate pair has
// correlation ρ and the true mutual information is I(X; Y) = −(d/2) ln(1 − ρ²) nats.
// The critic is the optimal one, f(x, y) = ln p(y | x) / p(y), so the only gap between the
// InfoNCE estimate and the truth comes from the batch size K: the estimate
//   Î_K = E[ f(x, y₁) − ln (1/K) Σ_j f(x, y_j) ]   (y₁ the positive, y₂..y_K from p(y))
// can never exceed ln K. Everything is seeded so the build is reproducible.

/** Small, fast seeded PRNG (mulberry32); returns floats in [0, 1). */
export function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/** Standard normal sampler (Box–Muller) driven by `rng`. */
export function normal(rng: () => number): () => number {
	let spare: number | undefined;
	return () => {
		if (spare !== undefined) {
			const s = spare;
			spare = undefined;
			return s;
		}
		const u = Math.max(rng(), 1e-300);
		const v = rng();
		const r = Math.sqrt(-2 * Math.log(u));
		spare = r * Math.sin(2 * Math.PI * v);
		return r * Math.cos(2 * Math.PI * v);
	};
}

/** True mutual information in nats of d independent pairs with correlation rho. */
export function gaussianMi(rho: number, d: number): number {
	return -(d / 2) * Math.log(1 - rho * rho);
}

export interface NcePoint {
	K: number;
	/** Monte Carlo mean of the InfoNCE estimate (nats). */
	estimate: number;
	/** Standard error of that mean. */
	se: number;
}

/** InfoNCE estimate with the optimal critic for each batch size in Ks. */
export function infoNceCurve(
	rho: number,
	d: number,
	Ks: readonly number[],
	trials: number | ((K: number) => number),
	seed: number,
): NcePoint[] {
	const trialsFor = typeof trials === "number" ? () => trials : trials;
	const rng = normal(mulberry32(seed));
	const s2 = 1 - rho * rho;
	const c0 = -0.5 * Math.log(s2);
	const s = Math.sqrt(s2);
	// ln p(y | x) − ln p(y), summed over coordinates.
	const critic = (x: Float64Array, y: Float64Array) => {
		let f = 0;
		for (let i = 0; i < d; i++) {
			const r = y[i] - rho * x[i];
			f += c0 - (r * r) / (2 * s2) + (y[i] * y[i]) / 2;
		}
		return f;
	};
	const x = new Float64Array(d);
	const y = new Float64Array(d);
	return Ks.map((K) => {
		const n = trialsFor(K);
		let sum = 0;
		let sum2 = 0;
		const scores = new Float64Array(K);
		for (let t = 0; t < n; t++) {
			for (let i = 0; i < d; i++) {
				x[i] = rng();
				y[i] = rho * x[i] + s * rng();
			}
			scores[0] = critic(x, y);
			for (let j = 1; j < K; j++) {
				for (let i = 0; i < d; i++) y[i] = rng();
				scores[j] = critic(x, y);
			}
			let m = Number.NEGATIVE_INFINITY;
			for (let j = 0; j < K; j++) m = Math.max(m, scores[j]);
			let z = 0;
			for (let j = 0; j < K; j++) z += Math.exp(scores[j] - m);
			const term = scores[0] - (m + Math.log(z / K));
			sum += term;
			sum2 += term * term;
		}
		const mean = sum / n;
		const varr = Math.max(0, sum2 / n - mean * mean);
		return { K, estimate: mean, se: Math.sqrt(varr / n) };
	});
}

export const NCE_KS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
export const NCE_RHOS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99];
export const NCE_DIMS = [1, 4, 16];

export interface NceConfig {
	rho: number;
	d: number;
	mi: number;
	points: NcePoint[];
}

/**
 * Every (ρ, d) configuration the figure offers, precomputed with a fixed seed per configuration.
 * Small batches are cheap, so they get more trials. The figure uses precomputed results
 * (infoNceData.json) generated with 10,000 trials up to K = 256 and 4,000 above.
 */
export function infoNceGrid(
	trials = (K: number) => (K <= 256 ? 1000 : 400),
	seed = 7,
): NceConfig[] {
	const out: NceConfig[] = [];
	NCE_RHOS.forEach((rho, i) => {
		NCE_DIMS.forEach((d, j) => {
			out.push({
				rho,
				d,
				mi: gaussianMi(rho, d),
				points: infoNceCurve(rho, d, NCE_KS, trials, seed + 100 * i + j),
			});
		});
	});
	return out;
}
