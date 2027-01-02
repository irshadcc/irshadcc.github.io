// The true reverse step q(x_{t-1} | x_t) for 1-D mixture-of-Gaussian data, against the Gaussian
// that a diffusion model uses in its place. For such data the true step is itself a mixture of
// Gaussians, so both can be drawn exactly. Used by ReverseStepLab.astro.
import { type Mixture, denoise } from "./diffusion";

const normal = (x: number, m: number, v: number) =>
	Math.exp(-((x - m) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);

export interface Bump {
	w: number;
	mean: number;
	v: number;
}

export const density = (bumps: Bump[], x: number) =>
	bumps.reduce((a, b) => a + b.w * normal(x, b.mean, b.v), 0);

/** q(x_{t-1}): the data noised to the signal level `abPrev`. */
export const noisedBumps = (mix: Mixture, abPrev: number): Bump[] =>
	mix.map((c) => ({
		w: c.w,
		mean: Math.sqrt(abPrev) * c.mu[0],
		v: abPrev * c.s * c.s + 1 - abPrev,
	}));

/** q(x_t | x_{t-1}) read as a function of x_{t-1}. */
export const stepLikelihood = (xt: number, beta: number, xPrev: number) =>
	normal(xt, Math.sqrt(1 - beta) * xPrev, beta);

/** q(x_{t-1} | x_t) by Bayes' rule, bump by bump. */
export function reverseBumps(
	mix: Mixture,
	abPrev: number,
	beta: number,
	xt: number,
): Bump[] {
	const sa = Math.sqrt(1 - beta);
	const raw = noisedBumps(mix, abPrev).map((b) => {
		const v = 1 / (1 / b.v + (1 - beta) / beta);
		return {
			w: b.w * normal(xt, sa * b.mean, (1 - beta) * b.v + beta),
			mean: v * (b.mean / b.v + (sa * xt) / beta),
			v,
		};
	});
	const z = raw.reduce((a, b) => a + b.w, 0);
	return raw.map((b) => ({ ...b, w: b.w / z }));
}

export function bumpMoments(bumps: Bump[]) {
	const mean = bumps.reduce((a, b) => a + b.w * b.mean, 0);
	const m2 = bumps.reduce((a, b) => a + b.w * (b.mean ** 2 + b.v), 0);
	return { mean, v: m2 - mean ** 2 };
}

/** The model's step with a perfect network: mean (x_t + beta score) / sqrt(1 - beta), variance beta. */
export function gaussianStep(
	mix: Mixture,
	abPrev: number,
	beta: number,
	xt: number,
): Bump {
	const { score } = denoise(mix, abPrev * (1 - beta), [xt]);
	return {
		w: 1,
		mean: (xt + beta * score[0]) / Math.sqrt(1 - beta),
		v: beta,
	};
}

/** Share of probability that two densities place differently (total variation), on a grid. */
export function mismatch(a: Bump[], b: Bump[]): number {
	const all = [...a, ...b];
	const lo = Math.min(...all.map((c) => c.mean - 6 * Math.sqrt(c.v)));
	const hi = Math.max(...all.map((c) => c.mean + 6 * Math.sqrt(c.v)));
	const n = 2000;
	const h = (hi - lo) / n;
	let sum = 0;
	for (let i = 0; i < n; i++) {
		const x = lo + (i + 0.5) * h;
		sum += Math.abs(density(a, x) - density(b, x));
	}
	return (sum * h) / 2;
}
