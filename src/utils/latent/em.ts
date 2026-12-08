// Expectation–maximisation for a one-dimensional mixture of two Gaussians, used by EmSteps.astro
// and the latent-variable models post. emTrace() runs EM from a given start and records every
// half-step: the E-step changes only the responsibilities, the M-step changes only the
// parameters. Pure functions, so the numbers can be checked with node.

export interface MixParams {
	/** Mixing weights π_k. */
	pi: [number, number];
	mu: [number, number];
	/** Variances σ_k². */
	var: [number, number];
}

export interface EmState {
	kind: "init" | "E" | "M";
	/** EM iteration this state belongs to (0 for the start). */
	iter: number;
	params: MixParams;
	/** Responsibility of component 2 for each point, r_n2 = p(z_n = 2 | x_n); null before the first E-step. */
	resp: number[] | null;
	/** Log likelihood Σ_n ln p(x_n) under params. */
	ll: number;
}

export const normalPdf = (x: number, mu: number, v: number): number =>
	Math.exp(-((x - mu) ** 2) / (2 * v)) / Math.sqrt(2 * Math.PI * v);

export function mixturePdf(x: number, p: MixParams): number {
	return (
		p.pi[0] * normalPdf(x, p.mu[0], p.var[0]) +
		p.pi[1] * normalPdf(x, p.mu[1], p.var[1])
	);
}

export function logLikelihood(data: readonly number[], p: MixParams): number {
	return data.reduce((s, x) => s + Math.log(mixturePdf(x, p)), 0);
}

/** E-step: r_n2 = π_2 N(x_n | µ_2, σ_2²) / p(x_n). */
export function eStep(data: readonly number[], p: MixParams): number[] {
	return data.map((x) => {
		const a = p.pi[0] * normalPdf(x, p.mu[0], p.var[0]);
		const b = p.pi[1] * normalPdf(x, p.mu[1], p.var[1]);
		return b / (a + b);
	});
}

/** M-step: weighted counts, means and variances from the responsibilities of component 2. */
export function mStep(
	data: readonly number[],
	r2: readonly number[],
): MixParams {
	const r = [r2.map((v) => 1 - v), [...r2]];
	const nk = r.map((rk) => rk.reduce((s, v) => s + v, 0));
	const mu = r.map(
		(rk, k) => rk.reduce((s, v, n) => s + v * data[n], 0) / nk[k],
	);
	const v = r.map(
		(rk, k) =>
			rk.reduce((s, w, n) => s + w * (data[n] - mu[k]) ** 2, 0) / nk[k],
	);
	return {
		pi: [nk[0] / data.length, nk[1] / data.length],
		mu: [mu[0], mu[1]],
		var: [Math.max(v[0], 1e-6), Math.max(v[1], 1e-6)],
	};
}

/** Every half-step of EM: init, then E and M alternately for `iters` iterations. */
export function emTrace(
	data: readonly number[],
	init: MixParams,
	iters: number,
): EmState[] {
	const states: EmState[] = [
		{
			kind: "init",
			iter: 0,
			params: init,
			resp: null,
			ll: logLikelihood(data, init),
		},
	];
	let p = init;
	for (let it = 1; it <= iters; it++) {
		const resp = eStep(data, p);
		states.push({
			kind: "E",
			iter: it,
			params: p,
			resp,
			ll: logLikelihood(data, p),
		});
		p = mStep(data, resp);
		states.push({
			kind: "M",
			iter: it,
			params: p,
			resp,
			ll: logLikelihood(data, p),
		});
	}
	return states;
}

/** The ten-point data set and starting guess used in the post. */
export const emData = [-2.0, -1.5, -1.2, -0.8, -0.3, 0.9, 1.6, 2.0, 2.4, 3.1];
export const emInit: MixParams = { pi: [0.5, 0.5], mu: [0, 1], var: [1, 1] };
