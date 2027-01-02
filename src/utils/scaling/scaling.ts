// The fitted loss of Hoffmann et al. (2022), L(N, D) = E + A / N^α + B / D^β, and what follows from
// it: the best model for a training budget of C = 6 N D FLOPs, and the cheapest model of a given
// loss once serving costs 2 N FLOPs per token as well. Used by ScalingLab.astro and figures.ts.

export interface Fit {
	name: string;
	E: number;
	A: number;
	B: number;
	alpha: number;
	beta: number;
}

/** Besiroglu et al. (2024), eq. 3: refitted to the data read off Chinchilla's Figure 4. */
export const REFIT: Fit = {
	name: "refit, 2024",
	E: 1.8172,
	A: 482.01,
	B: 2085.43,
	alpha: 0.3478,
	beta: 0.3658,
};

/** Hoffmann et al. (2022), Approach 3, with the unrounded exponents quoted by Besiroglu et al. */
export const ORIGINAL: Fit = {
	name: "original, 2022",
	E: 1.6934,
	A: 406.4,
	B: 410.7,
	alpha: 0.3392,
	beta: 0.2849,
};

export const FITS = { refit: REFIT, original: ORIGINAL };
export type FitName = keyof typeof FITS;

/** The two avoidable parts of the loss. */
export const sizePenalty = (f: Fit, n: number) => f.A * n ** -f.alpha;
export const dataPenalty = (f: Fit, d: number) => f.B * d ** -f.beta;
export const loss = (f: Fit, n: number, d: number) =>
	f.E + sizePenalty(f, n) + dataPenalty(f, d);

/** Tokens that a budget of c FLOPs buys for n parameters. */
export const tokensFor = (c: number, n: number) => c / (6 * n);

/** Closed-form best split of c training FLOPs. */
export function bestSplit(f: Fit, c: number): { n: number; d: number } {
	const sum = f.alpha + f.beta;
	const g = ((f.alpha * f.A) / (f.beta * f.B)) ** (1 / sum);
	const n = g * (c / 6) ** (f.beta / sum);
	return { n, d: tokensFor(c, n) };
}

/** Tokens that take n parameters to loss l; Infinity if the model is too small ever to reach it. */
export function tokensToReach(f: Fit, l: number, n: number): number {
	const left = l - f.E - sizePenalty(f, n);
	return left > 0 ? (f.B / left) ** (1 / f.beta) : Number.POSITIVE_INFINITY;
}

/** Smallest model that can reach loss l with unlimited data. */
export const smallestModel = (f: Fit, l: number) =>
	(f.A / (l - f.E)) ** (1 / f.alpha);

/** Training plus serving FLOPs of a model of loss l that serves s tokens. */
export const lifetime = (f: Fit, l: number, n: number, s: number) =>
	6 * n * tokensToReach(f, l, n) + 2 * n * s;

/** Model of loss l with the fewest lifetime FLOPs: golden-section search over log n. */
export function cheapestModel(
	f: Fit,
	l: number,
	s: number,
): { n: number; d: number; total: number } {
	const cost = (u: number) => lifetime(f, l, Math.exp(u), s);
	let lo = Math.log(smallestModel(f, l)) + 1e-6;
	let hi = lo + 12;
	const k = (Math.sqrt(5) - 1) / 2;
	for (let i = 0; i < 120; i++) {
		const a = hi - k * (hi - lo);
		const b = lo + k * (hi - lo);
		if (cost(a) < cost(b)) hi = b;
		else lo = a;
	}
	const n = Math.exp((lo + hi) / 2);
	return { n, d: tokensToReach(f, l, n), total: lifetime(f, l, n, s) };
}

/** 8 H100s (989 TFLOP/s in bf16) for 21 days at 40% MFU. */
export const WORKED_BUDGET = 8 * 989e12 * 0.4 * 21 * 86400;
