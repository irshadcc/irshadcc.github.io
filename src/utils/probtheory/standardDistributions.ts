// Computations behind the figures of the Standard distributions post (Bishop & Bishop, Deep
// Learning, chapter 3): binomial probabilities, the Gaussian mixture, kernel and nearest-
// neighbour density estimates, the von Mises distribution and the distribution of the mean of
// N uniform variables (Irwin–Hall). No imports, so it runs directly with
// `node --experimental-strip-types standardDistributions.ts` for checks. Everything is
// deterministic; the numbers in the post were checked against NumPy (scratch script).

/** Binomial probabilities Bin(m | N, µ) for m = 0, …, N (3.9). */
export function binomialPmf(n: number, mu: number): number[] {
	const out: number[] = [];
	for (let m = 0; m <= n; m++) {
		out.push(choose(n, m) * mu ** m * (1 - mu) ** (n - m));
	}
	return out;
}

/** Binomial coefficient C(n, m) = n! / ((n − m)! m!) (3.10), computed without overflow. */
export function choose(n: number, m: number): number {
	let c = 1;
	for (let i = 1; i <= m; i++) {
		c = (c * (n - m + i)) / i;
	}
	return c;
}

/** Univariate Gaussian density N(x | µ, σ²) (3.25). */
export function normalPdf(x: number, mu: number, sigma: number): number {
	const z = (x - mu) / sigma;
	return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI * sigma * sigma);
}

/** A component of a one-dimensional Gaussian mixture (3.111). */
export interface MixtureComponent {
	pi: number;
	mu: number;
	sigma: number;
}

/** The mixture density p(x) = Σ_k π_k N(x | µ_k, σ_k²) (3.111). */
export function mixturePdf(x: number, comps: MixtureComponent[]): number {
	return comps.reduce((s, c) => s + c.pi * normalPdf(x, c.mu, c.sigma), 0);
}

/** Responsibilities γ_k(x) = π_k N(x | µ_k, σ_k²) / Σ_l π_l N(x | µ_l, σ_l²) (3.115). */
export function responsibilities(
	x: number,
	comps: MixtureComponent[],
): number[] {
	const parts = comps.map((c) => c.pi * normalPdf(x, c.mu, c.sigma));
	const total = parts.reduce((s, p) => s + p, 0);
	return parts.map((p) => p / total);
}

/** The modified Bessel function of the first kind I_0(m) (3.130), by its power series. */
export function besselI0(m: number): number {
	let term = 1;
	let sum = 1;
	for (let k = 1; k < 200; k++) {
		term *= (m * m) / (4 * k * k);
		sum += term;
		if (term < 1e-17 * sum) break;
	}
	return sum;
}

/** The modified Bessel function of the first kind I_1(m), by its power series. */
export function besselI1(m: number): number {
	let term = m / 2;
	let sum = term;
	for (let k = 1; k < 200; k++) {
		term *= (m * m) / (4 * k * (k + 1));
		sum += term;
		if (term < 1e-17 * sum) break;
	}
	return sum;
}

/** The von Mises density p(θ | θ₀, m) = exp(m cos(θ − θ₀)) / (2π I₀(m)) (3.129). */
export function vonMisesPdf(theta: number, theta0: number, m: number): number {
	return Math.exp(m * Math.cos(theta - theta0)) / (2 * Math.PI * besselI0(m));
}

/** One-dimensional Gaussian kernel density estimate (3.184) with D = 1 and width h. */
export function kdeDensity(data: number[], x: number, h: number): number {
	let s = 0;
	for (const xn of data) {
		s += normalPdf(x, xn, h);
	}
	return s / data.length;
}

/** K-nearest-neighbour density estimate p(x) = K / (N V) (3.180) in one dimension, V = 2r. */
export function knnDensity(data: number[], x: number, k: number): number {
	const dist = data.map((xn) => Math.abs(x - xn)).sort((a, b) => a - b);
	const r = dist[k - 1];
	return k / (data.length * 2 * r);
}

/** The density of the mean of N independent Uniform[0, 1] variables (Irwin–Hall, scaled by N). */
export function uniformMeanPdf(n: number, x: number): number {
	const s = n * x;
	let total = 0;
	for (let k = 0; k <= n; k++) {
		if (s - k > 0) {
			total += (-1) ** k * choose(n, k) * (s - k) ** (n - 1);
		}
	}
	let fact = 1;
	for (let i = 2; i <= n - 1; i++) fact *= i;
	return (n * total) / fact;
}

/** The six one-dimensional points used for the density estimates in the post. */
export const KDE_DATA = [0.1, 0.3, 0.35, 0.8, 0.9, 1.2];

/** The two-component mixture 0.4 N(−1, 0.5²) + 0.6 N(2, 1²) used in the post. */
export const MIXTURE: MixtureComponent[] = [
	{ pi: 0.4, mu: -1, sigma: 0.5 },
	{ pi: 0.6, mu: 2, sigma: 1 },
];

if (
	typeof process !== "undefined" &&
	process.argv[1]?.endsWith("standardDistributions.ts")
) {
	const row = (label: string, v: number[]) =>
		console.log(label, v.map((x) => x.toFixed(4)).join(" "));
	row("binomial N=10 mu=0.25", binomialPmf(10, 0.25));
	console.log(
		"I0(1)",
		besselI0(1).toFixed(6),
		"A(1)",
		(besselI1(1) / besselI0(1)).toFixed(6),
	);
	console.log("KDE h=0.2 at 0.5", kdeDensity(KDE_DATA, 0.5, 0.2).toFixed(6));
	console.log(
		"KNN K=1,2,3 at 0.5",
		[1, 2, 3].map((k) => knnDensity(KDE_DATA, 0.5, k).toFixed(4)).join(" "),
	);
	console.log("uniform mean N=10 at 0.5", uniformMeanPdf(10, 0.5).toFixed(4));
	console.log(
		"responsibilities at 0",
		responsibilities(0, MIXTURE)
			.map((g) => g.toFixed(4))
			.join(" "),
	);
}
