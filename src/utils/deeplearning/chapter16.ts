// The evidence lower bound for one continuous latent variable with a normal prior, for two small
// decoders: p(x | z) = N(x | 2z, 1) ("line") and p(x | z) = N(x | z², 0.25) ("square"). q is the
// Gaussian N(m, s²). Used by ElboLab.astro; checked against SciPy integration and the closed
// forms of the linear model.

export type Decoder = "line" | "square";

const LN2PI = Math.log(2 * Math.PI);
export const lnNormal = (x: number, m: number, v: number) =>
	-0.5 * (LN2PI + Math.log(v) + (x - m) ** 2 / v);

export const lnLik = (d: Decoder, x: number, z: number) =>
	d === "line" ? lnNormal(x, 2 * z, 1) : lnNormal(x, z * z, 0.25);

const LO = -8;
const HI = 8;
const CELLS = 3200;
const STEP = (HI - LO) / CELLS;

/** ln p(x), by adding up p(x | z) p(z) over a fine grid of z. */
export function lnEvidence(d: Decoder, x: number): number {
	let sum = 0;
	for (let i = 0; i <= CELLS; i++) {
		const z = LO + i * STEP;
		sum += Math.exp(lnLik(d, x, z) + lnNormal(z, 0, 1));
	}
	return Math.log(sum * STEP);
}

/** Mean of ln p(x | z) under q = N(m, s²), from the moments of a Gaussian. */
export function reconstruction(d: Decoder, x: number, m: number, s: number) {
	const v = s * s;
	if (d === "line") return -0.5 * LN2PI - 0.5 * ((x - 2 * m) ** 2 + 4 * v);
	// E[z²] = m² + v, var[z²] = 4m²v + 2v²
	const miss = (x - m * m - v) ** 2 + 4 * m * m * v + 2 * v * v;
	return -0.5 * (LN2PI + Math.log(0.25)) - 2 * miss;
}

/** KL(N(m, s²) || N(0, 1)). */
export const klPrior = (m: number, s: number) =>
	0.5 * (m * m + s * s - 1 - Math.log(s * s));

export const elbo = (d: Decoder, x: number, m: number, s: number) =>
	reconstruction(d, x, m, s) - klPrior(m, s);

/** Gradient of the bound with respect to m and ln s. */
export function elboGrad(
	d: Decoder,
	x: number,
	m: number,
	s: number,
): [number, number] {
	const v = s * s;
	if (d === "line") return [2 * (x - 2 * m) - m, -4 * v - v + 1];
	const r = x - m * m - v;
	const dm = 8 * m * r - 16 * m * v - m;
	const dv = 4 * r - 8 * m * m - 8 * v;
	return [dm, 2 * v * dv - v + 1];
}

/**
 * One uphill step in (m, ln s), shortened until the bound does not fall. With the square decoder
 * both signs of m are equally good, so a smooth climb never crosses 0; a step must not either.
 */
export function climb(
	d: Decoder,
	x: number,
	m: number,
	s: number,
	rate = 0.02,
): [number, number] {
	const [gm, gl] = elboGrad(d, x, m, s);
	const now = elbo(d, x, m, s);
	for (let r = rate; r > 1e-9; r /= 2) {
		const next: [number, number] = [m + r * gm, s * Math.exp(r * gl)];
		const crosses = d === "square" && next[0] * m < 0;
		if (!crosses && elbo(d, x, ...next) >= now) return next;
	}
	return [m, s];
}

/** The top of the bound reached by climbing from (m, s). */
export function climbToTop(d: Decoder, x: number, m: number, s: number) {
	let at: [number, number] = [m, s];
	for (let i = 0; i < 6000; i++) at = climb(d, x, ...at);
	return at;
}
