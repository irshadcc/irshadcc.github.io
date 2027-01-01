// A generative adversarial network in one dimension, with the best possible discriminator: data
// with one or two peaks, generator N(m, s²). Used by GanLab.astro and the figures of the Ch. 17
// post; checked against SciPy and finite differences of the Jensen-Shannon divergence.

export type Data = "one" | "two";

const WIDTH = 0.5;
const PEAK = 1.5;
const LO = -12;
const HI = 12;
const CELLS = 4800;
const STEP = (HI - LO) / CELLS;
const LN2PI = Math.log(2 * Math.PI);

const lnNormal = (x: number, m: number, s: number) =>
	-0.5 * (LN2PI + ((x - m) / s) ** 2) - Math.log(s);
const lnAdd = (a: number, b: number) => {
	const top = Math.max(a, b);
	return top + Math.log(Math.exp(a - top) + Math.exp(b - top));
};
export const sigmoid = (a: number) => 1 / (1 + Math.exp(-a));

export const lnData = (d: Data, x: number) =>
	d === "one"
		? lnNormal(x, 0, WIDTH)
		: lnAdd(lnNormal(x, -PEAK, WIDTH), lnNormal(x, PEAK, WIDTH)) - Math.LN2;
export const lnGen = (x: number, m: number, s: number) => lnNormal(x, m, s);

/** Derivative of ln p_data at x. */
function slopeData(d: Data, x: number) {
	const pull = (c: number) => (c - x) / WIDTH ** 2;
	if (d === "one") return pull(0);
	const right = sigmoid(lnNormal(x, PEAK, WIDTH) - lnNormal(x, -PEAK, WIDTH));
	return right * pull(PEAK) + (1 - right) * pull(-PEAK);
}

/** The best discriminator, p_data / (p_data + p_g). */
export const bestD = (d: Data, x: number, m: number, s: number) =>
	sigmoid(lnData(d, x) - lnGen(x, m, s));

export interface Gap {
	/** Value of the game at the best discriminator. */
	value: number;
	js: number;
	w1: number;
}

/** Game value, Jensen-Shannon divergence and Wasserstein-1 distance, summed on a grid. */
export function gap(d: Data, m: number, s: number): Gap {
	let value = 0;
	let w1 = 0;
	let cdf = 0;
	for (let i = 0; i <= CELLS; i++) {
		const x = LO + i * STEP;
		const [lp, lq] = [lnData(d, x), lnGen(x, m, s)];
		const a = lp - lq;
		// ln D = -softplus(-a), ln(1 - D) = -softplus(a)
		const soft = (v: number) =>
			Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v)));
		value -= (Math.exp(lp) * soft(-a) + Math.exp(lq) * soft(a)) * STEP;
		cdf += (Math.exp(lp) - Math.exp(lq)) * STEP;
		w1 += Math.abs(cdf) * STEP;
	}
	return { value, js: value / 2 + Math.LN2, w1 };
}

export type Loss = "original" | "swapped";

/** Derivatives of the generator's loss for m and s, with the best discriminator held fixed. */
export function slopes(
	d: Data,
	m: number,
	s: number,
	loss: Loss,
): [number, number] {
	let dm = 0;
	let ds = 0;
	const n = 2000;
	for (let i = 0; i <= n; i++) {
		const e = -7 + (14 * i) / n;
		const x = m + s * e;
		const a = lnData(d, x) - lnGen(x, m, s);
		const weight = loss === "original" ? sigmoid(a) : sigmoid(-a);
		const da = slopeData(d, x) + e / s;
		const g = -Math.exp(lnNormal(e, 0, 1)) * weight * da * (14 / n);
		dm += g;
		ds += g * e;
	}
	return [dm, ds];
}

/** One step downhill (rate 0.1, no more than 0.25 per number), kept inside the sliders' range. */
export function generatorStep(
	d: Data,
	m: number,
	s: number,
	loss: Loss,
): [number, number] {
	const move = (g: number) => Math.max(-0.25, Math.min(0.25, -0.1 * g));
	const [dm, ds] = slopes(d, m, s, loss);
	return [
		Math.max(-4, Math.min(4, m + move(dm))),
		Math.max(0.2, Math.min(2, s + move(ds))),
	];
}

/**
 * The smallest GAN: all data at 0, one generated point at theta, D(x) = sigmoid(psi x). Both
 * players step at the same time; gamma is the strength of the gradient penalty.
 */
export function chase(gamma: number, steps: number, rate = 0.1) {
	let [theta, psi] = [1, 0];
	const path: [number, number][] = [[theta, psi]];
	for (let i = 0; i < steps; i++) {
		const fake = sigmoid(psi * theta);
		[theta, psi] = [
			theta + rate * fake * psi,
			psi - rate * (fake * theta + gamma * psi),
		];
		path.push([theta, psi]);
	}
	return path;
}
