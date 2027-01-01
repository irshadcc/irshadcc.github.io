// Normalizing flows: a small coupling flow in the plane with trained weights (chapter18Data.ts), and
// a one-dimensional continuous flow dx/dt = x - x³ with its exact solution. Used by FlowLab.astro
// and the figures of the Ch. 18 post; checked against PyTorch and finite differences.
import { couplingWeights } from "./chapter18Data";

export type Point = [number, number];

const LN2PI = Math.log(2 * Math.PI);

/** One hidden layer of tanh units: log scale and shift for the other coordinate. */
export interface CouplingNet {
	/** Input weights and biases of the hidden units. */
	u: number[];
	c: number[];
	/** Output weights and bias of the log scale (before 1.5 tanh) and of the shift. */
	s: number[];
	s0: number;
	b: number[];
	b0: number;
}

export const LAYERS = couplingWeights.length;

function scaleShift(net: CouplingNet, a: number): Point {
	let s = net.s0;
	let b = net.b0;
	for (let i = 0; i < net.u.length; i++) {
		const h = Math.tanh(net.u[i] * a + net.c[i]);
		s += net.s[i] * h;
		b += net.b[i] * h;
	}
	return [1.5 * Math.tanh(s), b];
}

/** The first `layers` layers, from z towards x, with the sum of the log scales (ln |det|). */
export function forward(z: Point, layers = LAYERS) {
	const p: Point = [z[0], z[1]];
	let logDet = 0;
	for (let k = 0; k < layers; k++) {
		const kept = k % 2;
		const [s, b] = scaleShift(couplingWeights[k], p[kept]);
		p[1 - kept] = p[1 - kept] * Math.exp(s) + b;
		logDet += s;
	}
	return { x: p, logDet };
}

/** All layers backwards, from x to z. logDet is still that of the map from z to x. */
export function inverse(x: Point) {
	const p: Point = [x[0], x[1]];
	let logDet = 0;
	for (let k = LAYERS - 1; k >= 0; k--) {
		const kept = k % 2;
		const [s, b] = scaleShift(couplingWeights[k], p[kept]);
		p[1 - kept] = (p[1 - kept] - b) * Math.exp(-s);
		logDet += s;
	}
	return { z: p, logDet };
}

export const lnBase = (z: Point) => -LN2PI - (z[0] ** 2 + z[1] ** 2) / 2;

/** Log density of the flow at x. */
export function lnDensity(x: Point) {
	const { z, logDet } = inverse(x);
	return lnBase(z) - logDet;
}

/** Exact solution of dx/dt = x - x³ that starts at z. */
export const drift = (z: number, t: number) =>
	(z * Math.exp(t)) / Math.sqrt(1 + z * z * (Math.exp(2 * t) - 1));

/** Point reached at time t by the particle from z, and the density there. */
export function driftDensity(z: number, t: number): Point {
	const e = Math.exp(2 * t) - 1;
	const slope = Math.exp(t) / (1 + z * z * e) ** 1.5;
	return [drift(z, t), Math.exp(-(z * z + LN2PI) / 2) / slope];
}

/** Euler steps for the same equation, with the log density followed along the way. */
export function eulerDrift(z: number, t: number, steps: number): Point {
	const h = t / steps;
	let x = z;
	let lnp = -(z * z + LN2PI) / 2;
	for (let i = 0; i < steps; i++) {
		lnp -= h * (1 - 3 * x * x);
		x += h * (x - x ** 3);
	}
	return [x, lnp];
}

/** Numbers from a normal distribution, always the same for one seed. */
export function normals(n: number, seed: number): number[] {
	let a = seed;
	const uniform = () => {
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
	return Array.from(
		{ length: n },
		() =>
			Math.sqrt(-2 * Math.log(1 - uniform())) *
			Math.cos(2 * Math.PI * uniform()),
	);
}
