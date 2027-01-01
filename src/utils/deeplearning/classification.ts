// Linear classification for the Ch. 5 post (`single-layer-classification`): discriminants, the
// decision rule for two Gaussian classes, generative fits, and least-squares, logistic and probit
// regression. No DOM access.

import { solve } from "../probtheory/probTheory";
import { sigmoid } from "./regression";

const dot = (a: number[], b: number[]) =>
	a.reduce((t, v, i) => t + v * b[i], 0);

// ---- Special functions ----

/** erfc with a relative error below 1.2e-7 everywhere (Numerical Recipes, `erfcc`). */
function erfc(x: number): number {
	const z = Math.abs(x);
	const t = 1 / (1 + 0.5 * z);
	const c = [
		-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807,
		-1.13520398, 1.48851587, -0.82215223, 0.17087277,
	];
	const r = t * Math.exp(-z * z + c.reduceRight((s, v) => s * t + v, 0));
	return x >= 0 ? r : 2 - r;
}

/** Cumulative distribution function of the standard Gaussian. */
export const Phi = (a: number) => 0.5 * erfc(-a / Math.SQRT2);
/** Density of the standard Gaussian. */
export const phi = (a: number) =>
	Math.exp(-0.5 * a * a) / Math.sqrt(2 * Math.PI);

export function softmax(a: number[]): number[] {
	const top = Math.max(...a);
	const e = a.map((v) => Math.exp(v - top));
	const sum = e.reduce((s, v) => s + v, 0);
	return e.map((v) => v / sum);
}

// ---- Geometry of a linear discriminant ----

export interface Geometry {
	/** y(x) = wᵀx + w₀. */
	y: number;
	norm: number;
	/** Signed distance of x from the decision line. */
	r: number;
	/** Foot of the perpendicular from x. */
	foot: [number, number];
	/** Signed distance of the line from the origin, along w. */
	fromOrigin: number;
}

export function geometry(
	w: [number, number],
	w0: number,
	x: [number, number],
): Geometry {
	const norm = Math.hypot(...w);
	const y = dot(w, x) + w0;
	const r = y / norm;
	return {
		y,
		norm,
		r,
		foot: [x[0] - (r * w[0]) / norm, x[1] - (r * w[1]) / norm],
		fromOrigin: -w0 / norm,
	};
}

// ---- Two Gaussian classes on a line: decisions, rates and the ROC curve ----

/** Class 1 (normal) is N(0, 1); class 2 (cancer) is N(d, 1) with prior probability `prior`. */
export interface TwoClasses {
	d: number;
	prior: number;
}

export const joint1 = (c: TwoClasses, x: number) => (1 - c.prior) * phi(x);
export const joint2 = (c: TwoClasses, x: number) => c.prior * phi(x - c.d);

/** Log odds ln p(C₂|x)/p(C₁|x), which is linear in x. */
export const logOdds = (c: TwoClasses, x: number) =>
	c.d * x - (c.d * c.d) / 2 + Math.log(c.prior / (1 - c.prior));

/** Threshold with the smallest expected loss when a miss costs `cost` and a false alarm 1. */
export const bestThreshold = (c: TwoClasses, cost = 1) =>
	(-Math.log(cost) + (c.d * c.d) / 2 - Math.log(c.prior / (1 - c.prior))) / c.d;

export interface Rates {
	tp: number;
	fp: number;
	tn: number;
	fn: number;
	accuracy: number;
	/** NaN when nobody is called positive. */
	precision: number;
	recall: number;
	fpr: number;
	fdr: number;
	f: number;
	loss: number;
}

/** Every measure of Section 5.2.5 from the four entries of a confusion matrix. */
export function ratesFrom(
	tn: number,
	fp: number,
	fn: number,
	tp: number,
	cost = 1,
): Rates {
	const n = tn + fp + fn + tp;
	return {
		tp,
		fp,
		tn,
		fn,
		accuracy: (tp + tn) / n,
		precision: tp / (tp + fp),
		recall: tp / (tp + fn),
		fpr: fp / (fp + tn),
		fdr: fp / (fp + tp),
		f: (2 * tp) / (2 * tp + fp + fn),
		loss: (fp + cost * fn) / n,
	};
}

/** Fractions of the population when x above the threshold is called class 2. */
export function rates(c: TwoClasses, threshold: number, cost = 1): Rates {
	const fpr = Phi(-threshold);
	const tpr = Phi(c.d - threshold);
	return ratesFrom(
		(1 - c.prior) * (1 - fpr),
		(1 - c.prior) * fpr,
		c.prior * (1 - tpr),
		c.prior * tpr,
		cost,
	);
}

/** Area under the ROC curve: the chance that a class 2 point scores above a class 1 point. */
export const auc = (c: TwoClasses) => Phi(c.d / Math.SQRT2);

/** Fraction rejected, and error rate among the rest, when max posterior ≤ θ is rejected. */
export function reject(
	c: TwoClasses,
	theta: number,
): { rejected: number; error: number; lo: number; hi: number } {
	const t = Math.max(theta, 0.5);
	const edge = Math.log(t / (1 - t));
	const x0 = bestThreshold(c);
	const [lo, hi] = [x0 - edge / c.d, x0 + edge / c.d];
	const mass = (a: number, b: number) =>
		(1 - c.prior) * (Phi(b) - Phi(a)) + c.prior * (Phi(b - c.d) - Phi(a - c.d));
	const rejected = mass(lo, hi);
	const wrong = c.prior * Phi(lo - c.d) + (1 - c.prior) * Phi(-hi);
	return { rejected, error: wrong / (1 - rejected), lo, hi };
}

// ---- Gaussian class-conditional densities in two dimensions ----

export interface Gauss2D {
	mean: [number, number];
	/** Covariance [[a, b], [b, c]] as [a, b, c]. */
	cov: [number, number, number];
	prior: number;
}

/** ln p(x|C)p(C), without the constant −ln 2π that all classes share (5.46). */
export function logJoint(g: Gauss2D, x: number, y: number): number {
	const [a, b, c] = g.cov;
	const det = a * c - b * b;
	const [u, v] = [x - g.mean[0], y - g.mean[1]];
	const q = (c * u * u - 2 * b * u * v + a * v * v) / det;
	return -0.5 * q - 0.5 * Math.log(det) + Math.log(g.prior);
}

// ---- Fitting a line between two classes ----

export interface Data {
	/** Feature vectors, the constant 1 first. */
	phi: number[][];
	t: number[];
}

/** Least squares on targets 0 and 1; the decision line is wᵀφ = ½. */
export function leastSquares(d: Data): number[] {
	const M = d.phi[0].length;
	const A = Array.from({ length: M }, (_, i) =>
		Array.from({ length: M }, (_, j) =>
			d.phi.reduce((s, f) => s + f[i] * f[j], 0),
		),
	);
	const b = Array.from({ length: M }, (_, i) =>
		d.phi.reduce((s, f, n) => s + f[i] * d.t[n], 0),
	);
	return solve(A, b);
}

/** −ln f(a) for a correctly signed activation a: the cost of one point. */
export const logisticCost = (a: number) =>
	a > 0 ? Math.log1p(Math.exp(-a)) : -a + Math.log1p(Math.exp(a));
export const probitCost = (a: number) => -Math.log(Phi(a));

/**
 * Maximum likelihood by Newton steps (iteratively reweighted least squares) with step halving,
 * for the logistic or the probit activation. `ridge` adds ½·ridge·|w|² without the bias.
 */
export function fitGlm(
	d: Data,
	link: "logistic" | "probit",
	ridge = 0,
	steps = 60,
): { w: number[]; error: number; path: number[][] } {
	const M = d.phi[0].length;
	const sign = d.t.map((t) => (t === 1 ? 1 : -1));
	const cost = link === "logistic" ? logisticCost : probitCost;
	const error = (w: number[]) =>
		d.phi.reduce((s, f, n) => s + cost(sign[n] * dot(w, f)), 0) +
		0.5 * ridge * w.slice(1).reduce((s, v) => s + v * v, 0);
	let w = new Array<number>(M).fill(0);
	let e = error(w);
	const path = [w];
	for (let k = 0; k < steps; k++) {
		const g = w.map((v, i) => (i ? ridge * v : 0));
		const H = w.map((_, i) =>
			w.map((_, j) => (i === j ? (i ? ridge : 0) + 1e-12 : 0)),
		);
		d.phi.forEach((f, n) => {
			const a = sign[n] * dot(w, f);
			// First and second derivative of the cost of this point with respect to wᵀφ.
			let g1: number;
			let g2: number;
			if (link === "logistic") {
				const y = sigmoid(a);
				g1 = sign[n] * (y - 1);
				g2 = y * (1 - y);
			} else {
				const q = phi(a) / Phi(a);
				g1 = -sign[n] * q;
				g2 = q * (q + a);
			}
			for (let i = 0; i < M; i++) {
				g[i] += g1 * f[i];
				for (let j = 0; j < M; j++) H[i][j] += g2 * f[i] * f[j];
			}
		});
		const step = solve(H, g);
		let size = 1;
		let next = w;
		let e2 = Number.POSITIVE_INFINITY;
		for (; size > 1e-6; size /= 2) {
			next = w.map((v, i) => v - size * step[i]);
			e2 = error(next);
			if (e2 <= e) break;
		}
		if (!(e2 <= e)) break;
		const done = e - e2 < 1e-13 * (1 + e);
		w = next;
		e = e2;
		path.push(w);
		if (done) break;
	}
	return { w, error: e, path };
}

/** Gradient descent on the cross-entropy of logistic regression; returns every iterate. */
export function descend(d: Data, eta: number, steps: number): number[][] {
	let w = new Array<number>(d.phi[0].length).fill(0);
	const path = [w];
	for (let k = 0; k < steps; k++) {
		const g = w.map((_, i) =>
			d.phi.reduce((s, f, n) => s + (sigmoid(dot(w, f)) - d.t[n]) * f[i], 0),
		);
		w = w.map((v, i) => v - eta * g[i]);
		path.push(w);
	}
	return path;
}
