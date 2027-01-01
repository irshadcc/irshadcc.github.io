// Logic of the Ch. 6 figures (`deep-neural-networks`): small networks, a stroke drawn on pixels,
// a two-link robot arm, the InfoNCE loss on a circle and a mixture density network.
// Checked against NumPy / PyTorch scripts.

import type { Net2 } from "./chapter6Data";
import { softmax } from "./classification";

const dot = (w: number[], x: number[]) =>
	w.reduce((s, v, i) => s + v * x[i], 0);

export const layer = (W: number[][], b: number[], x: number[]) =>
	W.map((row, j) => dot(row, x) + b[j]);

/** Hidden activations and linear outputs of a two-layer tanh network. */
export function forward(
	[W1, b1, W2, b2]: Net2,
	x: number[],
): { z: number[]; y: number[] } {
	const z = layer(W1, b1, x).map(Math.tanh);
	return { z, y: layer(W2, b2, z) };
}

/** The four functions of the approximation figure. */
export const targets: Record<
	string,
	{ name: string; f: (x: number) => number }
> = {
	square: { name: "x²", f: (x) => x * x },
	sine: { name: "sin πx", f: (x) => Math.sin(Math.PI * x) },
	abs: { name: "|x|", f: Math.abs },
	step: { name: "step at 0", f: (x) => (x > 0 ? 1 : 0) },
};

/** Folds [0, 1] in half: a layer of two ReLU units. */
export const tent = (x: number) =>
	2 * Math.max(x, 0) - 4 * Math.max(x - 0.5, 0);

export const SIDE = 16;

/** A "7" of two strokes on SIDE × SIDE pixels (0 to 1), moved by dx, dy and turned by `angle` radians. */
export function drawSeven(dx: number, dy: number, angle: number): number[] {
	const [co, si] = [Math.cos(angle), Math.sin(angle)];
	const p = [
		[-3, -4.5],
		[3, -4.5],
		[-1, 5],
	].map(([x, y]) => [x * co - y * si + dx, x * si + y * co + dy]);
	return Array.from({ length: SIDE * SIDE }, (_, i) => {
		const x = (i % SIDE) - (SIDE - 1) / 2;
		const y = Math.floor(i / SIDE) - (SIDE - 1) / 2;
		let d = Number.POSITIVE_INFINITY;
		for (const [a, b] of [
			[p[0], p[1]],
			[p[1], p[2]],
		]) {
			const e = [b[0] - a[0], b[1] - a[1]];
			const t = ((x - a[0]) * e[0] + (y - a[1]) * e[1]) / dot(e, e);
			const c = Math.max(0, Math.min(1, t));
			d = Math.min(d, Math.hypot(x - a[0] - c * e[0], y - a[1] - c * e[1]));
		}
		return Math.max(0, Math.min(1, 1.4 - d));
	});
}

/** Correlation between horizontally adjacent pixels of one picture. */
export function neighbourCorrelation(v: number[]): number {
	const a: number[] = [];
	const b: number[] = [];
	v.forEach((p, i) => {
		if (i % SIDE === SIDE - 1) return;
		a.push(p);
		b.push(v[i + 1]);
	});
	const mean = (u: number[]) => u.reduce((s, q) => s + q, 0) / u.length;
	const [ma, mb] = [mean(a), mean(b)];
	const cov = (u: number[], mu: number, w: number[], mw: number) =>
		mean(u.map((q, i) => (q - mu) * (w[i] - mw)));
	return cov(a, ma, b, mb) / Math.sqrt(cov(a, ma, a, ma) * cov(b, mb, b, mb));
}

// ---- Two-link arm ----

export const LINKS: [number, number] = [1, 0.8];

/** Elbow and hand of the arm; the second angle is measured from the first link. */
export function armPosition(
	[q1, q2]: [number, number],
	[l1, l2] = LINKS,
): { elbow: [number, number]; hand: [number, number] } {
	const elbow: [number, number] = [l1 * Math.cos(q1), l1 * Math.sin(q1)];
	return {
		elbow,
		hand: [
			elbow[0] + l2 * Math.cos(q1 + q2),
			elbow[1] + l2 * Math.sin(q1 + q2),
		],
	};
}

/** The two joint settings that reach (x, y), elbow down first, or null if it is out of reach. */
export function armAngles(
	x: number,
	y: number,
	[l1, l2] = LINKS,
): [[number, number], [number, number]] | null {
	const c = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2);
	if (Math.abs(c) > 1) return null;
	const one = (q2: number): [number, number] => [
		Math.atan2(y, x) - Math.atan2(l2 * Math.sin(q2), l1 + l2 * Math.cos(q2)),
		q2,
	];
	return [one(Math.acos(c)), one(-Math.acos(c))];
}

// ---- InfoNCE for points on the unit circle ----

/** Loss and its gradient with respect to the angles [anchor, positive, ...negatives] (radians). */
export function infoNce(angles: number[]): {
	loss: number;
	p: number;
	grad: number[];
} {
	const [a, ...others] = angles;
	const q = softmax(others.map((t) => Math.cos(a - t)));
	// dE/d(similarity k) = q_k − [k is the positive]
	const g = q.map((v, k) => v - (k === 0 ? 1 : 0));
	const pull = others.map((t, k) => g[k] * Math.sin(a - t));
	return {
		loss: -Math.log(q[0]),
		p: q[0],
		grad: [-pull.reduce((s, v) => s + v, 0), ...pull],
	};
}

// ---- Mixture density network with one-dimensional target ----

export interface Mix {
	pi: number[];
	mu: number[];
	sigma: number[];
}

export function mixture(net: Net2, x: number): Mix {
	const { y } = forward(net, [x]);
	const K = y.length / 3;
	return {
		pi: softmax(y.slice(0, K)),
		mu: y.slice(K, 2 * K),
		sigma: y.slice(2 * K).map(Math.exp),
	};
}

/** The weighted components πₖ N(t | μₖ, σₖ²); their sum is p(t | x). */
export const mixParts = (m: Mix, t: number) =>
	m.pi.map(
		(p, k) =>
			(p * Math.exp(-(((t - m.mu[k]) / m.sigma[k]) ** 2) / 2)) /
			(m.sigma[k] * Math.sqrt(2 * Math.PI)),
	);
export const mixDensity = (m: Mix, t: number) =>
	mixParts(m, t).reduce((s, v) => s + v, 0);
export const mixMean = (m: Mix) => dot(m.pi, m.mu);
export const mixSd = (m: Mix) => {
	const c = mixMean(m);
	return Math.sqrt(
		m.pi.reduce((s, p, k) => s + p * (m.sigma[k] ** 2 + (m.mu[k] - c) ** 2), 0),
	);
};
/** Mean of the component with the largest mixing coefficient. */
export const mixMode = (m: Mix) => m.mu[m.pi.indexOf(Math.max(...m.pi))];
