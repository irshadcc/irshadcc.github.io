// Data for the "Training with Adam in practice" figures of the gradient descent post: how Adam
// and AdamW shrink weights, how large Adam's first steps are, what one gradient spike does to
// its step size, and the cost of a batch size. Checked against optax and Monte Carlo runs.

export type Point = [number, number];

export interface AdamOptions {
	lr: number;
	beta1?: number;
	beta2?: number;
	eps?: number;
	/** Added to the gradient, as an L2 penalty (Adam). */
	l2?: number;
	/** Applied to the weight directly, times the learning rate (AdamW). */
	decay?: number;
}

/** Runs Adam on one weight; `grad` gets the 1-based step. Returns the weight after every step. */
export function runAdam(
	w0: number,
	steps: number,
	grad: (t: number) => number,
	o: AdamOptions,
): number[] {
	const { lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, l2 = 0, decay = 0 } = o;
	let w = w0;
	let s = 0;
	let r = 0;
	const path = [w];
	for (let t = 1; t <= steps; t++) {
		const g = grad(t) + l2 * w;
		s = beta1 * s + (1 - beta1) * g;
		r = beta2 * r + (1 - beta2) * g * g;
		const sHat = s / (1 - beta1 ** t);
		const rHat = r / (1 - beta2 ** t);
		w = (1 - lr * decay) * w - (lr * sHat) / (Math.sqrt(rHat) + eps);
		path.push(w);
	}
	return path;
}

/** A weight whose gradient is +size, -size, +size, ...: the loss does not pull it anywhere. */
export function decayPath(
	size: number,
	kind: "l2" | "decoupled",
	steps = 3000,
	every = 50,
): Point[] {
	const o = kind === "l2" ? { lr: 0.01, l2: 0.1 } : { lr: 0.01, decay: 0.1 };
	return runAdam(1, steps, (t) => (t % 2 ? size : -size), o)
		.map((w, t): Point => [t, w])
		.filter(([t]) => t % every === 0);
}

/** RMS of Adam's step divided by the learning rate, for pure-noise gradients (r-hat = variance). */
export const noiseStep = (t: number, beta1 = 0.9) =>
	Math.sqrt(
		((1 - beta1) * (1 + beta1 ** t)) / ((1 + beta1) * (1 - beta1 ** t)),
	);

export const warmup = (t: number, length: number) => Math.min(1, t / length);

/** Step size over learning rate around one gradient of `spike`; all other gradients are 1. */
export function spikeSteps(
	beta2: number,
	spike: number,
	before = 20,
	after = 400,
): Point[] {
	// Start from the steady state of a constant gradient of 1, where both moments are 1.
	let s = 1;
	let r = 1;
	const out: Point[] = [];
	for (let k = -before; k <= after; k++) {
		const g = k === 0 ? spike : 1;
		s = 0.9 * s + 0.1 * g;
		r = beta2 * r + (1 - beta2) * g * g;
		out.push([k, s / Math.sqrt(r)]);
	}
	return out;
}

/** Steps and examples needed at batch size `ratio` x the noise scale, relative to the minimum. */
export const stepsNeeded = (ratio: number) => 1 + 1 / ratio;
export const examplesNeeded = (ratio: number) => 1 + ratio;

/** `n` points evenly spaced on a log axis. */
export const logSpace = (lo: number, hi: number, n: number) =>
	Array.from({ length: n }, (_, i) => lo * (hi / lo) ** (i / (n - 1)));
