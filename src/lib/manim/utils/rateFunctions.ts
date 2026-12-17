// Rate functions map an animation's linear progress t in [0, 1] to the progress shown
// (manimlib/utils/rate_functions.py).

import { bezier } from "./bezier";

export type RateFunc = (t: number) => number;

export const linear: RateFunc = (t) => t;

/** Zero first and second derivatives at both ends; equal to bezier([0, 0, 0, 1, 1, 1]). */
export const smooth: RateFunc = (t) => {
	const s = 1 - t;
	return t ** 3 * (10 * s * s + 5 * s * t + t * t);
};

export const rushInto: RateFunc = (t) => 2 * smooth(0.5 * t);
export const rushFrom: RateFunc = (t) => 2 * smooth(0.5 * (t + 1)) - 1;
export const slowInto: RateFunc = (t) => Math.sqrt(1 - (1 - t) * (1 - t));

export const doubleSmooth: RateFunc = (t) =>
	t < 0.5 ? 0.5 * smooth(2 * t) : 0.5 * (1 + smooth(2 * t - 1));

export const thereAndBack: RateFunc = (t) =>
	smooth(t < 0.5 ? 2 * t : 2 * (1 - t));

export const thereAndBackWithPause =
	(pauseRatio = 1 / 3): RateFunc =>
	(t) => {
		const a = 2 / (1 - pauseRatio);
		if (t < 0.5 - pauseRatio / 2) return smooth(a * t);
		if (t < 0.5 + pauseRatio / 2) return 1;
		return smooth(a - a * t);
	};

export const runningStart =
	(pullFactor = -0.5): RateFunc =>
	(t) =>
		bezier([0, 0, pullFactor, pullFactor, 1, 1, 1])(t);

export const overshoot =
	(pullFactor = 1.5): RateFunc =>
	(t) =>
		bezier([0, 0, pullFactor, pullFactor, 1, 1])(t);

export const notQuiteThere =
	(func: RateFunc = smooth, proportion = 0.7): RateFunc =>
	(t) =>
		proportion * func(t);

export const wiggle =
	(wiggles = 2): RateFunc =>
	(t) =>
		thereAndBack(t) * Math.sin(wiggles * Math.PI * t);

/** Run `func` only between `a` and `b`, holding its end values outside. */
export const squishRateFunc =
	(func: RateFunc, a = 0.4, b = 0.6): RateFunc =>
	(t) => {
		if (a === b) return a;
		if (t < a) return func(0);
		if (t > b) return func(1);
		return func((t - a) / (b - a));
	};

export const lingering: RateFunc = (t) => squishRateFunc(linear, 0, 0.8)(t);

export const exponentialDecay =
	(halfLife = 0.1): RateFunc =>
	(t) =>
		1 - Math.exp(-t / halfLife);
