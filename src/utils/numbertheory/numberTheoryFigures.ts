// Precomputed data tables and curves for the number-theory post, derived directly
// from numberTheory.ts so every chart and table stays synchronized with the code.
import {
	logIntegral,
	primeCountArray,
	zetaCriticalMagnitude,
} from "./numberTheory";

const MAX_PI_X = 2000;
const piArr = primeCountArray(MAX_PI_X);

/** Sample x points from 20 to 2000 for pi(x) vs x/ln(x) vs li(x). */
export const primeCountXs: number[] = Array.from(
	{ length: 199 },
	(_, i) => (i + 2) * 10,
);

export const primeCountPi = (x: number): number =>
	piArr[Math.min(MAX_PI_X, Math.max(0, Math.round(x)))];
export const primeCountXOverLn = (x: number): number =>
	x > 1 ? x / Math.log(x) : 0;
export const primeCountLi = (x: number): number => logIntegral(x);

/** Sample t points from 0.5 to 36 for |zeta(1/2 + it)| along the critical line. */
export const zetaTs: number[] = Array.from({ length: 356 }, (_, i) =>
	Number((0.5 + i * 0.1).toFixed(2)),
);
export const zetaMag = (t: number): number => zetaCriticalMagnitude(t);

/** First five non-trivial zeros on the critical line Re(s) = 1/2. */
export const firstZetaZeros = [
	14.134725, 21.02204, 25.010858, 30.424876, 32.935062,
];
