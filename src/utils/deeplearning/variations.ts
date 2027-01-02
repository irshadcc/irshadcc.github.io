// Calculus of variations on a grid: a curve y(x) on [0, 1] with fixed ends, two functionals of it
// (its length, and ∫ y² + y'² dx), their functional derivatives, a smooth local nudge, and steps
// downhill. Used by VariationLab.astro and variationsFigures.ts.
// The functional derivative is (1/h)·∂F/∂yᵢ of the discretised functional, which tends to the
// Euler–Lagrange expression ∂G/∂y − d/dx ∂G/∂y′ as h → 0.

export type FunctionalName = "energy" | "length";

/** F[y] for values on an equally spaced grid over [0, 1]: trapezoid rule for y², exact slopes. */
export function functional(name: FunctionalName, y: number[]): number {
	const n = y.length - 1;
	const h = 1 / n;
	let sum = 0;
	for (let i = 0; i < n; i++) {
		const slope = (y[i + 1] - y[i]) / h;
		sum +=
			name === "length"
				? h * Math.hypot(1, slope)
				: h * ((y[i] ** 2 + y[i + 1] ** 2) / 2 + slope ** 2);
	}
	return sum;
}

/** Functional derivative at every grid point; 0 at the two ends, which may not move. */
export function functionalDerivative(
	name: FunctionalName,
	y: number[],
): number[] {
	const n = y.length - 1;
	const h = 1 / n;
	return y.map((v, i) => {
		if (i === 0 || i === n) return 0;
		const left = (v - y[i - 1]) / h;
		const right = (y[i + 1] - v) / h;
		return name === "length"
			? (left / Math.hypot(1, left) - right / Math.hypot(1, right)) / h
			: 2 * v - (2 * (right - left)) / h;
	});
}

/** ∫ f·g dx for two functions that vanish at the ends. */
export function inner(f: number[], g: number[]): number {
	return f.reduce((s, v, i) => s + v * g[i], 0) / (f.length - 1);
}

/** Half the width of a nudge. */
export const REACH = 0.16;

/** A smooth hill of height 1 around `at`, and exactly zero further away than REACH. */
export function hill(at: number, n: number): number[] {
	return Array.from({ length: n + 1 }, (_, i) => {
		const u = (i / n - at) / REACH;
		return Math.abs(u) < 1 ? (1 - u * u) ** 3 : 0;
	});
}

/** y + ε·η */
export const nudged = (y: number[], eta: number[], eps: number) =>
	y.map((v, i) => v + eps * eta[i]);

/** `steps` small steps against the functional derivative. */
export function descend(
	name: FunctionalName,
	y: number[],
	steps: number,
): number[] {
	const n = y.length - 1;
	// The fastest mode of both flows shrinks at a rate of at most 8 n² + 2.
	const rate = 1 / (8 * n * n + 2);
	let now = y;
	for (let s = 0; s < steps; s++)
		now = nudged(now, functionalDerivative(name, now), -rate);
	return now;
}

/** The curve from (0, 0) to (1, 1) with the smallest F. */
export const bestCurve = (name: FunctionalName, x: number) =>
	name === "length" ? x : Math.sinh(x) / Math.sinh(1);

/** Its value of F. */
export const bestValue = (name: FunctionalName) =>
	name === "length" ? Math.SQRT2 : 1 / Math.tanh(1);

export type StartName = "arch" | "wave" | "best";

/** Curves from (0, 0) to (1, 1) to begin with. */
export function startCurve(
	start: StartName,
	name: FunctionalName,
	n: number,
): number[] {
	return Array.from({ length: n + 1 }, (_, i) => {
		const x = i / n;
		if (start === "best") return bestCurve(name, x);
		return start === "arch"
			? x + 0.4 * Math.sin(Math.PI * x)
			: x + 0.2 * Math.sin(3 * Math.PI * x);
	});
}

/** Solution of ∂F/∂yᵢ = 0 for the discretised energy with n pieces, by shooting from the left. */
export function discreteBest(n: number): number[] {
	const y = [0, 1];
	while (y.length <= n)
		y.push((2 + 1 / (n * n)) * y[y.length - 1] - y[y.length - 2]);
	return y.map((v) => v / y[n]);
}
