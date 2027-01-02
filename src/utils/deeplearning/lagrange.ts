// A function f on a disc |x|² ≤ η and on its edge: gradients, the multiplier that balances them, and
// the best point for a given η. The constraint is written g(x) = η − |x|² ≥ 0, so that λ ≥ 0 at the
// maximum. Used by LagrangeLab.astro and the post on Lagrange multipliers; checked against SciPy.

export type Vec = [number, number];

export interface Scene {
	f: (x: Vec) => number;
	grad: (x: Vec) => Vec;
	/** Value of η for the path. */
	eta: number;
	/** Half-width and centre of the visible square. */
	half: number;
	centre: Vec;
	/** Values of f at which a contour line is drawn. */
	levels: number[];
	/** Length of an arrow per unit of gradient. */
	arrow: number;
}

export const peak: Vec = [4, 1.5];

export const scenes = {
	/** A hill of height 10 that falls off twice as fast north–south as east–west. */
	hill: {
		f: ([a, b]) => 10 - (a - peak[0]) ** 2 - 2 * (b - peak[1]) ** 2,
		grad: ([a, b]) => [-2 * (a - peak[0]), -4 * (b - peak[1])],
		eta: 5,
		half: 5.2,
		centre: [0.7, 0],
		levels: [9, 5.5, 0, -10, -20, -30, -40.21, -55, -75],
		arrow: 0.17,
	},
	/** Variance uᵀSu along a direction u, for S with eigenvalues 6 and 1. */
	variance: {
		f: ([a, b]) => 5 * a * a + 4 * a * b + 2 * b * b,
		grad: ([a, b]) => [10 * a + 4 * b, 4 * a + 4 * b],
		eta: 1,
		half: 1.9,
		centre: [0, 0],
		levels: [1, 2.5, 4, 6, 9, 13, 18],
		arrow: 0.07,
	},
} satisfies Record<string, Scene>;

export type SceneName = keyof typeof scenes;

export const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1];

/** The point of the circle |x|² = η at an angle in degrees. */
export const onPath = (eta: number, deg: number): Vec => {
	const t = (deg * Math.PI) / 180;
	return [Math.sqrt(eta) * Math.cos(t), Math.sqrt(eta) * Math.sin(t)];
};

/** The gradient of f at x, the λ that cancels its part across the path, and what is left. */
export function balance(s: Scene, x: Vec) {
	const df = s.grad(x);
	const dg: Vec = [-2 * x[0], -2 * x[1]];
	const lambda = -dot(df, dg) / dot(dg, dg);
	const push: Vec = [lambda * dg[0], lambda * dg[1]];
	const rest: Vec = [df[0] + push[0], df[1] + push[1]];
	// Slope of f per unit of length, walking counter-clockwise.
	const r = Math.hypot(x[0], x[1]);
	const slope = dot(df, [-x[1] / r, x[0] / r]);
	return { df, dg, lambda, push, rest, slope };
}

/** Walk along the path until it is level: a gradient step for the angle, halved if f would fall. */
export function climb(s: Scene, deg: number, maxDeg = 4): number {
	const x = onPath(s.eta, deg);
	const { slope } = balance(s, x);
	let move = Math.max(-maxDeg, Math.min(maxDeg, slope * 4));
	while (s.f(onPath(s.eta, deg + move)) < s.f(x) && Math.abs(move) > 1e-9)
		move /= 2;
	return deg + move;
}

/** Where the hill's Lagrangian is stationary for a given λ. */
export const hillAt = (lambda: number): Vec => [
	peak[0] / (1 + lambda),
	(2 * peak[1]) / (2 + lambda),
];

/** Highest point of the hill inside the fence |x|² ≤ η, with its multiplier. */
export function bestInside(eta: number) {
	const size = (l: number) => dot(hillAt(l), hillAt(l));
	let lambda = 0;
	if (size(0) > eta) {
		let lo = 0;
		let hi = 1;
		while (size(hi) > eta) hi *= 2;
		for (let i = 0; i < 80; i++) {
			const mid = (lo + hi) / 2;
			if (size(mid) > eta) lo = mid;
			else hi = mid;
		}
		lambda = (lo + hi) / 2;
	}
	const x = hillAt(lambda);
	return { x, lambda, slack: eta - dot(x, x), f: scenes.hill.f(x) };
}
