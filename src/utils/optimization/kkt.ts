// Small exact solvers for two-variable problems over a polygon {x : a_i · x <= b_i}, used by
// KktExplorer.astro to draw the KKT conditions. Two problems are supported:
//   projection: minimise ½‖x − t‖² (the closest feasible point to a target t);
//   linear:     maximise c · x (a linear program).
// Both are solved by enumerating candidate active sets (at most two constraints in 2-D), so the
// multipliers come out exactly, not from an iterative solver.

export interface Halfplane {
	/** Normal vector a of the constraint a · x <= b. */
	a: [number, number];
	b: number;
	label: string;
}

export interface KktResult {
	x: [number, number];
	/** One multiplier per constraint (0 for inactive ones). */
	lambda: number[];
	/** b_i − a_i · x for each constraint (slack, >= 0 when feasible). */
	slack: number[];
	/** Objective value at x. */
	value: number;
}

const EPS = 1e-9;
const dot = (u: readonly number[], v: readonly number[]) =>
	u[0] * v[0] + u[1] * v[1];

/** Solve a 2 × 2 system [[p, q], [r, s]] z = [e, f]; undefined when singular. */
function solve2(
	p: number,
	q: number,
	r: number,
	s: number,
	e: number,
	f: number,
): [number, number] | undefined {
	const det = p * s - q * r;
	if (Math.abs(det) < 1e-12) return undefined;
	return [(e * s - q * f) / det, (p * f - e * r) / det];
}

function feasible(cons: readonly Halfplane[], x: readonly number[]): boolean {
	return cons.every((c) => dot(c.a, x) <= c.b + 1e-7);
}

function slacks(cons: readonly Halfplane[], x: readonly number[]): number[] {
	return cons.map((c) => {
		const s = c.b - dot(c.a, x);
		return Math.abs(s) < 1e-9 ? 0 : s;
	});
}

/** Vertices of the feasible polygon in counter-clockwise order. */
export function polygonVertices(
	cons: readonly Halfplane[],
): [number, number][] {
	const pts: [number, number][] = [];
	for (let i = 0; i < cons.length; i++) {
		for (let j = i + 1; j < cons.length; j++) {
			const p = solve2(
				cons[i].a[0],
				cons[i].a[1],
				cons[j].a[0],
				cons[j].a[1],
				cons[i].b,
				cons[j].b,
			);
			if (!p || !feasible(cons, p)) continue;
			if (pts.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-7))
				continue;
			pts.push(p);
		}
	}
	const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
	const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
	return pts.sort(
		(p, q) =>
			Math.atan2(p[1] - cy, p[0] - cx) - Math.atan2(q[1] - cy, q[0] - cx),
	);
}

/** argmin ½‖x − t‖² subject to the constraints, with KKT multipliers. */
export function solveProjection(
	cons: readonly Halfplane[],
	t: readonly [number, number],
): KktResult {
	const n = cons.length;
	const finish = (x: [number, number], lam: number[]): KktResult => ({
		x,
		lambda: lam,
		slack: slacks(cons, x),
		value: 0.5 * ((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2),
	});
	// No active constraint: the target itself.
	if (feasible(cons, t)) return finish([t[0], t[1]], new Array(n).fill(0));
	let best: KktResult | undefined;
	const consider = (r: KktResult) => {
		if (!best || r.value < best.value - EPS) best = r;
	};
	// One active constraint: project onto the line a · x = b.
	for (let i = 0; i < n; i++) {
		const { a, b } = cons[i];
		const lam = (dot(a, t) - b) / dot(a, a);
		if (lam < -EPS) continue;
		const x: [number, number] = [t[0] - lam * a[0], t[1] - lam * a[1]];
		if (!feasible(cons, x)) continue;
		const l = new Array(n).fill(0);
		l[i] = Math.max(0, lam);
		consider(finish(x, l));
	}
	// Two active constraints: the vertex, with t − x = λ_i a_i + λ_j a_j.
	for (let i = 0; i < n; i++) {
		for (let j = i + 1; j < n; j++) {
			const ai = cons[i].a;
			const aj = cons[j].a;
			const x = solve2(ai[0], ai[1], aj[0], aj[1], cons[i].b, cons[j].b);
			if (!x || !feasible(cons, x)) continue;
			const lam = solve2(ai[0], aj[0], ai[1], aj[1], t[0] - x[0], t[1] - x[1]);
			if (!lam || lam[0] < -EPS || lam[1] < -EPS) continue;
			const l = new Array(n).fill(0);
			l[i] = Math.max(0, lam[0]);
			l[j] = Math.max(0, lam[1]);
			consider(finish(x, l));
		}
	}
	if (!best)
		throw new Error(
			"solveProjection: no KKT point found (empty feasible set?)",
		);
	return best;
}

/** argmax c · x over a bounded polygon, with multipliers c = Σ λ_i a_i, λ >= 0. */
export function solveLinear(
	cons: readonly Halfplane[],
	c: readonly [number, number],
): KktResult {
	const n = cons.length;
	let best: KktResult | undefined;
	for (let i = 0; i < n; i++) {
		for (let j = i + 1; j < n; j++) {
			const ai = cons[i].a;
			const aj = cons[j].a;
			const x = solve2(ai[0], ai[1], aj[0], aj[1], cons[i].b, cons[j].b);
			if (!x || !feasible(cons, x)) continue;
			const lam = solve2(ai[0], aj[0], ai[1], aj[1], c[0], c[1]);
			if (!lam || lam[0] < -EPS || lam[1] < -EPS) continue;
			const value = dot(c, x);
			if (best && value <= best.value + EPS) continue;
			const l = new Array(n).fill(0);
			l[i] = Math.max(0, lam[0]);
			l[j] = Math.max(0, lam[1]);
			best = { x, lambda: l, slack: slacks(cons, x), value };
		}
	}
	if (!best)
		throw new Error(
			"solveLinear: no optimal vertex found (unbounded problem?)",
		);
	return best;
}

/** The production polygon used in the duality post. */
export const productionPolygon: Halfplane[] = [
	{ a: [1, 1], b: 4, label: "x + y ≤ 4" },
	{ a: [1, 3], b: 6, label: "x + 3y ≤ 6" },
	{ a: [1, 0], b: 3.5, label: "x ≤ 3.5" },
	{ a: [-1, 0], b: 0, label: "x ≥ 0" },
	{ a: [0, -1], b: 0, label: "y ≥ 0" },
];
