// Small exact graph-spectrum routines for GraphSpectrum.astro and the spectral-graph-theory post:
// Laplacians, a Jacobi eigen-solver for small symmetric matrices, heat (low-pass) filtering in the
// graph Fourier basis, repeated GCN propagation and 1-Weisfeiler–Leman colour refinement.
// Everything is computed on graphs of a dozen nodes, so dense O(n³) code is fine. Results were
// checked against numpy.linalg.eigh and a Python 1-WL implementation.

export interface GraphSpec {
	/** Number of nodes; nodes are 0 … n − 1. */
	n: number;
	/** Undirected edges [i, j]. */
	edges: [number, number][];
	/** Node positions in [0, 1] × [0, 1] (y down) for drawing. */
	pos: [number, number][];
	/** Where to print each node's value (default: below, or above for nodes in the lower third). */
	labelAt?: ("above" | "below" | "left" | "right")[];
	name?: string;
}

export type Matrix = number[][];

export function adjacency(g: GraphSpec): Matrix {
	const A = Array.from({ length: g.n }, () => new Array<number>(g.n).fill(0));
	for (const [i, j] of g.edges) {
		A[i][j] = 1;
		A[j][i] = 1;
	}
	return A;
}

export function degrees(g: GraphSpec): number[] {
	return adjacency(g).map((row) => row.reduce((s, v) => s + v, 0));
}

/** Combinatorial Laplacian L = D − A. */
export function laplacian(g: GraphSpec): Matrix {
	const A = adjacency(g);
	const d = degrees(g);
	return A.map((row, i) => row.map((v, j) => (i === j ? d[i] : 0) - v));
}

/** GCN propagation matrix D̂^{-1/2} (A + I) D̂^{-1/2} (Kipf & Welling's renormalization trick). */
export function gcnPropagation(g: GraphSpec): Matrix {
	const A = adjacency(g);
	const dh = A.map((row) => row.reduce((s, v) => s + v, 0) + 1);
	return A.map((row, i) =>
		row.map((v, j) => (v + (i === j ? 1 : 0)) / Math.sqrt(dh[i] * dh[j])),
	);
}

export function matVec(M: Matrix, x: readonly number[]): number[] {
	return M.map((row) => row.reduce((s, v, j) => s + v * x[j], 0));
}

/** xᵀ L x = Σ over edges (x_i − x_j)², the Dirichlet energy. */
export function dirichlet(g: GraphSpec, x: readonly number[]): number {
	return g.edges.reduce((s, [i, j]) => s + (x[i] - x[j]) ** 2, 0);
}

export interface Eigen {
	/** Eigenvalues in ascending order. */
	values: number[];
	/** vectors[k] is the unit eigenvector for values[k]. */
	vectors: number[][];
}

/**
 * Eigen-decomposition of a small symmetric matrix by cyclic Jacobi rotations. Each eigenvector is
 * normalised to unit length and its sign fixed so that its first entry with |v| > 1e-6 is
 * positive, which makes the output deterministic.
 */
export function symmetricEigen(M: Matrix, tol = 1e-24, maxSweeps = 100): Eigen {
	const n = M.length;
	const a = M.map((r) => [...r]);
	const v = Array.from({ length: n }, (_, i) =>
		Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
	);
	for (let sweep = 0; sweep < maxSweeps; sweep++) {
		let off = 0;
		for (let p = 0; p < n; p++)
			for (let q = p + 1; q < n; q++) off += a[p][q] ** 2;
		if (off < tol) break;
		for (let p = 0; p < n; p++) {
			for (let q = p + 1; q < n; q++) {
				if (Math.abs(a[p][q]) < 1e-300) continue;
				const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
				const t =
					Math.sign(theta || 1) /
					(Math.abs(theta) + Math.sqrt(theta * theta + 1));
				const c = 1 / Math.sqrt(t * t + 1);
				const s = t * c;
				for (let k = 0; k < n; k++) {
					const akp = a[k][p];
					const akq = a[k][q];
					a[k][p] = c * akp - s * akq;
					a[k][q] = s * akp + c * akq;
				}
				for (let k = 0; k < n; k++) {
					const apk = a[p][k];
					const aqk = a[q][k];
					a[p][k] = c * apk - s * aqk;
					a[q][k] = s * apk + c * aqk;
				}
				for (let k = 0; k < n; k++) {
					const vkp = v[k][p];
					const vkq = v[k][q];
					v[k][p] = c * vkp - s * vkq;
					v[k][q] = s * vkp + c * vkq;
				}
			}
		}
	}
	const order = Array.from({ length: n }, (_, i) => i).sort(
		(i, j) => a[i][i] - a[j][j],
	);
	const values = order.map((i) => (Math.abs(a[i][i]) < 1e-10 ? 0 : a[i][i]));
	const vectors = order.map((i) => {
		const col = v.map((row) => row[i]);
		const first = col.find((x) => Math.abs(x) > 1e-6) ?? 1;
		return col.map((x) => {
			const y = first < 0 ? -x : x;
			return Math.abs(y) < 1e-12 ? 0 : y;
		});
	});
	return { values, vectors };
}

/** Graph Fourier transform x̂_k = u_kᵀ x. */
export function gft(e: Eigen, x: readonly number[]): number[] {
	return e.vectors.map((u) => u.reduce((s, ui, i) => s + ui * x[i], 0));
}

/** Inverse transform Σ_k x̂_k u_k. */
export function igft(e: Eigen, xh: readonly number[]): number[] {
	const n = e.vectors[0].length;
	const y = new Array<number>(n).fill(0);
	e.vectors.forEach((u, k) => {
		for (let i = 0; i < n; i++) y[i] += xh[k] * u[i];
	});
	return y;
}

/** Heat filter: y = U exp(−τΛ) Uᵀ x, a low-pass filter whose strength grows with τ. */
export function heatFilter(
	e: Eigen,
	x: readonly number[],
	tau: number,
): { y: number[]; xh: number[]; yh: number[] } {
	const xh = gft(e, x);
	const yh = xh.map((c, k) => c * Math.exp(-tau * e.values[k]));
	return { y: igft(e, yh), xh, yh };
}

/** x, P x, P² x, …, P^steps x for the GCN propagation matrix P. */
export function gcnSmoothing(
	g: GraphSpec,
	x: readonly number[],
	steps: number,
): number[][] {
	const P = gcnPropagation(g);
	const out = [[...x]];
	for (let k = 0; k < steps; k++) out.push(matVec(P, out[k]));
	return out;
}

/**
 * 1-Weisfeiler–Leman colour refinement run jointly on several graphs, so colours are comparable
 * across them. rounds[r][g][v] is the colour of node v of graph g after r rounds (round 0: all
 * nodes colour 0). Stops after the first round that splits no colour class in any graph; that
 * last round repeats the previous colours and confirms they are stable.
 */
export function wlRefine(
	graphs: readonly GraphSpec[],
	maxRounds = 10,
): number[][][] {
	const adj = graphs.map((g) => {
		const a: number[][] = Array.from({ length: g.n }, () => []);
		for (const [i, j] of g.edges) {
			a[i].push(j);
			a[j].push(i);
		}
		return a;
	});
	let cols = graphs.map((g) => new Array<number>(g.n).fill(0));
	const rounds = [cols];
	for (let r = 0; r < maxRounds; r++) {
		const sigs = cols.map((c, gi) =>
			c.map(
				(cv, v) =>
					`${cv}|${adj[gi][v]
						.map((u) => c[u])
						.sort((p, q) => p - q)
						.join(",")}`,
			),
		);
		const uniq = [...new Set(sigs.flat())].sort();
		const next = sigs.map((sg) => sg.map((s) => uniq.indexOf(s)));
		const before = new Set(cols.flat()).size;
		const after = uniq.length;
		const split =
			after > before ||
			next.some((c, gi) => new Set(c).size > new Set(cols[gi]).size);
		if (!split) {
			// A round that splits nothing confirms the colouring is stable; keep the old numbering.
			rounds.push(cols.map((c) => [...c]));
			break;
		}
		rounds.push(next);
		cols = next;
	}
	return rounds;
}

/** Sorted colour histogram of one graph, e.g. "0×2, 1×4". */
export function colourHistogram(colours: readonly number[]): string {
	const counts = new Map<number, number>();
	for (const c of colours) counts.set(c, (counts.get(c) ?? 0) + 1);
	return [...counts.entries()]
		.sort((a, b) => a[0] - b[0])
		.map(([c, k]) => `${c}×${k}`)
		.join(", ");
}

/** The post's running example: a 4-cycle 0–1–3–2 bridged by 3–4 to a triangle 4–5–6 with a pendant 7. */
export const exampleGraph: GraphSpec = {
	name: "example",
	n: 8,
	edges: [
		[0, 1],
		[0, 2],
		[1, 3],
		[2, 3],
		[3, 4],
		[4, 5],
		[4, 6],
		[4, 7],
		[5, 6],
	],
	pos: [
		[0.06, 0.5],
		[0.21, 0.84],
		[0.21, 0.16],
		[0.36, 0.5],
		[0.6, 0.5],
		[0.78, 0.16],
		[0.9, 0.56],
		[0.64, 0.9],
	],
	labelAt: [
		"left",
		"below",
		"above",
		"below",
		"above",
		"above",
		"below",
		"right",
	],
};

/** A noisy two-community signal on exampleGraph: positive on the 4-cycle, negative on the rest. */
export const exampleSignal = [1.2, 0.8, 1.3, 0.9, -0.7, -1.3, -0.8, -1.2];

const hexagon = (cx: number): [number, number][] =>
	Array.from({ length: 6 }, (_, k) => {
		const a = (Math.PI / 3) * k - Math.PI / 2;
		return [cx + 0.32 * Math.cos(a), 0.5 + 0.4 * Math.sin(a)];
	});

/** Two disjoint triangles and a 6-cycle: non-isomorphic, both 2-regular, so 1-WL cannot tell them apart. */
export const twoTriangles: GraphSpec = {
	name: "two triangles",
	n: 6,
	edges: [
		[0, 1],
		[1, 2],
		[2, 0],
		[3, 4],
		[4, 5],
		[5, 3],
	],
	pos: [
		[0.25, 0.15],
		[0.45, 0.5],
		[0.05, 0.5],
		[0.75, 0.5],
		[0.95, 0.85],
		[0.55, 0.85],
	],
};

export const sixCycle: GraphSpec = {
	name: "6-cycle",
	n: 6,
	edges: [
		[0, 1],
		[1, 2],
		[2, 3],
		[3, 4],
		[4, 5],
		[5, 0],
	],
	pos: hexagon(0.5),
};

/** A path on 4 nodes and a star on 4 nodes: same number of edges, told apart by 1-WL in one round. */
export const path4: GraphSpec = {
	name: "path",
	n: 4,
	edges: [
		[0, 1],
		[1, 2],
		[2, 3],
	],
	pos: [
		[0.1, 0.5],
		[0.37, 0.5],
		[0.63, 0.5],
		[0.9, 0.5],
	],
};

export const star4: GraphSpec = {
	name: "star",
	n: 4,
	edges: [
		[0, 1],
		[0, 2],
		[0, 3],
	],
	pos: [
		[0.5, 0.55],
		[0.15, 0.2],
		[0.85, 0.2],
		[0.5, 0.95],
	],
};
