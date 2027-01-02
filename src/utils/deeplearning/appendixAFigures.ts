// Figure data for the linear algebra post (appendix A of the book). Numbers come from a NumPy
// script: the example matrix C = I + w wᵀ with w = (1, 2, 2), and the measured solve times.
import type { PlotSpec } from "../charts/dataPlot";
import type { RegionPanel } from "./regionPlot";

const C = [
	[2, 2, 2],
	[2, 5, 4],
	[2, 4, 5],
];

/** The six ways to take one entry from each row and each column of C, with their signs. */
export const signedProducts = (
	[
		[[0, 1, 2], "+"],
		[[1, 2, 0], "+"],
		[[2, 0, 1], "+"],
		[[0, 2, 1], "−"],
		[[1, 0, 2], "−"],
		[[2, 1, 0], "−"],
	] as const
).map(([cols, sign]) => {
	const picked = cols.map((j, i) => C[i][j]);
	return {
		rows: C.map((row, i) => row.map((v, j) => (j === cols[i] ? v : null))),
		values: true,
		cell: 28,
		note: `${picked.join("·")} → ${sign}${picked.reduce((p, v) => p * v, 1)}`,
	};
});

/** A diagonal matrix plus u uᵀ + v vᵀ, and the inverse, for N = 10 and M = 2. */
const N = 10;
const d = Array.from({ length: N }, (_, i) => 1 + (i % 3) * 0.5);
const U = Array.from({ length: N }, (_, i) => [
	Math.cos(0.5 * i),
	Math.sin(0.9 * i + 0.4),
]);
const grid = (f: (i: number, j: number) => number) =>
	Array.from({ length: N }, (_, i) =>
		Array.from({ length: N }, (_, j) => f(i, j)),
	);
const uu = (i: number, j: number) => U[i][0] * U[j][0] + U[i][1] * U[j][1];
// The 2 × 2 matrix D + C A⁻¹ B of the Woodbury identity, with D = I and C = Bᵀ = Uᵀ.
const small = [0, 1].map((p) =>
	[0, 1].map(
		(q) =>
			(p === q ? 1 : 0) + U.reduce((s, u, i) => s + (u[p] * u[q]) / d[i], 0),
	),
);
const smallDet = small[0][0] * small[1][1] - small[0][1] * small[1][0];
const correction = (i: number, j: number) =>
	(U[i][0] * (small[1][1] * U[j][0] - small[0][1] * U[j][1]) +
		U[i][1] * (small[0][0] * U[j][1] - small[1][0] * U[j][0])) /
	(smallDet * d[i] * d[j]);
export const fullMatrix = grid((i, j) => (i === j ? d[i] : 0) + uu(i, j));
export const fullInverse = grid(
	(i, j) => (i === j ? 1 / d[i] : 0) - correction(i, j),
);

export const woodburyPanels = [
	{ rows: grid((i, j) => (i === j ? d[i] : 0)), note: "A: diagonal" },
	{ rows: U, note: "B: 10 × 2" },
	{ rows: fullMatrix, note: "A + BBᵀ" },
	{ rows: fullInverse, note: "its inverse" },
].map((p) => ({ ...p, label: p.note, cell: 13 }));

type M2 = [number, number, number, number];
/** A parallelogram: the image of the unit square under [[a, b], [c, d]], given as a, b, c, d. */
const box = (title: string, [a, b, c, e]: M2): RegionPanel => {
	const det = a * e - b * c;
	const corners: [number, number][] = [
		[0, 0],
		[a, c],
		[a + b, c + e],
		[b, e],
	];
	return {
		title,
		x: [-0.9, 4],
		y: [-0.5, 3.7],
		region: (x, y) => {
			const s = (e * x - b * y) / det;
			const t = (a * y - c * x) / det;
			const inside = s >= 0 && s <= 1 && t >= 0 && t <= 1;
			return { k: 0, strength: inside ? 0.6 : 0 };
		},
		segments: corners.map((from, i) => ({ from, to: corners[(i + 1) % 4] })),
	};
};
export const areaPanels = [
	box("Unit square: area 1", [1, 0, 0, 1]),
	box("After B: area 2", [2, 1, 0, 1]),
	box("After A as well: area 3", [2, 1, 1, 2]),
];

/** Milliseconds to solve (A + BBᵀ)x = y with M = 10: [N, direct, Woodbury]. */
const times = [
	[250, 0.576, 0.0148],
	[500, 3.12, 0.0204],
	[1000, 18.2, 0.0338],
	[2000, 115, 0.0504],
	[4000, 728, 0.092],
];
export const timePlot: PlotSpec = {
	height: 300,
	x: {
		min: 200,
		max: 5000,
		log: true,
		ticks: [250, 500, 1000, 2000, 4000],
		label: "N, the size of the matrix",
		short: "N",
	},
	y: {
		min: 0.01,
		max: 1000,
		log: true,
		ticks: [0.01, 0.1, 1, 10, 100, 1000],
		label: "milliseconds",
	},
	series: [
		{
			name: "solve the N × N system",
			tone: 2,
			dots: true,
			points: times.map(([n, t]) => [n, t]),
		},
		{
			name: "Woodbury, with a 10 × 10 system",
			tone: 1,
			dots: true,
			points: times.map(([n, , t]) => [n, t]),
		},
	],
};
