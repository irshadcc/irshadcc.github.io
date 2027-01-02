// Data for the Muon post: the step-through of Muon's Newton–Schulz iteration on a 2 × 2 matrix
// (for AlgoSteps) and the curves of the singular-value maps (for DataPlot). Every number is
// computed with orthogonalize.ts.
// Usage in .mdx:
//   import { orthogonalizeFigure, scheduleCurves } from "../../utils/optimizers/muonFigures";
//   <AlgoSteps figure={orthogonalizeFigure()} />

import type { AlgoFigure, AlgoStep, Cell } from "../algorithms/algoScene";
import {
	CLASSIC,
	type Coeffs,
	MUON,
	type Matrix,
	POLAR_EXPRESS,
	frobenius,
	iterate,
	mul,
	poly,
	singularValues2,
	step,
	transpose,
} from "./orthogonalize.ts";

/** U and V of the worked example: rotations with rational entries, singular values 4 and 1. */
const U: Matrix = [
	[0.6, -0.8],
	[0.8, 0.6],
];
const V: Matrix = [
	[0.8, -0.6],
	[0.6, 0.8],
];
export const exampleM = mul(
	mul(U, [
		[4, 0],
		[0, 1],
	]),
	transpose(V),
);
export const examplePolar = mul(U, transpose(V));

const circle = Array.from({ length: 73 }, (_, i) => {
	const t = (i / 72) * 2 * Math.PI;
	return [Math.cos(t), Math.sin(t)] as const;
});
const image = (X: Matrix): [number, number][] =>
	circle.map(([x, y]) => [
		X[0][0] * x + X[0][1] * y,
		X[1][0] * x + X[1][1] * y,
	]);

const fmt = (v: number) => v.toFixed(3).replace("-", "−");
const grid = (X: Matrix, title: string) => {
	const [s1, s2] = singularValues2(X);
	const cells: Cell[][] = X.map((row) => row.map(fmt));
	return {
		kind: "grid" as const,
		title: `${title}: σ = ${fmt(s1)}, ${fmt(s2)}`,
		cells,
		cellW: 62,
	};
};
const ellipse = (X: Matrix) => ({
	kind: "plot" as const,
	title: "Image of the unit circle",
	x: [-1.3, 1.3] as [number, number],
	y: [-1.3, 1.3] as [number, number],
	w: 240,
	h: 240,
	plane: true,
	series: [
		{
			pts: image([
				[1, 0],
				[0, 1],
			]),
			dashed: true,
			tone: "dim" as const,
		},
		{ pts: image(X), thick: true, tone: "accent" as const },
	],
});

export function orthogonalizeFigure(): AlgoFigure {
	const norm = frobenius(exampleM);
	let X = exampleM.map((row) => row.map((v) => v / norm));
	const steps: AlgoStep[] = [
		{
			label: "Normalise",
			note: `Divide M by its Frobenius norm √17 = ${fmt(norm)}. The singular values 4 and 1 become 0.970 and 0.243, both inside (0, 1]. The dashed circle is the goal: both singular values equal to 1.`,
			row: true,
			panels: [grid(X, "X₀"), ellipse(X)],
		},
	];
	for (let k = 1; k <= 5; k++) {
		X = step(X, MUON[0]);
		const [s1, s2] = singularValues2(X);
		const what =
			k === 1
				? "The small singular value jumps from 0.243 to about 0.73 while the large one falls, so the ellipse is already nearly round."
				: `The two singular values are now ${fmt(s1)} and ${fmt(s2)}. The ellipse stays round but its size swings above and below the circle, because Muon's polynomial has no stable fixed point.`;
		steps.push({
			label: `Step ${k}`,
			note: what,
			row: true,
			panels: [grid(X, `X${"₀₁₂₃₄₅"[k]}`), ellipse(X)],
		});
	}
	steps.push({
		label: "Exact",
		note: "The exact polar factor UVᵀ is a pure rotation with both singular values 1. Step 5 is close to 0.74 times this matrix: the directions are right and the overall size is not, which the learning rate absorbs.",
		row: true,
		panels: [grid(examplePolar, "UVᵀ"), ellipse(examplePolar)],
	});
	return {
		title: "Muon's five Newton–Schulz steps on a 2 × 2 matrix",
		steps,
	};
}

/** Log-spaced singular values from lo to 1. */
export const logSpace = (lo: number, n = 241): number[] =>
	Array.from({ length: n }, (_, i) => lo * (1 / lo) ** (i / (n - 1)));

const SCHEDULES: [string, Coeffs[]][] = [
	["classic quintic", CLASSIC],
	["Muon", MUON],
	["Polar Express", POLAR_EXPRESS],
];

/** Singular value after `steps` Newton–Schulz steps against the one it started from. */
export const scheduleCurves = (steps = 5) =>
	SCHEDULES.map(([name, schedule], i) => ({
		name,
		tone: (i + 1) as 1 | 2 | 3,
		points: logSpace(1e-3, 1501).map(
			(s) => [s, iterate(s, schedule, steps)] as [number, number],
		),
	}));

/** The one-step polynomials p(s) of the cubic, classic quintic and Muon iterations. */
export const polynomials = [
	{ name: "cubic", fn: (s: number) => 1.5 * s - 0.5 * s ** 3 },
	{ name: "classic quintic", fn: (s: number) => poly(CLASSIC[0], s) },
	{ name: "Muon", fn: (s: number) => poly(MUON[0], s) },
];
