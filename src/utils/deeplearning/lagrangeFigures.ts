// Figure data of the post on Lagrange multipliers: counts of two classes on the line p₁ + p₂ = 1, a
// path with a sharp point, and two inequality constraints that meet in a corner.
import { type Vec, scenes } from "./lagrange";
import type { RegionPanel } from "./regionPlot";

const counts = (a: number, b: number) =>
	a > 0 && b > 0 ? 3 * Math.log(a) + Math.log(b) : -99;
const best = counts(0.75, 0.25);

export const countPanels: RegionPanel[] = [
	{
		title: "3 ln p₁ + ln p₂ on the line p₁ + p₂ = 1",
		x: [0, 1.25],
		y: [0, 1.25],
		xLabel: "p₁",
		yLabel: "p₂",
		lines: [
			...[-3.6, counts(0.5, 0.5), best, -1.2, -0.4].map((level) => ({
				f: (a: number, b: number) => counts(a, b) - level,
				tone: 0 as const,
				thin: level !== best,
			})),
			{ f: (a, b) => a + b - 1 },
		],
		points: [
			{ x: 0.75, y: 0.25, k: 1 },
			{ x: 0.5, y: 0.5, k: 0 },
		],
		labels: [
			{ x: 0.93, y: 0.3, text: "(3/4, 1/4)" },
			{ x: 0.37, y: 0.46, text: "(½, ½)" },
		],
		grid: 200,
	},
];

export const cuspPanels: RegionPanel[] = [
	{
		title: "x₁³ + x₂² = 0, and f = x₁ grows to the right",
		x: [-1.6, 1],
		y: [-1.3, 1.3],
		lines: [
			...[-1.5, -1, -0.5, 0, 0.5].map((c) => ({
				f: (a: number) => a - c - 1e-6,
				tone: 0 as const,
				thin: true,
			})),
			{ f: (a, b) => Math.cbrt(b * b) + a },
		],
		points: [{ x: 0, y: 0, k: 1 }],
		labels: [{ x: 0.42, y: 0.08, text: "best point" }],
		grid: 200,
	},
];

const { f } = scenes.hill;
const corner: Vec = [1, 2];
/** Arrow from the corner, scaled to fit; the tip gets a dot. */
const scale = 0.15;
const tip = (v: Vec): Vec => [
	corner[0] + scale * v[0],
	corner[1] + scale * v[1],
];
// At (1, 2): ∇f = (6, −2), and the multipliers 3 and 14 give 3(−2, −4) and 14(0, 1).
const arrows: Vec[] = [tip([6, -2]), tip([-6, -12]), tip([0, 14])];

export const cornerPanels: RegionPanel[] = [
	{
		title: "Inside the fence and north of the wall",
		x: [-2.6, 4.8],
		y: [-0.9, 4.9],
		region: (a, b) =>
			a * a + b * b <= 5 && b >= 2
				? { k: 2, strength: 0.7 }
				: { k: 2, strength: 0 },
		lines: [
			...[9, 5.5, 0.5, -8, -18].map((level) => ({
				f: (a: number, b: number) => f([a, b]) - level,
				tone: 0 as const,
				thin: true,
			})),
			{ f: (a, b) => a * a + b * b - 5 },
			{ f: (_, b) => b - 2 - 1e-6 },
		],
		segments: arrows.map((to) => ({ from: corner, to })),
		points: [
			{ x: corner[0], y: corner[1], k: 1 },
			{ x: 4, y: 1.5, k: 0 },
			...arrows.map(([x, y]) => ({ x, y, k: 1 as const })),
		],
		labels: [
			{ x: 2.15, y: 1.45, text: "∇f" },
			{ x: -0.35, y: 0.1, text: "λ∇g" },
			{ x: 1.5, y: 4.0, text: "μ∇h" },
			{ x: 4, y: 1.05, text: "top" },
		],
	},
];
