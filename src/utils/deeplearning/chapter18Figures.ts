// Figure data of the Ch. 18 post (normalizing flows): a coupling layer as a box diagram, Jacobian
// patterns, the trained half-moon flow beside its data, and a one-dimensional continuous flow.
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import {
	type Point,
	drift,
	driftDensity,
	forward,
	lnDensity,
	normals,
} from "./chapter18";
import { moons } from "./chapter18Data";
import type { RegionPanel } from "./regionPlot";

export const layerNodes: BoxNode[] = [
	{
		id: "za",
		label: "z_A",
		sub: "first half",
		col: 0,
		row: 0,
		group: 0,
		note: "The first half of the numbers. It passes through the layer unchanged.",
	},
	{
		id: "zb",
		label: "z_B",
		sub: "second half",
		col: 0,
		row: 2,
		group: 2,
		note: "The second half. This is the part that the layer changes.",
	},
	{
		id: "net",
		label: "Network",
		sub: "gives s and b",
		col: 1,
		row: 1,
		group: 1,
		note: "Any neural network. It reads only the first half and returns one log scale s and one shift b for every number of the second half. It is never run backwards.",
	},
	{
		id: "op",
		label: "× exp(s) + b",
		sub: "element by element",
		col: 2,
		row: 2,
		group: 3,
		note: "Stretches and shifts every number of the second half. To undo it, subtract b and multiply by exp(−s).",
	},
	{
		id: "xa",
		label: "x_A = z_A",
		sub: "copied",
		col: 3,
		row: 0,
		group: 0,
		note: "Because this half is still there in the output, the network can be given the same input again on the way back.",
	},
	{
		id: "xb",
		label: "x_B",
		sub: "changed",
		col: 3,
		row: 2,
		group: 2,
		note: "The changed half. In the next layer, the two halves swap roles.",
	},
];

export const layerEdges: BoxEdge[] = [
	{ from: "za", to: "net" },
	{ from: "net", to: "op" },
	{ from: "za", to: "xa" },
	{ from: "zb", to: "op" },
	{ from: "op", to: "xb" },
];

const D = 6;
const pattern = (f: (i: number, j: number) => number) =>
	Array.from({ length: D }, (_, i) =>
		Array.from({ length: D }, (_, j) => f(i, j)),
	);
const heads = Array.from({ length: D }, (_, i) => String(i + 1));
/** 1 on the diagonal, 0.4 for other entries that may differ from zero. */
export const jacobianPanels = [
	{ label: "any network", rows: pattern((i, j) => (i === j ? 1 : 0.4)) },
	{
		label: "coupling layer",
		rows: pattern((i, j) => (i === j ? 1 : i >= D / 2 && j < D / 2 ? 0.4 : 0)),
	},
	{
		label: "autoregressive",
		rows: pattern((i, j) => (i === j ? 1 : j < i ? 0.4 : 0)),
	},
].map((p) => ({ ...p, rowHeads: heads, colHeads: heads, cell: 22 }));

const noise = normals(500, 3);
const samples = Array.from(
	{ length: 250 },
	(_, i) => forward([noise[2 * i], noise[2 * i + 1]]).x,
);
const frame = { x: [-3, 3] as Point, y: [-3, 3] as Point };
export const moonPanels: RegionPanel[] = [
	{
		title: "Data",
		...frame,
		points: moons.map(([x, y]) => ({ x, y, k: 0 })),
	},
	{
		title: "Samples of the flow",
		...frame,
		points: samples.map(([x, y]) => ({ x, y, k: 1 })),
	},
	{
		title: "Density of the flow",
		...frame,
		region: (x, y) => ({
			k: 1,
			strength: Math.min(1, Math.exp(lnDensity([x, y])) / 0.4),
		}),
	},
];

const times = Array.from({ length: 41 }, (_, i) => i / 20);
const starts = [-2.5, -2, -1.5, -1, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1, 1.5, 2];
export const pathPlot: PlotSpec = {
	x: { min: 0, max: 2, ticks: [0, 0.5, 1, 1.5, 2], label: "time t" },
	y: { min: -2.5, max: 2.5, ticks: [-2, -1, 0, 1, 2], label: "position x" },
	series: [...starts, 2.5].map((z) => ({
		name: `from ${z}`,
		tone: 1 as const,
		quiet: true,
		points: times.map((t): Point => [t, drift(z, t)]),
	})),
};

const zs = Array.from({ length: 241 }, (_, i) => -6 + i / 20);
const densityAt = (t: number) =>
	zs.map((z) => driftDensity(z, t)).filter(([x]) => Math.abs(x) <= 3);
export const driftPlot: PlotSpec = {
	x: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "x" },
	y: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "density" },
	series: [
		{ name: "t = 0", tone: "muted", points: densityAt(0) },
		{ name: "t = 0.25", tone: 1, points: densityAt(0.25) },
		{ name: "t = 0.5", tone: 2, points: densityAt(0.5) },
	],
};
