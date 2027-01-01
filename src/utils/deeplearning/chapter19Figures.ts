// Figure data of the Ch. 19 post (autoencoders): the network as a box diagram, a line and a trained
// curve through an arc, the arrows of a denoising network, and a digit as a sum of sparse features.
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import {
	arcDecoded,
	arcDirection,
	arcMean,
	arcPoints,
	arrows,
	parts,
} from "./chapter19Data";
import type { RegionPanel } from "./regionPlot";

export const aeNodes: BoxNode[] = [
	{
		id: "x",
		label: "x",
		sub: "input",
		col: 0,
		row: 0,
		group: 0,
		note: "A data point, for example the 64 pixels of a small picture. No label is needed.",
	},
	{
		id: "enc",
		label: "Encoder",
		sub: "network 1",
		col: 1,
		row: 0,
		group: 1,
		note: "Turns the input into a code. It must decide what is worth keeping.",
	},
	{
		id: "z",
		label: "z",
		sub: "code",
		col: 2,
		row: 0,
		group: 2,
		note: "The code: everything that the decoder will ever learn about this input. Here the constraint is applied: few numbers, or few numbers that are not zero.",
	},
	{
		id: "dec",
		label: "Decoder",
		sub: "network 2",
		col: 3,
		row: 0,
		group: 1,
		note: "Rebuilds the input from the code alone.",
	},
	{
		id: "r",
		label: "r(x)",
		sub: "reconstruction",
		col: 4,
		row: 0,
		group: 0,
		note: "Has as many numbers as the input. Training makes the squared distance between x and r(x) small, and changes both networks at once.",
	},
];

export const aeEdges: BoxEdge[] = [
	{ from: "x", to: "enc" },
	{ from: "enc", to: "z" },
	{ from: "z", to: "dec" },
	{ from: "dec", to: "r" },
];

const along = (t: number): [number, number] => [
	arcMean[0] + t * arcDirection[0],
	arcMean[1] + t * arcDirection[1],
];
export const arcPlot: PlotSpec = {
	height: 380,
	x: { min: -1.6, max: 1.6, ticks: [-1, 0, 1], label: "x₁" },
	y: { min: -1.1, max: 1.3, ticks: [-1, 0, 1], label: "x₂" },
	series: [
		{
			name: "test data",
			tone: "muted",
			points: arcPoints,
			line: false,
			dots: true,
		},
		{ name: "linear (PCA)", tone: 1, points: [along(-1.2), along(1.2)] },
		{ name: "deep autoencoder", tone: 2, points: arcDecoded },
	],
};

const arc: [number, number][] = Array.from({ length: 91 }, (_, i) => {
	const a = -Math.PI / 4 + (i * Math.PI) / 60;
	return [Math.cos(a), Math.sin(a)];
});
export const arrowPanels: RegionPanel[] = [
	{
		title: "From a noisy point to the network's answer",
		x: [-2, 2],
		y: [-1.7, 2],
		segments: [
			...arrows.map(([a, b, c, d]) => ({
				from: [a, b] as [number, number],
				to: [c, d] as [number, number],
			})),
		],
		points: [
			...arrows.map(([, , x, y]) => ({ x, y, k: 1 as const })),
			...arc.map(([x, y]) => ({ x, y, k: 0 as const })),
		],
	},
];

const names = [
	"picture",
	"start",
	"feature 1",
	"feature 2",
	"feature 3",
	"feature 4",
	"feature 5",
	"all 16",
];
export const partPanels = parts.map((rows, i) => ({
	rows,
	label: names[i],
	note: names[i],
	cell: 14,
}));
