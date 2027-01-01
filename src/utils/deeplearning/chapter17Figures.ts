// Figure data of the Ch. 17 post (generative adversarial networks): box diagrams of a GAN and a
// CycleGAN, the generator's slope against distance, the chase of the smallest GAN, and recorded
// samples of generators trained on a ring.
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { chase, slopes } from "./chapter17";
import { penaltyRing, plainRing } from "./chapter17Data";
import type { RegionPanel } from "./regionPlot";

export const ganNodes: BoxNode[] = [
	{
		id: "z",
		label: "z ~ N(0, I)",
		sub: "random numbers",
		col: 0,
		row: 0,
		group: 4,
		note: "All the chance is in here. Every new draw gives a new fake.",
	},
	{
		id: "g",
		label: "Generator g(z)",
		sub: "neural network",
		col: 1,
		row: 0,
		group: 1,
		note: "Turns random numbers into a fake data point. It never sees a real one. All it learns from is the slope that comes back through the discriminator.",
	},
	{
		id: "fake",
		label: "Fake x",
		sub: "label t = 0",
		col: 2,
		row: 0,
		group: 2,
		note: "The output of the generator. Running z through g is easy, but there is no formula for the density of x.",
	},
	{
		id: "real",
		label: "Real x",
		sub: "label t = 1",
		col: 2,
		row: 1,
		group: 0,
		note: "A point from the training data. As many real as fake points are used in each step.",
	},
	{
		id: "d",
		label: "Discriminator D(x)",
		sub: "neural network",
		col: 3,
		row: 0,
		group: 1,
		note: "An ordinary classifier with two classes. It returns the probability that x is real. After training, it is thrown away.",
	},
	{
		id: "e",
		label: "Error",
		sub: "cross-entropy",
		col: 4,
		row: 0,
		group: 3,
		note: "The discriminator changes its weights to make this error small. The generator changes its own weights to make it large.",
	},
];

export const ganEdges: BoxEdge[] = [
	{ from: "z", to: "g" },
	{ from: "g", to: "fake" },
	{ from: "fake", to: "d" },
	{ from: "real", to: "d" },
	{ from: "d", to: "e" },
];

export const cycleNodes: BoxNode[] = [
	{
		id: "x",
		label: "Photo x",
		sub: "real",
		col: 0,
		row: 0,
		group: 0,
		note: "A real photo. We do not have a painting of the same place.",
	},
	{
		id: "g",
		label: "Generator G",
		sub: "photo → painting",
		col: 1,
		row: 0,
		group: 1,
		note: "The first generator. Its input is a photo instead of random numbers.",
	},
	{
		id: "y",
		label: "G(x)",
		sub: "fake painting",
		col: 2,
		row: 0,
		group: 2,
		note: "It must look like a painting, and it must still contain enough to rebuild the photo.",
	},
	{
		id: "dy",
		label: "Discriminator",
		sub: "a real painting?",
		col: 2,
		row: 1,
		group: 1,
		note: "Compares fake paintings with real ones, as in any GAN. A second discriminator does the same for photos.",
	},
	{
		id: "f",
		label: "Generator F",
		sub: "painting → photo",
		col: 3,
		row: 0,
		group: 1,
		note: "The second generator, for the way back. It is also trained in the other direction, from real paintings to photos and back.",
	},
	{
		id: "back",
		label: "F(G(x))",
		sub: "rebuilt photo",
		col: 4,
		row: 0,
		group: 2,
		note: "The cycle error is the average difference between this and x, pixel by pixel.",
	},
];

export const cycleEdges: BoxEdge[] = [
	{ from: "x", to: "g" },
	{ from: "g", to: "y" },
	{ from: "y", to: "dy" },
	{ from: "y", to: "f" },
	{ from: "f", to: "back" },
];

const distances = Array.from({ length: 24 }, (_, i) => (i + 1) / 6);
const size = (loss: "original" | "swapped"): [number, number][] =>
	distances.map((m) => [m, Math.abs(slopes("one", m, 0.5, loss)[0])]);

export const slopePlot: PlotSpec = {
	x: {
		min: 0,
		max: 4,
		ticks: [0, 1, 2, 3, 4],
		label: "distance between generator and data",
		short: "distance",
	},
	y: {
		min: 0.0003,
		max: 30,
		log: true,
		ticks: [0.001, 0.01, 0.1, 1, 10],
		label: "size of the slope for m",
	},
	series: [
		{ name: "original loss", tone: 1, points: size("original") },
		{ name: "swapped loss", tone: 2, points: size("swapped") },
	],
};

export const chasePlot: PlotSpec = {
	height: 400,
	x: {
		min: -2,
		max: 2,
		ticks: [-2, -1, 0, 1, 2],
		label: "θ, place of the fake point",
	},
	y: {
		min: -2,
		max: 2,
		ticks: [-2, -1, 0, 1, 2],
		label: "ψ, slope of the discriminator",
	},
	series: [
		{ name: "no penalty", tone: 2, points: chase(0, 500) },
		{ name: "with gradient penalty", tone: 1, points: chase(0.5, 500) },
		{
			name: "start",
			tone: "muted",
			line: false,
			dots: true,
			points: [[1, 0]],
		},
	],
};

const centres = Array.from({ length: 8 }, (_, i): [number, number] => [
	2 * Math.cos((i * Math.PI) / 4),
	2 * Math.sin((i * Math.PI) / 4),
]);
const panels = (runs: typeof plainRing, k: 0 | 1): RegionPanel[] =>
	([500, 2000, 8000] as const).map((t) => ({
		title: `${t.toLocaleString("en-US")} steps`,
		x: [-3, 3],
		y: [-3, 3],
		points: runs[t].map(([x, y]) => ({ x, y, k })),
		crosses: centres,
	}));
export const plainPanels = panels(plainRing, 1);
export const penaltyPanels = panels(penaltyRing, 0);
