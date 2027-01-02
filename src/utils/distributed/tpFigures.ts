// Data for two figures of the tensor-parallelism post: where the rows of a stacked gate + up
// weight end up under different cuts (LayoutPanels), and a model of one decode step's time
// against the TP group size (DataPlot).

import type { PlotSpec } from "../charts/dataPlot";
import type { LayoutPanel } from "../cute/layoutPanels";

// ---- Cutting a stacked [gate; up] weight, 4 features each.

const FEATURES = 4;
const HUES: Record<string, number> = {
	"rank 0": 25,
	"rank 1": 250,
	"rank 2": 145,
	"rank 3": 85,
};
const stacked = ["gate", "up"].flatMap((m) =>
	Array.from({ length: FEATURES }, (_, j) => `${m} ${j}`),
);

/** One column per output feature, in the order given, coloured by the rank that `owner` names. */
function cutPanel(
	tab: string,
	caption: string,
	note: string,
	order: string[],
	owner: (position: number) => number,
): LayoutPanel {
	const ranks = order.map((_, i) => `rank ${owner(i)}`);
	return {
		tab,
		caption,
		note,
		rowHeads: [""],
		colHeads: order.map((_, i) => String(i)),
		cells: [order],
		subs: [ranks],
		groups: [ranks],
		groupHues: HUES,
		tips: [order.map((f, i) => `position ${i}: ${f}, held by ${ranks[i]}`)],
	};
}

/** What two ranks store when each matrix is cut on its own, written one rank after the other. */
export const rankByRank = [0, 1].flatMap((r) =>
	stacked.filter(
		(f) => Math.floor(Number(f.split(" ")[1]) / (FEATURES / 2)) === r,
	),
);

export const stackedCuts: LayoutPanel[] = [
	cutPanel(
		"Cut each matrix",
		"stacked weight on 2 ranks, each matrix cut in two",
		"Right: each rank holds gate j and up j for the same features j.",
		stacked,
		(i) => Math.floor((i % FEATURES) / (FEATURES / 2)),
	),
	cutPanel(
		"Cut the stack",
		"stacked weight on 2 ranks, the stack cut in two",
		"Wrong: rank 0 holds every gate and no up, rank 1 the reverse.",
		stacked,
		(i) => Math.floor(i / FEATURES),
	),
	cutPanel(
		"Join, then cut in 4",
		"the two correct shards joined end to end, then cut for 4 ranks",
		"Wrong again: rank 0 gets two gates, rank 1 two ups.",
		rankByRank,
		(i) => Math.floor(i / 2),
	),
];

// ---- One decode step against the TP size.

/** Llama 3 70B in bf16 on H100s. Alpha is the same assumption as in the collectives post. */
export const DECODE = {
	weightBytes: 2 * 70_553_706_496,
	allReduces: 2 * 80,
	hidden: 8192,
	hbm: 3.35e12,
	link: 450e9,
	alpha: 10e-6,
};

/** Milliseconds of one decode step for `batch` sequences, KV-cache reads left out. */
export function decodeStep(n: number, batch = 1) {
	const { weightBytes, allReduces, hidden, hbm, link, alpha } = DECODE;
	const message = batch * hidden * 2;
	const read = weightBytes / n / hbm;
	const ring =
		allReduces * (2 * (n - 1) * alpha + (2 * (n - 1) * message) / n / link);
	const oneShot = allReduces * (alpha + ((n - 1) * message) / link);
	return {
		read: 1e3 * read,
		ring: 1e3 * (read + ring),
		oneShot: 1e3 * (read + oneShot),
	};
}

const sizes = [2, 3, 4, 5, 6, 7, 8];
const curve = (key: "read" | "ring" | "oneShot"): [number, number][] =>
	sizes.map((n) => [n, Number(decodeStep(n)[key].toFixed(2))]);

export const decodeStepPlot: PlotSpec = {
	x: { min: 2, max: 8, ticks: sizes, label: "TP size N" },
	y: {
		min: 0,
		max: 30,
		ticks: [0, 10, 20, 30],
		label: "one decode step, ms",
	},
	series: [
		{ name: "with ring all-reduces", points: curve("ring"), dots: true },
		{ name: "with one-step all-reduces", points: curve("oneShot"), dots: true },
		{
			name: "reading the weights only",
			points: curve("read"),
			tone: "muted",
			dashed: true,
		},
	],
};
