// Six ways to cut one training step over four GPUs, for CutMap.astro: who works on which tokens
// (4 sequences × 4 blocks of tokens) and who stores which weights (4 layers × 8 slices, four of
// attention and four of the MLP or its experts). An owner of null means every GPU has it.

export type Cut = "dp" | "fsdp" | "tp" | "pp" | "ep" | "cp";

export interface CutInfo {
	name: string;
	note: string;
	token: (sequence: number, block: number) => number | null;
	weight: (layer: number, slice: number) => number | null;
}

export const SLICES = 8;
const inMlp = (slice: number) => slice >= SLICES / 2;

export const CUTS: Record<Cut, CutInfo> = {
	dp: {
		name: "Data (DP)",
		note: "Each GPU takes one sequence and keeps a full copy of the weights. They add up gradients once per step.",
		token: (q) => q,
		weight: () => null,
	},
	fsdp: {
		name: "State (FSDP)",
		note: "The work is split as in DP. Between uses, each GPU stores a quarter of every weight; a layer is gathered whole just before it runs.",
		token: (q) => q,
		weight: (_, slice) => slice % 4,
	},
	tp: {
		name: "Width (TP)",
		note: "Each GPU stores a slice of every matrix and runs that slice for every token. They add up partial results in every layer.",
		token: () => null,
		weight: (_, slice) => slice % 4,
	},
	pp: {
		name: "Depth (PP)",
		note: "Each GPU stores whole layers. Every token passes through all four GPUs in turn.",
		token: () => null,
		weight: (layer) => layer,
	},
	ep: {
		name: "Experts (EP)",
		note: "Each GPU stores a quarter of the experts, and a copy of everything else. Tokens travel to their experts and back in every layer.",
		token: (q) => q,
		weight: (_, slice) => (inMlp(slice) ? slice % 4 : null),
	},
	cp: {
		name: "Sequence (CP)",
		note: "Each GPU takes a block of every sequence and keeps a full copy of the weights. They exchange keys and values in every attention layer.",
		token: (_, block) => block,
		weight: () => null,
	},
};

const CELL = 24;
const GAP = 3;
const LEFT = 56;
const TOP = 34;

function cell(x: number, y: number, owner: number | null): string {
	const cls = owner === null ? "all" : `g${owner}`;
	const text =
		owner === null
			? ""
			: `<text x="${x + CELL / 2}" y="${y + CELL / 2 + 4}">${owner}</text>`;
	return `<g class="cm-cell ${cls}"><rect x="${x}" y="${y}" width="${CELL}" height="${CELL}" rx="3"/>${text}</g>`;
}

export const SIZE = {
	tokens: { w: LEFT + 4 * (CELL + GAP), h: TOP + 4 * (CELL + GAP) },
	weights: { w: LEFT + SLICES * (CELL + GAP) + 10, h: TOP + 4 * (CELL + GAP) },
};

const row = (i: number) => TOP + i * (CELL + GAP);
const label = (x: number, y: number, s: string, cls = "cm-label") =>
	`<text class="${cls}" x="${x}" y="${y}">${s}</text>`;

export function drawTokens(cut: Cut): string {
	let s = label(
		LEFT + 2 * (CELL + GAP),
		24,
		"blocks of tokens",
		"cm-label mid",
	);
	for (let q = 0; q < 4; q++) {
		s += label(0, row(q) + 16, `seq. ${q}`);
		for (let b = 0; b < 4; b++)
			s += cell(LEFT + b * (CELL + GAP), row(q), CUTS[cut].token(q, b));
	}
	return s;
}

export function drawWeights(cut: Cut): string {
	const x = (slice: number) =>
		LEFT + slice * (CELL + GAP) + (inMlp(slice) ? 10 : 0);
	let s = label(x(2), 24, "attention", "cm-label mid");
	s += label(x(6), 24, cut === "ep" ? "4 experts" : "MLP", "cm-label mid");
	for (let l = 0; l < 4; l++) {
		s += label(0, row(l) + 16, `layer ${l}`);
		for (let i = 0; i < SLICES; i++)
			s += cell(x(i), row(l), CUTS[cut].weight(l, i));
	}
	return s;
}
