// Maths and figure data for the pre-training loop post: the checkpoint-interval model, tokens per
// day from MFU and goodput, and sequence packing against padding. Pure functions, so the post's
// numbers can be checked with a script (node --experimental-strip-types).
//
// Usage in .mdx:
//   import { checkpointOverhead, packingPanels } from "../../utils/training/pretrainingLoop";
//   <LayoutPanels panels={packingPanels(docs, 6)} label="Choose a packing" />

import type { LayoutPanel } from "../cute/layoutPanels";

/**
 * Fraction of wall-clock time lost to checkpointing and recovery, to first order.
 * A checkpoint of `delta` minutes is written every `interval` minutes of training, so the writes
 * take delta / interval. Failures arrive every `tau` minutes on average and each one loses half an
 * interval of work on average, so they take interval / (2 tau).
 */
export function checkpointOverhead(
	interval: number,
	delta: number,
	tau: number,
): number {
	return delta / interval + interval / (2 * tau);
}

/** Interval that minimises checkpointOverhead: sqrt(2 delta tau). */
export function optimalInterval(delta: number, tau: number): number {
	return Math.sqrt(2 * delta * tau);
}

/** Overhead at the optimal interval: sqrt(2 delta / tau). */
export function optimalOverhead(delta: number, tau: number): number {
	return Math.sqrt((2 * delta) / tau);
}

/**
 * Tokens per day of a cluster: GPUs × achieved FLOP/s per GPU / (6 N) × 86,400 s × goodput.
 * `achieved` is FLOP/s per GPU (the model FLOPs actually done per second), `params` is N.
 */
export function tokensPerDay(
	gpus: number,
	achieved: number,
	params: number,
	goodput: number,
): number {
	return ((gpus * achieved) / (6 * params)) * 86_400 * goodput;
}

/** Utilisation of a peak: achieved / peak (MFU when the achieved FLOP/s are model FLOPs). */
export function mfu(achieved: number, peak: number): number {
	return achieved / peak;
}

/** Document separator token used in the packing figure. */
export const EOS = "|";
/** Cell text for a padding slot. */
export const PAD = "—";

/**
 * Lay documents out in rows of `length` tokens two ways. Each document ends with one EOS token.
 * `padded`: one document per row, the rest of the row is padding.
 * `packed`: the documents are concatenated and cut into rows of `length` tokens (a document can
 * continue into the next row). Rows are labelled by document; padding is null.
 */
export function packRows(
	docs: { name: string; tokens: number }[],
	length: number,
): {
	padded: (string | null)[][];
	packed: (string | null)[][];
	groups: { padded: (string | null)[][]; packed: (string | null)[][] };
} {
	const stream: { name: string; eos: boolean }[] = [];
	for (const d of docs) {
		for (let i = 0; i < d.tokens; i++)
			stream.push({ name: d.name, eos: i === d.tokens - 1 });
	}
	const cellOf = (t: { name: string; eos: boolean }) => (t.eos ? EOS : t.name);
	const packed: (string | null)[][] = [];
	const packedGroups: (string | null)[][] = [];
	for (let s = 0; s < stream.length; s += length) {
		const row: (string | null)[] = [];
		const grp: (string | null)[] = [];
		for (let j = 0; j < length; j++) {
			const t = stream[s + j];
			row.push(t ? cellOf(t) : null);
			grp.push(t ? t.name : null);
		}
		packed.push(row);
		packedGroups.push(grp);
	}
	const padded: (string | null)[][] = [];
	const paddedGroups: (string | null)[][] = [];
	for (const d of docs) {
		const row: (string | null)[] = [];
		const grp: (string | null)[] = [];
		for (let j = 0; j < length; j++) {
			if (j < d.tokens) {
				row.push(j === d.tokens - 1 ? EOS : d.name);
				grp.push(d.name);
			} else {
				row.push(null);
				grp.push(null);
			}
		}
		padded.push(row);
		paddedGroups.push(grp);
	}
	return {
		padded,
		packed,
		groups: { padded: paddedGroups, packed: packedGroups },
	};
}

/** Share of slots that hold padding in a set of rows. */
export function paddingShare(rows: (string | null)[][]): number {
	const slots = rows.reduce((n, r) => n + r.length, 0);
	const pad = rows.reduce((n, r) => n + r.filter((c) => c === null).length, 0);
	return pad / slots;
}

/** Two tabs for LayoutPanels: one document per row with padding, and packed rows. */
export function packingPanels(
	docs: { name: string; tokens: number }[],
	length: number,
): LayoutPanel[] {
	const { padded, packed, groups } = packRows(docs, length);
	const heads = (n: number) =>
		Array.from({ length: n }, (_, i) => `seq ${i + 1}`);
	const cols = Array.from({ length }, (_, j) => `${j + 1}`);
	const fill = (rows: (string | null)[][]) =>
		rows.map((r) => r.map((c) => (c === null ? PAD : c)));
	const total = (rows: (string | null)[][]) =>
		rows.reduce((n, r) => n + r.filter((c) => c !== null).length, 0);
	const tokensIn = total(packed);
	return [
		{
			tab: "Padding",
			caption: `one document per row, length ${length}`,
			rowHeads: heads(padded.length),
			colHeads: cols,
			cells: fill(padded),
			groups: groups.padded,
			note: `${(paddingShare(padded) * 100).toFixed(0)}% of slots are padding (${tokensIn} real tokens).`,
		},
		{
			tab: "Packing",
			caption: `documents concatenated, cut into rows of ${length}`,
			rowHeads: heads(packed.length),
			colHeads: cols,
			cells: fill(packed),
			groups: groups.packed,
			note: `${(paddingShare(packed) * 100).toFixed(0)}% of slots are padding (${tokensIn} real tokens).`,
		},
	];
}

/** Triage of a loss or gradient-norm spike, for BoxDiagram. Boxes are clickable for their note. */
export const triageNodes = [
	{
		id: "spike",
		label: "Spike",
		sub: "loss or gradient norm",
		col: 0,
		row: 1,
		group: 0,
		note: "Log the loss, the gradient norm and the auxiliary losses at every step, so the spike has a start time. Read the batches around that step before changing anything.",
	},
	{
		id: "trend",
		label: "Back on trend?",
		sub: "loss and gradient norm",
		col: 1,
		row: 1,
		group: 1,
		note: "Does the loss return to its old curve, and the gradient norm to its baseline? That separates a one-off data spike from a divergence.",
	},
	{
		id: "data",
		label: "Data spike",
		sub: "isolated, tied to a batch",
		col: 2,
		row: 0,
		group: 2,
		note: "Look at the source and the repeated n-grams in the batch. Filter the documents or skip those batches, and keep training.",
	},
	{
		id: "div",
		label: "Divergence",
		sub: "loss keeps rising",
		col: 2,
		row: 2,
		group: 3,
		note: "Ask what changed: learning rate, numerics, code, or the cluster. Nemotron 3 Ultra found a precision change in an output-layer reduction (see below).",
	},
	{
		id: "fix",
		label: "Undo and roll back",
		sub: "to a checkpoint before the spike",
		col: 3,
		row: 2,
		group: 4,
		note: "Undo the change that started the divergence, then resume from a checkpoint from before it. If spikes keep coming back, change the recipe, for example with QK-norm.",
	},
];

export const triageEdges = [
	{ from: "spike", to: "trend" },
	{ from: "trend", to: "data", label: "yes" },
	{ from: "trend", to: "div", label: "no" },
	{ from: "div", to: "fix" },
];

/** The packing example of the post: four documents (tokens including their separator), rows of 6. */
export const packingExample = [
	{ name: "A", tokens: 4 },
	{ name: "B", tokens: 6 },
	{ name: "C", tokens: 3 },
	{ name: "D", tokens: 5 },
];
