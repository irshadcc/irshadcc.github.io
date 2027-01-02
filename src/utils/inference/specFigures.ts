// Figure data for the speculative decoding post: the acceptance chart of AcceptanceLab, the
// speed-up curves of SpeculationLab, the draft tree with its attention mask (AlgoSteps), and the
// measured throughput gains from the EAGLE-3 paper.
import type { AlgoFigure, Cell, GraphNode } from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import {
	type SpecSetup,
	VOCAB,
	bestK,
	draftTree,
	matchRate,
	overlap,
	roundTime,
	softmax,
	treeTokens,
} from "./speculative";

// --- AcceptanceLab ----------------------------------------------------------------------------

export const SKY_WORDS = ["blue", "clear", "grey", "dark", "full", "open"];
/** Made-up logits for the word after "The sky is". */
export const SKY_TARGET = [2.2, 1.5, 1.2, 0.4, -0.2, -0.8];
export const SKY_DRAFTS = [
	{ name: "Same favourite word", logits: [1.9, 0.7, 1.4, 0.9, -0.3, 0.1] },
	{ name: "Different favourite", logits: [1.3, 0.7, 2.0, 0.9, -0.3, 0.1] },
];

export function skyRates(which: number, T: number) {
	const p = softmax(SKY_TARGET, T);
	const q = softmax(SKY_DRAFTS[which].logits, T);
	const fav = SKY_DRAFTS[which].logits.indexOf(
		Math.max(...SKY_DRAFTS[which].logits),
	);
	return {
		p,
		q,
		fav,
		ratio: overlap(p, q),
		match: matchRate(p, q),
		favourite: p[fav],
	};
}

/** Paired bars per word, with the overlap of each pair filled solid. */
export function drawSky(which: number, T: number, W: number): string {
	const { p, q } = skyRates(which, T);
	const H = 200;
	const base = H - 24;
	const top = 12;
	const left = 34;
	const slot = (W - left - 4) / p.length;
	const bw = Math.min(54, slot * 0.72);
	const y = (v: number) => base - v * (base - top);
	const f = (v: number) => v.toFixed(1);
	const out: string[] = [];
	for (const t of [0, 0.25, 0.5, 0.75, 1])
		out.push(
			`<line class="smp-grid" x1="${left}" x2="${W}" y1="${f(y(t))}" y2="${f(y(t))}"/><text class="smp-tick" x="${left - 5}" y="${f(y(t) + 3.5)}" text-anchor="end">${t * 100}%</text>`,
		);
	p.forEach((v, i) => {
		const x = left + slot * i + (slot - bw) / 2;
		const lo = Math.min(v, q[i]);
		const hi = Math.max(v, q[i]);
		const who = v > q[i] ? "al-miss" : "al-over";
		out.push(
			`<rect class="al-both" x="${f(x)}" y="${f(y(lo))}" width="${f(bw)}" height="${f(base - y(lo))}"/>`,
			`<rect class="${who}" x="${f(x)}" y="${f(y(hi))}" width="${f(bw)}" height="${f(y(lo) - y(hi))}"/>`,
			`<text class="smp-text" x="${f(x + bw / 2)}" y="${base + 15}" text-anchor="middle">${SKY_WORDS[i]}</text>`,
		);
	});
	return out.join("");
}

// --- SpeculationLab ---------------------------------------------------------------------------

export const LAB_MAX_K = 12;

export function labPlot(s: SpecSetup, k: number): PlotSpec {
	const curve = (x: SpecSetup): [number, number][] =>
		Array.from({ length: LAB_MAX_K + 1 }, (_, i) => [i, roundTime(x, i).gain]);
	const here = curve(s);
	const alone = curve({ ...s, batch: 1 });
	const top = Math.max(
		3,
		Math.ceil(Math.max(...[...here, ...alone].map((p) => p[1]))),
	);
	const step = top > 6 ? 2 : 1;
	return {
		x: {
			min: 0,
			max: LAB_MAX_K,
			ticks: [0, 2, 4, 6, 8, 10, 12],
			label: "drafts per round, k",
		},
		y: {
			min: 0,
			max: top,
			ticks: Array.from(
				{ length: Math.floor(top / step) + 1 },
				(_, i) => i * step,
			),
			format: "times",
			label: "speed-up",
		},
		series: [
			{ name: "one sequence", points: alone, tone: "muted", dashed: true },
			{ name: "this batch", points: here, tone: 1, dots: true },
		],
		refs: [{ y: 1, text: "no drafts" }, { x: k }],
		height: 250,
	};
}

export const labBest = (s: SpecSetup) =>
	bestK((k) => roundTime(s, k).gain, LAB_MAX_K);

// --- Measured ---------------------------------------------------------------------------------

/** Table 3 of arXiv 2503.01840: throughput relative to no speculation, SGLang v0.4.4, one H100. */
const BATCHES = [2, 4, 8, 16, 24, 32, 48, 56, 64];
const gains = (v: number[]): [number, number][] =>
	BATCHES.map((b, i) => [b, v[i]]);
export const measuredGain: PlotSpec = {
	x: {
		min: 2,
		max: 64,
		log: true,
		ticks: [2, 4, 8, 16, 32, 64],
		label: "batch size",
	},
	y: {
		min: 0.5,
		max: 2,
		ticks: [0.5, 1, 1.5, 2],
		format: "times",
		label: "throughput",
	},
	series: [
		{
			name: "EAGLE-3",
			points: gains([1.81, 1.82, 1.62, 1.48, 1.39, 1.32, 1.38, 1.34, 1.38]),
			dots: true,
		},
		{
			name: "EAGLE",
			points: gains([1.4, 1.38, 1.23, 1.02, 0.93, 0.94, 0.88, 0.99, 0.99]),
			dots: true,
		},
	],
	refs: [{ y: 1, text: "no speculation" }],
	height: 260,
};

// --- Draft tree -------------------------------------------------------------------------------

/** Grow a tree of n drafts after "the", then show the attention mask that checks it in one pass. */
export function treeFigure(n = 6): AlgoFigure {
	const nodes = draftTree(0, n);
	const pos = new Map<number, { x: number; y: number }>();
	const roots = nodes.filter((v) => v.parent < 0);
	// Leaves get rows in depth-first order, parents sit on the row of their first child.
	let row = 0;
	const place = (id: number): number => {
		const kids = nodes.filter((v) => v.parent === id);
		const ys = kids.map((v) => place(v.id));
		const y = ys.length ? ys[0] : 30 + 58 * row++;
		pos.set(id, { x: 130 + 105 * (nodes[id].depth - 1), y });
		return y;
	};
	for (const v of roots) place(v.id);
	const w = 130 + 105 * (Math.max(...nodes.map((v) => v.depth)) - 1) + 55;
	const h = 58 * row + 14;
	const pc = (v: number) => `${(100 * v).toFixed(1)}%`;
	const graph = (upTo: number, sub: "guess" | "real") => ({
		kind: "graph" as const,
		w,
		h,
		nodes: [
			{ id: "r", x: 34, y: 30, t: "the", w: 52, tone: "dim" as const },
			...nodes.slice(0, upTo).map(
				(v): GraphNode => ({
					id: String(v.id),
					...(pos.get(v.id) as { x: number; y: number }),
					t: `${v.id + 1} ${VOCAB[v.word]}`,
					sub: pc(v[sub]),
					w: 60,
					tone: sub === "guess" && v.id === upTo - 1 ? "hot" : "",
				}),
			),
		],
		edges: nodes.slice(0, upTo).map((v) => ({
			a: v.parent < 0 ? "r" : String(v.parent),
			b: String(v.id),
			directed: true,
		})),
	});
	const sees = (a: number, b: number): boolean =>
		a === b || (nodes[a].parent >= 0 && sees(nodes[a].parent, b));
	const heads = ["the", ...nodes.map((v) => `${v.id + 1} ${VOCAB[v.word]}`)];
	const mask: Cell[][] = heads.map((_, i) =>
		heads.map((_, j) => {
			const on = j === 0 || (i > 0 && j > 0 && sees(i - 1, j - 1));
			return { t: on ? "●" : "", tone: on ? "accent" : "dim" };
		}),
	);
	const sumGuess = nodes.reduce((a, v) => a + v.real, 0);
	const parts = nodes.map((v) => Number(v.real.toFixed(4))).join(" + ");
	return {
		title: `${n} drafts as a tree`,
		steps: [
			{
				label: "2 drafts",
				note: `Under each word: the product of the draft model’s probabilities along the path, its guess that the word will be kept. “cat” is the best first word at ${pc(nodes[0].guess)}. Continuing it with “sat” (${pc(nodes[1].guess)}) looks better than a second first word (${pc(nodes[2].guess)}).`,
				panels: [graph(2, "guess")],
			},
			{
				label: "3 drafts",
				note: `Now the best place for a draft is beside “cat”: “dog”, at ${pc(nodes[2].guess)}. If the target picks “dog”, the round no longer ends there.`,
				panels: [graph(3, "guess")],
			},
			{
				label: `${n} drafts`,
				note: "Always add the word with the highest guess, until the budget is used up. Likely paths grow deep, unlikely ones stay short.",
				panels: [graph(n, "guess")],
			},
			{
				label: "Mask",
				note: "One pass checks the whole tree. A dot means that the row’s word may attend to the column’s word: itself and its ancestors, plus all earlier text (not drawn). “dog” must not see “cat”, because they are two versions of the same position.",
				panels: [
					{
						kind: "grid",
						colHeads: heads,
						rowHeads: heads,
						cells: mask,
						cellW: 44,
					},
				],
			},
			{
				label: "Result",
				note: `The same tree with the target’s probabilities. Words per round: 1 + ${parts} = ${(1 + sumGuess).toFixed(2)}. The same number of drafts in a single chain gives ${treeTokens(draftTree(0, n, 1)).toFixed(2)}.`,
				panels: [graph(n, "real")],
			},
		],
	};
}
