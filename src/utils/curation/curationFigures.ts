// Data for the figures of the pre-training data post: the curation pipeline as boxes and arrows,
// and the two curves (the LSH candidate curve and the effective size of repeated data).
// The curve functions are self-contained, so LineChart can re-sample them in the browser if needed.
// Usage in .mdx:
//   import { pipelineNodes, pipelineEdges, lshSeries, lshX } from "../../utils/curation/curationFigures";

import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { candidateProbability, effectivePerUnique } from "./minhash";

export const pipelineNodes: BoxNode[] = [
	{
		id: "raw",
		label: "Raw crawl",
		sub: "WARC and WET files",
		col: 0,
		row: 0,
		group: 0,
		note: "Common Crawl publishes a new snapshot about once a month, as raw HTML (WARC) and as plain text that it extracted itself (WET). Every later stage is a choice that can be measured.",
	},
	{
		id: "extract",
		label: "Text extraction",
		sub: "HTML to text",
		col: 1,
		row: 0,
		group: 0,
		note: "Extraction decides what the model reads: menus, cookie notices and code stay unless a tool removes them. FineWeb trains a small model on the text of each extractor to compare them.",
	},
	{
		id: "lang",
		label: "Language ID",
		sub: "keep English",
		col: 2,
		row: 0,
		group: 0,
		note: "A fast classifier keeps the English pages. Nemotron-CC uses pycld2 and fastText for this step, with a probability threshold of 0.3 on fastText.",
	},
	{
		id: "heur",
		label: "Heuristic rules",
		sub: "line and page tests",
		col: 3,
		row: 0,
		group: 0,
		note: "Cheap rules on each line and page: a terminal-punctuation test, a minimum sentence count and a bad-word list, as in C4. They cost almost nothing per document.",
	},
	{
		id: "exact",
		label: "Exact dedup",
		sub: "50-token spans",
		col: 3,
		row: 1,
		group: 1,
		note: "Find spans that repeat verbatim, using a suffix array. Lee et al. use spans of 50 BPE tokens.",
	},
	{
		id: "fuzzy",
		label: "Fuzzy dedup",
		sub: "MinHash and bands",
		col: 2,
		row: 1,
		group: 1,
		note: "Group documents that are nearly the same, with MinHash signatures and banding. FineWeb keeps one randomly chosen document per cluster.",
	},
	{
		id: "clf",
		label: "Quality classifier",
		sub: "learned score",
		col: 1,
		row: 1,
		group: 3,
		note: "A model scores every document, so it runs on GPUs or on many CPU cores. FineWeb-Edu learns its score from Llama-3-70B labels. Nemotron-CC ensembles three classifiers.",
	},
	{
		id: "mix",
		label: "Decontaminate and mix",
		sub: "domains and weights",
		col: 0,
		row: 1,
		group: 4,
		note: "Remove overlap with evaluation sets, then choose how often each source is sampled. The mixture sets how many epochs each source gets in a run.",
	},
];

export const pipelineEdges: BoxEdge[] = [
	{ from: "raw", to: "extract" },
	{ from: "extract", to: "lang" },
	{ from: "lang", to: "heur" },
	{ from: "heur", to: "exact" },
	{ from: "exact", to: "fuzzy" },
	{ from: "fuzzy", to: "clf" },
	{ from: "clf", to: "mix" },
];

/** Sample points of the S-curves: Jaccard index s from 0 to 1. */
export const lshX = (): number[] =>
	Array.from({ length: 101 }, (_, i) => i / 100);

/** The FineWeb setting: 14 bands of 8 hashes. */
export const fineWebCandidate = (s: number) => candidateProbability(s, 8, 14);

/** The setting of Lee et al.: 450 bands of 20 hashes. */
export const leeCandidate = (s: number) => candidateProbability(s, 20, 450);

/** Epochs from 1 to 40 for the effective-data plot. */
export const epochX = (): number[] =>
	Array.from({ length: 40 }, (_, i) => i + 1);

/** Muennighoff et al.: D'/U with R* = 15.4 (plotted as a function of epochs). */
export const effectiveCurve = (e: number) => effectivePerUnique(e);

/** Without decay every epoch is worth a full unique epoch. */
export const noDecayCurve = (e: number) => e;
