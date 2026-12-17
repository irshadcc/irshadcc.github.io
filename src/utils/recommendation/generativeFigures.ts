// Figure data for the generative-retrieval post: the 12-item toy catalogue whose 2-D "content
// embeddings" are quantized by ResidualQuantSteps, and the BoxDiagram nodes for the pipeline,
// preprocessing and trie figures. Every number in the post's worked examples was computed from
// these values (and checked with an independent NumPy implementation).

import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Vec } from "./residualQuant";

export interface ToyItem {
	name: string;
	/** Product category (0 makeup, 1 hair, 2 sports); the quantizer never sees it. */
	cat: 0 | 1 | 2;
	x: Vec;
}

export const toyItems: ToyItem[] = [
	{ name: "red lipstick", cat: 0, x: [2.2, 2.6] },
	{ name: "nude lipstick", cat: 0, x: [1.6, 2.2] },
	{ name: "lip gloss", cat: 0, x: [2.4, 1.8] },
	{ name: "mascara", cat: 0, x: [1.4, 1.4] },
	{ name: "shampoo", cat: 1, x: [-2.4, 1.6] },
	{ name: "conditioner", cat: 1, x: [-2.0, 1.0] },
	{ name: "hair oil", cat: 1, x: [-1.4, 1.8] },
	{ name: "hair dryer", cat: 1, x: [-2.6, 0.4] },
	{ name: "running shoes", cat: 2, x: [0.6, -2.0] },
	{ name: "trail shoes", cat: 2, x: [0.2, -2.8] },
	{ name: "yoga mat", cat: 2, x: [-0.8, -1.8] },
	{ name: "dumbbells", cat: 2, x: [-0.4, -2.6] },
];

export const toySizes = [3, 2, 2];

// ---------------------------------------------------------------------------------------------
// Dense retrieval vs generative retrieval

export const pipelineNodes: BoxNode[] = [
	{
		id: "d-hist",
		label: "User history",
		sub: "items, context",
		col: 0,
		row: 0,
		group: 0,
		note: "The same input in both designs: the items a user interacted with, in time order, plus any context features.",
	},
	{
		id: "d-enc",
		label: "User tower",
		sub: "→ vector u",
		col: 1,
		row: 0,
		group: 1,
		note: "A neural network maps the history to one vector. A separate item tower maps every item to a vector of the same size.",
	},
	{
		id: "d-ann",
		label: "ANN index",
		sub: "HNSW, IVF-PQ",
		col: 2,
		row: 0,
		group: 2,
		note: "An approximate nearest-neighbour index over all item vectors, built offline and stored outside the model. It must be rebuilt when the item tower changes.",
	},
	{
		id: "d-out",
		label: "Top-K items",
		sub: "by ⟨u, v⟩",
		col: 3,
		row: 0,
		group: 3,
		note: "The K items whose vectors have the largest inner product with u.",
	},
	{
		id: "g-hist",
		label: "User history",
		sub: "as Semantic IDs",
		col: 0,
		row: 1,
		group: 0,
		note: "Each history item is replaced by its Semantic ID, a short tuple of codes such as (1, 0, 1). The input is a sequence of code tokens.",
	},
	{
		id: "g-model",
		label: "Seq2seq model",
		sub: "Transformer",
		col: 1,
		row: 1,
		group: 1,
		note: "An encoder–decoder (or decoder-only) Transformer that reads the history tokens and generates the next item's code tokens one at a time.",
	},
	{
		id: "g-beam",
		label: "Beam search",
		sub: "over a trie",
		col: 2,
		row: 1,
		group: 2,
		note: "Decoding keeps the B most probable partial IDs at each step. A prefix tree of valid IDs can forbid codes that lead to no item. There is no separate index: the catalogue is stored in the model's weights and the trie.",
	},
	{
		id: "g-out",
		label: "Top-K items",
		sub: "ID → item lookup",
		col: 3,
		row: 1,
		group: 3,
		note: "Each finished beam is a Semantic ID; a dictionary maps it back to the item.",
	},
];

export const pipelineEdges: BoxEdge[] = [
	{ from: "d-hist", to: "d-enc" },
	{ from: "d-enc", to: "d-ann", label: "query" },
	{ from: "d-ann", to: "d-out" },
	{ from: "g-hist", to: "g-model" },
	{ from: "g-model", to: "g-beam", label: "p(c | ·)" },
	{ from: "g-beam", to: "g-out" },
];

// ---------------------------------------------------------------------------------------------
// Preprocessing pipeline

export const prepNodes: BoxNode[] = [
	{
		id: "raw",
		label: "Raw log",
		sub: "(user, item, time)",
		col: 0,
		row: 0,
		group: 0,
		note: "Reviews, purchases, clicks or plays. Drop exact duplicate rows and events with no timestamp; decide whether repeat interactions with the same item count.",
	},
	{
		id: "core",
		label: "k-core filter",
		sub: "repeat until stable",
		col: 1,
		row: 0,
		group: 1,
		note: "Remove items with fewer than k interactions and users with fewer than k, and repeat, because each removal can push others below k. Public benchmarks use k = 5.",
	},
	{
		id: "seq",
		label: "Sort & split",
		sub: "leave-one-out",
		col: 2,
		row: 0,
		group: 1,
		note: "Sort each user's events by time. The last item is the test target, the second-to-last the validation target, the rest is training data.",
	},
	{
		id: "text",
		label: "Item text",
		sub: "title, brand, …",
		col: 0,
		row: 1,
		group: 0,
		note: "Metadata of the items that survive filtering (dashed arrow), turned into one sentence per item, e.g. title, brand, categories and price for Amazon products.",
	},
	{
		id: "emb",
		label: "Embed",
		sub: "Sentence-T5, Flan-T5",
		col: 1,
		row: 1,
		group: 2,
		note: "A frozen pretrained text (or multimodal) encoder turns each sentence into a vector. TIGER used 768-dimensional Sentence-T5 vectors.",
	},
	{
		id: "tok",
		label: "Tokenizer",
		sub: "RQ-VAE / RQ-KMeans",
		col: 2,
		row: 1,
		group: 2,
		note: "Quantize every item vector into L codes, then append a collision code so that every item has a unique Semantic ID. Save the ID ↔ item table and the trie.",
	},
	{
		id: "ex",
		label: "Training examples",
		sub: "sliding window",
		col: 3,
		row: 0,
		h: 2,
		group: 3,
		note: "For every prefix of each training sequence (at most the last 20 items), emit (history → next item). Replace items by their Semantic IDs, prepend a hashed user token, and pad or truncate to a fixed length.",
	},
];

export const prepEdges: BoxEdge[] = [
	{ from: "raw", to: "core" },
	{ from: "core", to: "seq" },
	{ from: "seq", to: "ex" },
	{ from: "text", to: "emb" },
	{ from: "emb", to: "tok" },
	{ from: "tok", to: "ex", label: "SIDs" },
	{ from: "core", to: "text", dashed: true },
];

// ---------------------------------------------------------------------------------------------
// The trie of the toy catalogue's Semantic IDs (first three levels; the collision code is
// listed under each leaf).

const leaf = (
	id: string,
	label: string,
	sub: string,
	col: number,
	group: number,
	note: string,
): BoxNode => ({ id, label, sub, col, row: 2, group, note });

export const trieNodes: BoxNode[] = [
	{
		id: "root",
		label: "start",
		col: 2.85,
		row: 0,
		group: 4,
		note: "Decoding starts here. Every first code 0, 1, 2 is allowed.",
	},
	{
		id: "p0",
		label: "0",
		sub: "makeup",
		col: 0.55,
		row: 1,
		group: 0,
		note: "Prefix (0): four items, all makeup.",
	},
	{
		id: "p1",
		label: "1",
		sub: "sports",
		col: 2.85,
		row: 1,
		group: 2,
		note: "Prefix (1): four sports items.",
	},
	{
		id: "p2",
		label: "2",
		sub: "hair",
		col: 5.15,
		row: 1,
		group: 1,
		note: "Prefix (2): four hair-care items.",
	},
	leaf(
		"l00",
		"0, 0",
		"nude · mascara",
		0,
		0,
		"(0, 0, 0) nude lipstick and (0, 0, 1) mascara.",
	),
	leaf(
		"l01",
		"0, 1",
		"red · gloss",
		1.1,
		0,
		"(0, 1, 0) red lipstick and (0, 1, 1) lip gloss.",
	),
	leaf(
		"l10",
		"1, 0",
		"mat · trail · dumb.",
		2.3,
		2,
		"(1, 0, 0) yoga mat, then (1, 0, 1) shared by trail shoes and dumbbells, told apart by the collision code: (1, 0, 1, 0) and (1, 0, 1, 1).",
	),
	leaf(
		"l11",
		"1, 1",
		"running · 0 ✗",
		3.4,
		2,
		"Only (1, 1, 1) running shoes exists. The prefix (1, 1, 0) leads to no item, so a constrained decoder never emits code 0 after (1, 1).",
	),
	leaf(
		"l20",
		"2, 0",
		"sham. · cond. · dryer",
		4.6,
		1,
		"(2, 0, 0) shampoo, then (2, 0, 1) shared by conditioner and hair dryer: (2, 0, 1, 0) and (2, 0, 1, 1).",
	),
	leaf(
		"l21",
		"2, 1",
		"hair oil · 1 ✗",
		5.7,
		1,
		"Only (2, 1, 0) hair oil exists; (2, 1, 1) is invalid.",
	),
];

export const trieEdges: BoxEdge[] = [
	{ from: "root", to: "p0" },
	{ from: "root", to: "p1" },
	{ from: "root", to: "p2" },
	{ from: "p0", to: "l00" },
	{ from: "p0", to: "l01" },
	{ from: "p1", to: "l10" },
	{ from: "p1", to: "l11" },
	{ from: "p2", to: "l20" },
	{ from: "p2", to: "l21" },
];
