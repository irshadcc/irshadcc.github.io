// Figure data for the scaling-laws post: the lifecycle diagram, the loss surface's budget line,
// and published models by parameters and training tokens.
import type { DataSeries, PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { REFIT, WORKED_BUDGET, bestSplit } from "./scaling";

export const lifecycleNodes: BoxNode[] = [
	{
		id: "target",
		label: "Target",
		sub: "task, quality, cost",
		col: 0,
		row: 0,
		group: 0,
		note: "What should the model do, how will you measure it, and what may it cost? The expected traffic belongs here: it decides whether the cheapest model to <em>train</em> is also the cheapest to <em>own</em>.",
	},
	{
		id: "arch",
		label: "Architecture",
		sub: "size and shape",
		col: 1,
		row: 0,
		group: 0,
		note: "The number of parameters is fixed here, before the expensive run starts, and every later step pays for it. This is the choice a scaling law informs.",
	},
	{
		id: "pre",
		label: "Pre-training",
		sub: "most of the FLOPs",
		col: 2,
		row: 0,
		group: 1,
		note: "Predict the next token over trillions of tokens. Costs about 6 FLOPs per parameter per token. Produces the base model.",
	},
	{
		id: "post",
		label: "Post-training",
		sub: "behaviour",
		col: 2,
		row: 1,
		group: 1,
		note: "Supervised examples, preferences and reinforcement learning turn a next-token predictor into an assistant.",
	},
	{
		id: "serve",
		label: "Serving",
		sub: "every token, for years",
		col: 1,
		row: 1,
		group: 2,
		note: "Costs about 2 FLOPs per parameter per token, and it goes on for as long as the model is in use. A model with half the parameters halves this bill.",
	},
	{
		id: "app",
		label: "Application",
		sub: "context, tools, checks",
		col: 0,
		row: 1,
		group: 2,
		note: "Retrieval, tools and guardrails around the model. What fails here sets the target of the next model.",
	},
];

export const lifecycleEdges: BoxEdge[] = [
	{ from: "target", to: "arch" },
	{ from: "arch", to: "pre" },
	{ from: "pre", to: "post" },
	{ from: "post", to: "serve" },
	{ from: "serve", to: "app" },
	{ from: "app", to: "target", dashed: true },
];

// --- Loss surface: x = log10 parameters, y = log10 tokens -----------------------------------

export const surfaceX: [number, number] = [8.5, 11.5];
export const surfaceY: [number, number] = [10, 13];
const product = Math.log10(WORKED_BUDGET / 6);
/** log N + log D = log(C / 6): a straight line on logarithmic axes. */
export const budgetLine: [number, number][] = [
	[surfaceX[0], product - surfaceX[0]],
	[product - surfaceY[0], surfaceY[0]],
];
const best = bestSplit(REFIT, WORKED_BUDGET);
export const budgetBest = [
	{ x: Math.log10(best.n), y: Math.log10(best.d), color: "#e8913a" },
];

// --- Published models: billions of parameters, billions of training tokens ------------------

const model = (
	name: string,
	n: number,
	d: number,
	tone: 1 | 2,
	label: Partial<NonNullable<DataSeries["label"]>> = {},
): DataSeries => ({
	name,
	points: [[n, d]],
	line: false,
	dots: true,
	tone,
	quiet: true,
	label: { x: n * 1.16, y: d * 0.94, ...label },
});
const ratio = (r: number, x: number, text: string): DataSeries => ({
	name: text,
	points: [
		[Math.max(3, 100 / r), Math.max(3, 100 / r) * r],
		[Math.min(1000, 40000 / r), Math.min(1000, 40000 / r) * r],
	],
	tone: "muted",
	dashed: true,
	quiet: true,
	label: { x, y: x * r, text, anchor: "end" },
});

export const publishedModels: PlotSpec = {
	x: {
		min: 3,
		max: 1000,
		log: true,
		ticks: [3, 10, 30, 100, 300, 1000],
		label: "parameters (billions)",
	},
	y: {
		min: 100,
		max: 40000,
		log: true,
		ticks: [100, 300, 1000, 3000, 10000, 30000],
		label: "training tokens (billions)",
	},
	series: [
		ratio(1, 800, "1"),
		ratio(20, 15, "20"),
		ratio(1000, 20, "1,000"),
		model("GPT-3", 175, 300, 1, { x: 170, y: 340, anchor: "end" }),
		model("Gopher", 280, 300, 1),
		model("Chinchilla", 70, 1400, 1, { y: 1180 }),
		model("LLaMA 7B", 7, 1000, 2, { y: 820 }),
		model("LLaMA 65B", 65, 1400, 2, { x: 60, y: 1180, anchor: "end" }),
		model("Llama 2 7B", 7, 2000, 2, { y: 2150 }),
		model("Llama 2 70B", 70, 2000, 2, { y: 2150 }),
		model("Llama 3 8B", 8, 15000, 2),
		model("Llama 3 405B", 405, 15600, 2, {
			x: 400,
			y: 19500,
			anchor: "middle",
		}),
	],
	height: 380,
};
