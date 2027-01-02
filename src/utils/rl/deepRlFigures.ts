// Plot data of the deep reinforcement learning post (recorded runs in deepRlData.ts).
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { graded, learning } from "./deepRlData";

const steps = Array.from({ length: graded.steps }, (_, t) => t);

/** The number that multiplies each step's score, under three rules, for one recorded episode. */
export const gradedPlot: PlotSpec = {
	x: {
		min: 0,
		max: 50,
		ticks: [0, 10, 20, 30, 40, 50],
		label: "step",
	},
	y: {
		min: -30,
		max: 50,
		ticks: [-25, 0, 25, 50],
		label: "weight of this step",
	},
	series: [
		{
			name: "whole return",
			points: steps.map((t) => [t, graded.steps]),
			tone: "muted",
		},
		{
			name: "what came after",
			points: steps.map((t) => [t, graded.steps - t]),
		},
		{
			name: "what came after − critic",
			points: steps.map((t) => [t, graded.critic[t]]),
		},
		{
			name: "zero",
			points: [
				[0, 0],
				[50, 0],
			],
			tone: "muted",
			dashed: true,
			quiet: true,
		},
	],
	height: 280,
};

/** λ, noise of one episode and squared bias, both divided by the squared length of the gradient. */
export const lambdaRows: [number, number, number][] = [
	[0, 1.371, 1.161],
	[0.5, 1.059, 0.927],
	[0.8, 0.692, 0.515],
	[0.9, 0.647, 0.252],
	[0.95, 0.861, 0.102],
	[0.98, 1.412, 0.025],
	[1, 2.892, 0],
];

export const lambdaPlot: PlotSpec = {
	x: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "λ" },
	y: {
		min: 0,
		max: 2,
		ticks: [0, 0.5, 1, 1.5, 2],
		label: "squared error / |g|²",
	},
	series: [
		{
			name: "noise, 2 episodes",
			points: lambdaRows.map(([l, n]) => [l, n / 2]),
			dots: true,
		},
		{
			name: "bias",
			points: lambdaRows.map(([l, , b]) => [l, b]),
			dots: true,
		},
		{
			name: "sum",
			points: lambdaRows.map(([l, n, b]) => [l, n / 2 + b]),
			dots: true,
		},
	],
	height: 280,
};

const names: [string, string][] = [
	["full", "whole return"],
	["togo", "what came after"],
	["base", "… minus critic"],
	["gae", "λ = 0.95"],
];

export const learningPlot: PlotSpec = {
	x: {
		min: 0,
		max: 200,
		ticks: [0, 50, 100, 150, 200],
		label: "updates of 2 episodes",
		short: "updates",
	},
	y: {
		min: 0,
		max: 200,
		ticks: [0, 50, 100, 150, 200],
		label: "steps balanced",
	},
	series: names.map(([key, name], i) => ({
		name,
		points: learning[key].map((v, k) => [10 * k, v]),
		tone: i === 0 ? "muted" : undefined,
	})),
	height: 300,
};

/** The parts of an actor-critic and what they pass on. */
export const acNodes: BoxNode[] = [
	{
		id: "actor",
		label: "Actor",
		sub: "policy network",
		col: 0,
		row: 0,
		group: 1,
		note: "Sees the state and returns a probability for every action. One action is drawn from them. The actor alone decides what to do.",
	},
	{
		id: "env",
		label: "World",
		sub: "pays rewards",
		col: 2,
		row: 0,
		group: 0,
		note: "Turns state and action into a reward and a next state. It may be a simulator, a game or a real machine. Nobody has to differentiate it.",
	},
	{
		id: "adv",
		label: "Advantage",
		sub: "better than expected?",
		col: 0,
		row: 1,
		group: 2,
		note: "Compares what really came with the critic's forecast. This one number per step becomes the weight of the actor's gradient.",
	},
	{
		id: "critic",
		label: "Critic",
		sub: "value network",
		col: 2,
		row: 1,
		group: 1,
		note: "Forecasts the rewards still to come from each state. It is trained by ordinary regression on what really came. It is only needed during training.",
	},
];

export const acEdges: BoxEdge[] = [
	{ from: "actor", to: "env", label: "action" },
	{ from: "env", to: "critic", label: "states, rewards" },
	{ from: "critic", to: "adv", label: "forecast" },
	{ from: "adv", to: "actor", label: "weight", dashed: true },
];
