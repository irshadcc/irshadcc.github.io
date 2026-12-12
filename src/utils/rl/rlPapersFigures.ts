// Figure data for the post "Landmark Papers in Reinforcement Learning": a lineage diagram of the
// papers (BoxDiagram) and the curves drawn with LineChart. Numbers quoted in the post were
// computed with a Python script (scipy quadrature for the expected maximum) and agree with the
// functions here.
import type { BoxEdge, BoxGrid, BoxNode } from "../payments/boxDiagram";

const a = (anchor: string, text: string) => `<a href="#${anchor}">${text}</a>`;

/** Papers as boxes: columns are rough time order, rows are lines of work. */
export const paperNodes: BoxNode[] = [
	// Row 0: foundations
	{
		id: "bellman",
		label: "Bellman 1957",
		sub: "dynamic programming",
		col: 0,
		row: 0,
		group: 0,
		note: `Values satisfy a recursive equation; solve it by iteration. ${a("bellman-1957-dynamic-programming-and-the-bellman-equation", "Read the section")}.`,
	},
	{
		id: "td",
		label: "Sutton 1988",
		sub: "TD learning",
		col: 1,
		row: 0,
		group: 0,
		note: `Learn values from experience by bootstrapping on the next estimate. ${a("sutton-1988-temporal-difference-learning-and-td-gammon", "Read the section")}.`,
	},
	{
		id: "q",
		label: "Watkins 1989",
		sub: "Q-learning, SARSA",
		col: 2,
		row: 0,
		group: 0,
		note: `Learn optimal action values off-policy (Q-learning) or on-policy (SARSA). ${a("watkins-1989-and-rummery--niranjan-1994-q-learning-and-sarsa", "Read the section")}.`,
	},
	{
		id: "reinforce",
		label: "Williams 1992",
		sub: "REINFORCE",
		col: 3,
		row: 0,
		group: 1,
		note: `The score-function gradient with a baseline. ${a("williams-1992-and-sutton-et-al-2000-reinforce-and-the-policy-gradient-theorem", "Read the section")}.`,
	},
	{
		id: "pgt",
		label: "Sutton et al. 2000",
		sub: "policy gradient theorem",
		col: 4,
		row: 0,
		group: 1,
		note: `The gradient of expected return needs no derivative of the state distribution; actor-critic. ${a("williams-1992-and-sutton-et-al-2000-reinforce-and-the-policy-gradient-theorem", "Read the section")}.`,
	},
	{
		id: "npg",
		label: "Kakade 2001–02",
		sub: "natural gradient, CPI",
		col: 5,
		row: 0,
		group: 1,
		note: `Measure step size in policy space (KL), and bound the improvement of a mixed policy. ${a("kakade-2001-and-kakade--langford-2002-natural-gradients-and-safe-improvement", "Read the section")}.`,
	},
	// Row 1: deep value-based and continuous control
	{
		id: "dqn",
		label: "DQN 2013/15",
		sub: "replay + target net",
		col: 1,
		row: 1,
		group: 2,
		note: `Q-learning with a convolutional network, experience replay and a target network; 49 Atari games. ${a("mnih-et-al-2013-2015-dqn", "Read the section")}.`,
	},
	{
		id: "rainbow",
		label: "Rainbow 2018",
		sub: "double, dueling, PER, …",
		col: 2,
		row: 1,
		group: 2,
		note: `Six fixes to DQN combined. ${a("double-dqn-prioritised-replay-dueling-networks-and-rainbow", "Read the section")}.`,
	},
	{
		id: "ddpg",
		label: "DDPG 2016",
		sub: "deterministic actor-critic",
		col: 3,
		row: 1,
		group: 2,
		note: `DQN's tricks for continuous actions; TD3 fixes its overestimation. ${a("silver-et-al-2014-lillicrap-et-al-2016-fujimoto-et-al-2018-dpg-ddpg-and-td3", "Read the section")}.`,
	},
	{
		id: "td3",
		label: "TD3 2018",
		sub: "clipped double Q",
		col: 4,
		row: 1,
		group: 2,
		note: `Minimum of two critics, delayed actor updates, target smoothing. ${a("silver-et-al-2014-lillicrap-et-al-2016-fujimoto-et-al-2018-dpg-ddpg-and-td3", "Read the section")}.`,
	},
	{
		id: "sac",
		label: "SAC 2018",
		sub: "maximum entropy",
		col: 5,
		row: 1,
		group: 2,
		note: `Reward plus entropy; soft Bellman backup; automatic temperature. ${a("haarnoja-et-al-2018-soft-actor-critic", "Read the section")}.`,
	},
	// Row 2: deep policy optimisation
	{
		id: "trpo",
		label: "TRPO 2015",
		sub: "KL trust region",
		col: 1,
		row: 2,
		group: 3,
		note: `Maximise a surrogate subject to a KL constraint; with GAE for advantages. ${a("schulman-et-al-2015-2016-trpo-and-gae", "Read the section")}.`,
	},
	{
		id: "a3c",
		label: "A3C 2016",
		sub: "asynchronous actors",
		col: 2,
		row: 2,
		group: 3,
		note: `Many CPU actors, n-step advantage actor-critic; IMPALA adds V-trace. ${a("mnih-et-al-2016-espeholt-et-al-2018-a3c-and-impala", "Read the section")}.`,
	},
	{
		id: "ppo",
		label: "PPO 2017",
		sub: "clipped surrogate",
		col: 3,
		row: 2,
		group: 3,
		note: `TRPO's benefit with a clipped objective and first-order optimisation. ${a("schulman-et-al-2017-ppo", "Read the section")}.`,
	},
	{
		id: "impala",
		label: "IMPALA 2018",
		sub: "V-trace",
		col: 4,
		row: 2,
		group: 3,
		note: `Truncated importance weights for lagging actors: the ancestor of TIS. ${a("mnih-et-al-2016-espeholt-et-al-2018-a3c-and-impala", "Read the section")}.`,
	},
	// Row 3: search and offline
	{
		id: "tdg",
		label: "TD-Gammon 1995",
		sub: "self-play TD(λ)",
		col: 0,
		row: 3,
		group: 4,
		note: `A neural network trained by self-play TD learning reaches expert backgammon. ${a("sutton-1988-temporal-difference-learning-and-td-gammon", "Read the section")}.`,
	},
	{
		id: "agz",
		label: "AlphaGo Zero 2017",
		sub: "MCTS + nets",
		col: 2,
		row: 3,
		group: 4,
		note: `Search improves the policy; the network imitates the search. ${a("silver-et-al-2016-2017-alphago-and-alphago-zero", "Read the section")}.`,
	},
	{
		id: "muzero",
		label: "MuZero 2020",
		sub: "AlphaZero, learned model",
		col: 3,
		row: 3,
		group: 4,
		note: `One algorithm for Go, chess and shogi; then plan without the rules. ${a("silver-et-al-2018-schrittwieser-et-al-2020-alphazero-and-muzero", "Read the section")}.`,
	},
	{
		id: "offline",
		label: "CQL / DT",
		sub: "offline RL, 2020–21",
		col: 5,
		row: 3,
		group: 4,
		note: `Learn from a fixed dataset: pessimistic Q values, or a return-conditioned Transformer. ${a("kumar-et-al-2020-chen-et-al-2021-cql-and-decision-transformer", "Read the section")}.`,
	},
	// Row 4: RLHF
	{
		id: "chr",
		label: "Christiano 2017",
		sub: "RL from preferences",
		col: 0,
		row: 4,
		group: 5,
		note: `Learn a reward from pairwise human choices, optimise it with RL. ${a("christiano-et-al-2017-deep-rl-from-human-preferences", "Read the section")}.`,
	},
	{
		id: "zieg",
		label: "Ziegler / Stiennon",
		sub: "RLHF for text, 2019–20",
		col: 1,
		row: 4,
		group: 5,
		note: `PPO on GPT-2/GPT-3 with a KL penalty to the SFT model; summarisation. ${a("ziegler-et-al-2019-and-stiennon-et-al-2020-rlhf-for-language", "Read the section")}.`,
	},
	{
		id: "igpt",
		label: "InstructGPT 2022",
		sub: "SFT → RM → PPO",
		col: 2,
		row: 4,
		group: 5,
		note: `The three-stage recipe behind ChatGPT. ${a("ouyang-et-al-2022-instructgpt", "Read the section")}.`,
	},
	{
		id: "cai",
		label: "Const. AI 2022",
		sub: "RLAIF",
		col: 3,
		row: 4,
		group: 5,
		note: `Replace human harmlessness labels with AI judgements guided by principles. ${a("bai-et-al-2022-constitutional-ai-and-rlaif", "Read the section")}.`,
	},
	{
		id: "gao",
		label: "Gao 2023",
		sub: "overoptimisation laws",
		col: 4,
		row: 4,
		group: 5,
		note: `True reward rises then falls as the policy exploits a proxy reward model. ${a("gao-et-al-2023-scaling-laws-for-reward-model-overoptimisation", "Read the section")}.`,
	},
	{
		id: "dpo",
		label: "DPO 2023",
		sub: "no RL loop",
		col: 5,
		row: 4,
		group: 5,
		note: `Solve the KL-regularised objective in closed form; train on pairs directly. ${a("rafailov-et-al-2023-dpo", "Read the section")}.`,
	},
	// Row 5: reasoning
	{
		id: "star",
		label: "STaR 2022",
		sub: "self-taught reasoning",
		col: 0,
		row: 5,
		group: 0,
		note: `Keep the model's own correct rationales and fine-tune on them, repeatedly. ${a("zelikman-et-al-2022-star", "Read the section")}.`,
	},
	{
		id: "prm",
		label: "Lightman 2023",
		sub: "process supervision",
		col: 1,
		row: 5,
		group: 0,
		note: `Reward each step, not just the answer: PRM800K. ${a("lightman-et-al-2023-lets-verify-step-by-step", "Read the section")}.`,
	},
	{
		id: "grpo",
		label: "GRPO 2024",
		sub: "DeepSeekMath",
		col: 2,
		row: 5,
		group: 0,
		note: `PPO without a critic: the group of samples is the baseline. ${a("shao-et-al-2024-deepseekmath-and-grpo", "Read the section")}.`,
	},
	{
		id: "tulu",
		label: "Tülu 3 2024",
		sub: "RLVR",
		col: 3,
		row: 5,
		group: 0,
		note: `Names RL with verifiable rewards: a checker instead of a reward model. ${a("lambert-et-al-2024-tülu-3-and-rlvr", "Read the section")}.`,
	},
	{
		id: "r1",
		label: "R1 2025",
		sub: "DeepSeek-R1",
		col: 4,
		row: 5,
		group: 0,
		note: `Long chains of thought emerge from GRPO with rule-based rewards. ${a("deepseek-ai-2025-deepseek-r1", "Read the section")}.`,
	},
	{
		id: "after",
		label: "DAPO, GSPO…",
		sub: "2025–26",
		col: 5,
		row: 5,
		group: 0,
		note: `Fixes for long-horizon RL, covered in detail in the companion post. ${a("after-r1-dapo-dr-grpo-gspo-cispo-and-otb", "Read the section")}.`,
	},
];

export const paperEdges: BoxEdge[] = [
	{ from: "bellman", to: "td" },
	{ from: "td", to: "q" },
	{ from: "td", to: "tdg" },
	{ from: "reinforce", to: "pgt" },
	{ from: "pgt", to: "npg" },
	{ from: "q", to: "dqn" },
	{ from: "dqn", to: "rainbow" },
	{ from: "dqn", to: "ddpg" },
	{ from: "ddpg", to: "td3" },
	{ from: "td3", to: "sac", dashed: true },
	{ from: "npg", to: "trpo" },
	{ from: "trpo", to: "ppo" },
	{ from: "a3c", to: "impala" },
	{ from: "tdg", to: "agz", dashed: true },
	{ from: "agz", to: "muzero" },
	{ from: "chr", to: "zieg" },
	{ from: "zieg", to: "igpt" },
	{ from: "igpt", to: "cai" },
	{ from: "igpt", to: "gao", dashed: true },
	{ from: "cai", to: "dpo", dashed: true },
	{ from: "star", to: "prm", dashed: true },
	{ from: "prm", to: "grpo", dashed: true },
	{ from: "grpo", to: "tulu", dashed: true },
	{ from: "tulu", to: "r1", dashed: true },
	{ from: "r1", to: "after" },
];

export const paperGrid: BoxGrid = { cellW: 104, cellH: 44, gapX: 14, gapY: 26 };

// ------------------------------------------------------------------ curves

/** Standard normal density and distribution function. */
const pdf = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
function cdf(x: number): number {
	// Abramowitz–Stegun 7.1.26 via erf; error below 1.5e-7.
	const z = Math.abs(x) / Math.SQRT2;
	const t = 1 / (1 + 0.3275911 * z);
	const y =
		1 -
		((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
			t +
			0.254829592) *
			t *
			Math.exp(-z * z);
	return x >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/** E[max of k independent N(0, 1)] by the midpoint rule on [−8, 8]. */
export function expectedMax(k: number): number {
	const n = 1600;
	const h = 16 / n;
	let s = 0;
	for (let i = 0; i < n; i++) {
		const x = -8 + (i + 0.5) * h;
		s += x * k * pdf(x) * cdf(x) ** (k - 1);
	}
	return s * h;
}

/** Gao et al.'s fitted forms with illustrative coefficients (not the paper's fits). */
export const gaoBon = (d: number) => d * (1 - 0.08 * d);
export const gaoRl = (d: number) => (d <= 0 ? 0 : d * (1 - 0.4 * Math.log(d)));

/** KL of best-of-n sampling from the base policy: log n − (n − 1)/n. */
export const bonKl = (n: number) => Math.log(n) - (n - 1) / n;
