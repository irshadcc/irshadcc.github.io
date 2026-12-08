// Figure data for the statistical estimation post (src/content/posts/statistical-estimation.mdx).
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

/** P(at least one success in k draws without replacement from n samples with c successes). */
export function passAtKUnbiased(n: number, c: number, k: number): number {
	if (n - c < k) return 1;
	let prod = 1;
	for (let i = n - c + 1; i <= n; i++) prod *= 1 - k / i;
	return 1 - prod;
}

function binomPmf(n: number, x: number, p: number): number {
	let logC = 0;
	for (let i = 1; i <= x; i++) logC += Math.log((n - x + i) / i);
	if (p === 0) return x === 0 ? 1 : 0;
	if (p === 1) return x === n ? 1 : 0;
	return Math.exp(logC + x * Math.log(p) + (n - x) * Math.log(1 - p));
}

/** Expected value of the plug-in estimate 1 − (1 − c/n)^k when c ~ Binomial(n, p). */
export function passAtKPluginMean(n: number, k: number, p: number): number {
	let s = 0;
	for (let x = 0; x <= n; x++) s += binomPmf(n, x, p) * (1 - (1 - x / n) ** k);
	return s;
}

/** Expected value of the unbiased estimator; equals 1 − (1 − p)^k. */
export function passAtKUnbiasedMean(n: number, k: number, p: number): number {
	let s = 0;
	for (let x = 0; x <= n; x++)
		s += binomPmf(n, x, p) * passAtKUnbiased(n, x, k);
	return s;
}

/** Bernoulli relative likelihood L(p) / L(p̂) for n trials with p̂ = phat. */
export function relativeLikelihood(n: number, phat: number, p: number): number {
	return Math.exp(
		n *
			(phat * Math.log(p / phat) + (1 - phat) * Math.log((1 - p) / (1 - phat))),
	);
}

/** Preference learning: Bradley–Terry reward model + RL (RLHF) versus DPO. */
export const preferenceNodes: BoxNode[] = [
	{
		id: "pairs",
		label: "Preference pairs",
		sub: "(x, y_win, y_lose)",
		col: 0,
		row: 1,
		group: 0,
		note: "Human labellers see a prompt x and two (or more) responses and say which they prefer: y_w wins, y_l loses. Each pair is one Bradley–Terry game.",
	},
	{
		id: "rm",
		label: "Reward model",
		sub: "Bradley–Terry fit of r(x, y)",
		col: 1,
		row: 0,
		group: 1,
		note: "Fit by maximum likelihood under P(y_w ≻ y_l) = σ(r(x, y_w) − r(x, y_l)), i.e. by minimising −log σ(r_w − r_l). The rewards play the role of log-strengths, so only differences are identified.",
	},
	{
		id: "ppo",
		label: "RL with KL penalty",
		sub: "PPO: maximise r − β KL",
		col: 2,
		row: 0,
		group: 2,
		note: "The policy is trained to maximise the learned reward while staying close to the reference model (InstructGPT, RLHF).",
	},
	{
		id: "dpo",
		label: "DPO / SimPO",
		sub: "one classification loss",
		col: 1,
		row: 2,
		w: 2,
		group: 3,
		note: "DPO substitutes the closed-form optimum of the KL-regularised problem, r = β log πθ(y | x) / π_ref(y | x), into the same Bradley–Terry likelihood, so the policy is fitted directly. SimPO uses the length-normalised log-likelihood β log πθ(y | x) / |y| as the reward and adds a margin γ.",
	},
	{
		id: "policy",
		label: "Aligned policy πθ",
		col: 3,
		row: 1,
		group: 4,
		note: "Both routes end in a policy; the Bradley–Terry likelihood is the shared statistical model of the preferences.",
	},
];

export const preferenceEdges: BoxEdge[] = [
	{ from: "pairs", to: "rm", label: "fit" },
	{ from: "rm", to: "ppo", label: "reward" },
	{ from: "ppo", to: "policy" },
	{ from: "pairs", to: "dpo", label: "fit" },
	{ from: "dpo", to: "policy" },
];
