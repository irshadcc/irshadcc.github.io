// Speculative decoding: one round on two toy bigram models, the acceptance rules, the formulas for
// tokens per round and speed-up, draft trees, and a best-case time model on an H100.
// p is always the target model (the one whose text we want), q the draft model, as in Leviathan et
// al. (arXiv 2211.17192). Used by SpecRoundSteps, AcceptanceLab and SpeculationLab; the exactness
// and every formula are checked by enumeration and simulation in an independent Python script.
import { LLAMA3_8B_H100 } from "./prefillStall";

export const VOCAB = ["the", "cat", "dog", "sat", "on"] as const;

/** Next-token probabilities after each word, in the order of VOCAB. Made up for the figures. */
export const TARGET: number[][] = [
	[0.05, 0.45, 0.35, 0.1, 0.05],
	[0.05, 0.05, 0.05, 0.7, 0.15],
	[0.05, 0.05, 0.05, 0.65, 0.2],
	[0.15, 0.05, 0.05, 0.05, 0.7],
	[0.8, 0.05, 0.05, 0.05, 0.05],
];
export const DRAFT: number[][] = [
	[0.05, 0.6, 0.2, 0.05, 0.1],
	[0.15, 0.05, 0.1, 0.45, 0.25],
	[0.05, 0.05, 0.1, 0.3, 0.5],
	[0.2, 0.05, 0.05, 0.1, 0.6],
	[0.7, 0.1, 0.1, 0.05, 0.05],
];

const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

// --- Acceptance -------------------------------------------------------------------------------

/** Ratio test with a sampled draft: the overlap of the two distributions, 1 − TV(p, q). */
export const overlap = (p: number[], q: number[]) =>
	sum(p.map((v, i) => Math.min(v, q[i])));

/** Match test: draft and target each sample on their own, and the draft counts if they agree. */
export const matchRate = (p: number[], q: number[]) =>
	sum(p.map((v, i) => v * q[i]));

/** What is left of p after the overlap is taken out, scaled to add up to 1. */
export function residual(p: number[], q: number[]): number[] {
	const left = p.map((v, i) => Math.max(0, v - q[i]));
	const z = sum(left);
	return z > 0 ? left.map((v) => v / z) : p;
}

/** Softmax at temperature T; T = 0 puts everything on the largest logit. */
export function softmax(logits: number[], T: number): number[] {
	const top = Math.max(...logits);
	if (T <= 0) {
		const best = logits.indexOf(top);
		return logits.map((_, i) => (i === best ? 1 : 0));
	}
	const e = logits.map((v) => Math.exp((v - top) / T));
	const z = sum(e);
	return e.map((v) => v / z);
}

/** The token at which the running sum of probabilities passes u. */
export function draw(p: number[], u: number): number {
	let acc = 0;
	for (let i = 0; i < p.length; i++) {
		acc += p[i];
		if (u < acc) return i;
	}
	return p.reduce((last, v, i) => (v > 0 ? i : last), 0);
}

// --- One round --------------------------------------------------------------------------------

export interface Round {
	/** Last word before the round. */
	start: number;
	drafts: number[];
	coins: number[];
	/** Drafts kept, 0 to k. */
	accepted: number;
	/** The word the target adds: a replacement, or a bonus word if every draft was kept. */
	extra: number;
}

/** Word that position i (0-based) of the round follows. */
export const before = (r: Round, i: number) =>
	i === 0 ? r.start : r.drafts[i - 1];

/** min(1, p/q) for draft i. */
export function acceptChance(r: Round, i: number): number {
	const prev = before(r, i);
	return Math.min(1, TARGET[prev][r.drafts[i]] / DRAFT[prev][r.drafts[i]]);
}

/** One round: k drafts, one coin each, and one number u that picks the extra word. */
export function playRound(
	start: number,
	drafts: number[],
	coins: number[],
	u: number,
): Round {
	const r: Round = { start, drafts, coins, accepted: drafts.length, extra: 0 };
	for (let i = 0; i < drafts.length; i++)
		if (coins[i] >= acceptChance(r, i)) {
			r.accepted = i;
			break;
		}
	const prev = before(r, r.accepted);
	const p = TARGET[prev];
	r.extra = draw(r.accepted < drafts.length ? residual(p, DRAFT[prev]) : p, u);
	return r;
}

export function randomRound(
	start: number,
	k: number,
	rand: () => number = Math.random,
): Round {
	const drafts: number[] = [];
	for (let i = 0; i < k; i++)
		drafts.push(draw(DRAFT[i ? drafts[i - 1] : start], rand()));
	return playRound(
		start,
		drafts,
		drafts.map(() => rand()),
		rand(),
	);
}

/** Mean tokens per round of the toy models, exact: 1 + Σ P(the first j drafts are all kept). */
export function toyTokens(start: number, k: number): number {
	// at[w] = P(all drafts so far kept, and the last one is w)
	let at = VOCAB.map((_, w) => (w === start ? 1 : 0));
	let total = 1;
	for (let j = 0; j < k; j++) {
		at = VOCAB.map((_, w) =>
			sum(at.map((v, prev) => v * Math.min(TARGET[prev][w], DRAFT[prev][w]))),
		);
		total += sum(at);
	}
	return total;
}

// --- Formulas ---------------------------------------------------------------------------------

/** 1 + α + … + α^k, the mean number of tokens per round when drafts pass independently. */
export function tokensPerRound(alpha: number, k: number): number {
	let t = 0;
	for (let j = 0; j <= k; j++) t += alpha ** j;
	return t;
}

/** Speed-up if checking k drafts takes one normal step and a draft step takes c of one. */
export const speedup = (alpha: number, c: number, k: number) =>
	tokensPerRound(alpha, k) / (1 + c * k);

/** The speed-up rises to one peak and then falls, so stop at the first k that does not help. */
export function bestK(f: (k: number) => number, max = 64): number {
	let k = 0;
	while (k < max && f(k + 1) > f(k)) k++;
	return k;
}

// --- Trees ------------------------------------------------------------------------------------

export interface TreeNode {
	id: number;
	/** Index of the parent in the list, −1 for children of the text so far. */
	parent: number;
	word: number;
	depth: number;
	/** Product of q along the path: the drafter's guess that this node will be kept. */
	guess: number;
	/** Product of p along the path: the real chance, if the target samples and we follow it. */
	real: number;
}

/** Add the n nodes with the highest guess, one at a time. `width` 1 gives a chain. */
export function draftTree(start: number, n: number, width = 5): TreeNode[] {
	const nodes: TreeNode[] = [];
	const childrenOf = (id: number): TreeNode[] => {
		const prev = id < 0 ? start : nodes[id].word;
		const from = id < 0 ? { guess: 1, real: 1, depth: 0 } : nodes[id];
		return VOCAB.map((_, w) => ({
			id: -1,
			parent: id,
			word: w,
			depth: from.depth + 1,
			guess: from.guess * DRAFT[prev][w],
			real: from.real * TARGET[prev][w],
		}))
			.sort((a, b) => b.guess - a.guess)
			.slice(0, width);
	};
	let open = childrenOf(-1);
	while (nodes.length < n) {
		const best = open.reduce((a, b) => (b.guess > a.guess ? b : a));
		open = open.filter((x) => x !== best);
		best.id = nodes.length;
		nodes.push(best);
		open.push(...childrenOf(best.id));
	}
	return nodes;
}

export const treeTokens = (nodes: TreeNode[]) =>
	1 + sum(nodes.map((n) => n.real));

// --- Time on an H100 --------------------------------------------------------------------------

export interface PassTime {
	ms: number;
	compute: number;
	memory: number;
}

/**
 * Best-case time of one pass of Llama 3 8B over `batch` sequences with `context` cached tokens
 * and n new tokens each: the longer of arithmetic at peak and reading weights and cache. Every new
 * token needs its logits, so the output head runs for all of them.
 */
export function passTime(
	batch: number,
	context: number,
	n: number,
	m = LLAMA3_8B_H100,
): PassTime {
	const pairs = n * context + (n * (n + 1)) / 2;
	const flops = batch * (2 * m.weights * n + 4 * m.width * m.layers * pairs);
	const bytes = m.weights * m.bytesPerWeight + m.kappa * batch * context;
	const compute = (1e3 * flops) / m.flops;
	const memory = (1e3 * bytes) / m.bandwidth;
	return { ms: Math.max(compute, memory), compute, memory };
}

export interface SpecSetup {
	alpha: number;
	/** Size of the draft model as a share of the target; its steps cost this share. */
	draft: number;
	batch: number;
	context: number;
}

/** One round against one normal step, both in ms. */
export function roundTime(s: SpecSetup, k: number) {
	const normal = passTime(s.batch, s.context, 1);
	const check = passTime(s.batch, s.context, k + 1);
	const draft = k * s.draft * normal.ms;
	const tokens = tokensPerRound(s.alpha, k);
	const ms = draft + check.ms;
	return { normal, check, draft, tokens, ms, gain: (tokens * normal.ms) / ms };
}
