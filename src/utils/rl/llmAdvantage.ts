// Advantage estimators used in LLM reinforcement learning, as verl implements them in
// verl/trainer/ppo/core_algos.py (commit bb7ae42): GRPO, Dr. GRPO, RLOO, OPO, REINFORCE++,
// REINFORCE++ with a group baseline, ReMax, GRPO pass@k and PPO's GAE. Each estimator returns
// the per-token advantages of a small batch plus the intermediate stages the AdvantageSteps
// figure steps through. Checked against verl's own functions (torch 2.9.1) on the post's batch.

export type Estimator =
	| "grpo"
	| "drgrpo"
	| "rloo"
	| "opo"
	| "rpp"
	| "rppb"
	| "remax"
	| "passk"
	| "gae";

export interface AdvGroup {
	/** Short prompt label, e.g. "17 + 25 = ?". */
	prompt: string;
	/** Response lengths in tokens. */
	lengths: number[];
	/** Outcome reward per response. */
	rewards: number[];
	/** Critic values per response token (needed by GAE). */
	values?: number[][];
	/** Reward of the greedy response (needed by ReMax). */
	greedy?: number;
}

export interface AdvBatch {
	groups: AdvGroup[];
	gamma?: number;
	lam?: number;
}

/** One extra column beside the token grid, e.g. the group mean. */
export interface SideColumn {
	title: string;
	values: (number | null)[];
}

export interface AdvStage {
	label: string;
	/** Narration; may contain simple HTML. */
	note: string;
	/** Token grid values (null = token shown blank). Rows = responses. */
	cells: (number | null)[][];
	/** Small text under each token value. */
	subs?: (string | null)[][];
	side: SideColumn[];
	/** Hover readout per token. */
	tips: string[][];
}

export interface AdvResult {
	advantages: number[][];
	stages: AdvStage[];
}

export const estimatorInfo: Record<
	Estimator,
	{ label: string; short: string; needs?: string }
> = {
	grpo: { label: "GRPO", short: "(r − mean) / (std + ε) in the group" },
	drgrpo: { label: "Dr. GRPO", short: "r − mean in the group, no std" },
	rloo: { label: "RLOO", short: "r − mean of the other responses" },
	opo: { label: "OPO", short: "r − length-weighted group mean" },
	rpp: { label: "REINFORCE++", short: "return, whitened over the batch" },
	rppb: {
		label: "REINFORCE++ baseline",
		short: "r − group mean, whitened over the batch",
	},
	remax: { label: "ReMax", short: "r − reward of the greedy answer" },
	passk: { label: "pass@k", short: "only the best answer: r₁ − r₂" },
	gae: { label: "PPO (GAE)", short: "critic values, δ and λ-returns" },
};

const f = (v: number, d = 3) => {
	const r = Math.abs(v) < 0.5 * 10 ** -d ? 0 : v;
	return r.toFixed(d);
};

interface Flat {
	g: number;
	k: number;
	len: number;
	r: number;
}

function flatten(b: AdvBatch): Flat[] {
	const out: Flat[] = [];
	b.groups.forEach((grp, g) => {
		grp.lengths.forEach((len, k) => out.push({ g, k, len, r: grp.rewards[k] }));
	});
	return out;
}

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
/** torch.std: unbiased (n − 1). */
const stdUnbiased = (xs: number[]) => {
	const m = mean(xs);
	return Math.sqrt(
		xs.reduce((a, x) => a + (x - m) ** 2, 0) / Math.max(1, xs.length - 1),
	);
};

/** verl_F.masked_whiten over every valid token: (x − mean) · rsqrt(var_unbiased + 1e-8). */
function whiten(rows: number[][]): { out: number[][]; mu: number; sd: number } {
	const all = rows.flat();
	const n = all.length;
	const mu = all.reduce((a, b) => a + b, 0) / (n + 1e-8);
	let v = all.reduce((a, x) => a + (x - mu) ** 2, 0) / (n + 1e-8);
	v *= n / (n - 1);
	const s = 1 / Math.sqrt(v + 1e-8);
	return {
		out: rows.map((r) => r.map((x) => (x - mu) * s)),
		mu,
		sd: Math.sqrt(v),
	};
}

const blank = (fl: Flat[]) =>
	fl.map((x) => new Array<number | null>(x.len).fill(null));
const fillRow = (fl: Flat[], v: number[]) =>
	fl.map((x, i) => new Array<number>(x.len).fill(v[i]));
const tipsOf = (fl: Flat[], fn: (i: number, t: number) => string) =>
	fl.map((x, i) => Array.from({ length: x.len }, (_, t) => fn(i, t)));

function groupStats(b: AdvBatch, fl: Flat[]) {
	const by = b.groups.map((_, g) =>
		fl.filter((x) => x.g === g).map((x) => x.r),
	);
	const m = by.map((xs) => (xs.length > 1 ? mean(xs) : 0));
	const s = by.map((xs) => (xs.length > 1 ? stdUnbiased(xs) : 1));
	return { by, m, s };
}

const resp = (fl: Flat[], i: number) =>
	`response ${fl[i].k + 1} of prompt ${fl[i].g + 1}`;

export function computeAdvantages(b: AdvBatch, est: Estimator): AdvResult {
	const fl = flatten(b);
	const gamma = b.gamma ?? 1;
	const lam = b.lam ?? 1;
	const scoreCol: SideColumn = { title: "reward", values: fl.map((x) => x.r) };
	const scoreStage: AdvStage = {
		label: "rewards",
		note: "Every response gets one score from the reward function (1 = correct). verl puts it on the last response token and sums the row back into one number, <code>scores = token_level_rewards.sum(-1)</code>.",
		cells: blank(fl),
		side: [scoreCol],
		tips: tipsOf(fl, (i) => `${resp(fl, i)}: reward ${fl[i].r}`),
	};

	if (
		est === "grpo" ||
		est === "drgrpo" ||
		est === "rloo" ||
		est === "opo" ||
		est === "passk"
	) {
		const { by, m, s } = groupStats(b, fl);
		const eps = 1e-6;
		let seqAdv: number[];
		let base: (number | null)[];
		let baseTitle = "group mean";
		let note = "";
		if (est === "grpo") {
			seqAdv = fl.map((x) =>
				by[x.g].length > 1 ? (x.r - m[x.g]) / (s[x.g] + eps) : x.r / (1 + eps),
			);
			base = fl.map((x) => m[x.g]);
			note =
				"Subtract the group mean and divide by the group's standard deviation (torch.std, so n − 1 in the denominator). Answers better than their siblings get a positive advantage; worse ones a negative advantage.";
		} else if (est === "drgrpo") {
			seqAdv = fl.map((x) => x.r - m[x.g]);
			base = fl.map((x) => m[x.g]);
			note =
				"Dr. GRPO keeps only the mean subtraction (<code>norm_adv_by_std_in_grpo=False</code>). Dividing by the std gives prompts that are almost always right or almost always wrong a larger weight; without it every prompt's advantages are in reward units.";
		} else if (est === "rloo") {
			base = fl.map((x, i) => {
				const n = by[x.g].length;
				const others = fl
					.filter((y, j) => y.g === x.g && j !== i)
					.map((y) => y.r);
				return n > 1 ? mean(others) : 0;
			});
			baseTitle = "mean of others";
			seqAdv = fl.map((x) => {
				const n = by[x.g].length;
				return n > 1 ? (x.r * n) / (n - 1) - (m[x.g] * n) / (n - 1) : x.r;
			});
			note =
				"RLOO compares each answer with the mean of the <em>other</em> answers to the same prompt, so its own reward is not in its baseline. verl computes it as n/(n − 1) · (r − mean), which is the same number.";
		} else if (est === "opo") {
			const bsl = b.groups.map((_, g) => {
				const xs = fl.filter((x) => x.g === g);
				if (xs.length < 2) return 0;
				return (
					xs.reduce((a, x) => a + x.len * x.r, 0) /
					xs.reduce((a, x) => a + x.len, 0)
				);
			});
			base = fl.map((x) => bsl[x.g]);
			baseTitle = "length-weighted mean";
			seqAdv = fl.map((x) => x.r - bsl[x.g]);
			note =
				"OPO's baseline weights each sibling's reward by its length, Σ|o|·r / Σ|o|, which is the baseline that minimises gradient variance when the loss sums over tokens.";
		} else {
			seqAdv = fl.map(() => 0);
			base = fl.map(() => null);
			baseTitle = "best − second";
			b.groups.forEach((_, g) => {
				const idx = fl
					.map((x, i) => (x.g === g ? i : -1))
					.filter((i) => i >= 0);
				const sorted = [...idx].sort((p, q) => fl[q].r - fl[p].r || p - q);
				// verl raises for groups of one; the figure leaves them at 0
				if (sorted.length < 2) return;
				const [i1, i2] = sorted;
				let a = fl[i1].r - fl[i2].r;
				a = a / (s[g] + eps);
				seqAdv[i1] = a;
				base[i1] = fl[i2].r;
			});
			note =
				"For pass@k only the best answer in the group matters: it gets (r_max − r_second) / std and every other answer gets 0. When two answers tie for the best, nobody is rewarded.";
		}
		const stages: AdvStage[] = [scoreStage];
		if (est !== "passk") {
			stages.push({
				label:
					est === "rloo"
						? "baseline"
						: est === "opo"
							? "baseline"
							: "group mean",
				note:
					est === "rloo"
						? "For each answer, average the rewards of the other three answers to the same prompt."
						: est === "opo"
							? "Weight each reward by its response length and average within the group."
							: "Collect the rewards of the answers to the same prompt (verl groups them by the prompt's <code>uid</code>) and average them.",
				cells: blank(fl),
				side: [scoreCol, { title: baseTitle, values: base }],
				tips: tipsOf(fl, (i) => `${resp(fl, i)}: baseline ${f(base[i] ?? 0)}`),
			});
		}
		if (est === "grpo" || est === "passk") {
			stages.push({
				label: "group std",
				note: "The standard deviation of each group's rewards, with Bessel's correction (n − 1). A group whose rewards are all equal has std 0: its advantages are all 0 and it teaches nothing.",
				cells: blank(fl),
				side: [
					scoreCol,
					...(est === "grpo" ? [{ title: baseTitle, values: base }] : []),
					{ title: "group std", values: fl.map((x) => s[x.g]) },
				],
				tips: tipsOf(fl, (i) => `${resp(fl, i)}: std ${f(s[fl[i].g])}`),
			});
		}
		const side = [
			scoreCol,
			{ title: baseTitle, values: base },
			...(est === "grpo" || est === "passk"
				? [{ title: "group std", values: fl.map((x) => s[x.g]) }]
				: []),
			{ title: "advantage", values: seqAdv },
		];
		stages.push({
			label: "advantage",
			note,
			cells: blank(fl),
			side,
			tips: tipsOf(fl, (i) => `${resp(fl, i)}: advantage ${f(seqAdv[i])}`),
		});
		const adv = fillRow(fl, seqAdv);
		stages.push({
			label: "every token",
			note: "The one number per answer is copied to every token of that answer (<code>scores.unsqueeze(-1) * response_mask</code>). Every token of a good answer is pushed up by the same amount, whether it was the token that solved the problem or a filler word.",
			cells: adv,
			side,
			tips: tipsOf(fl, (i, t) => {
				const x = fl[i];
				if (est === "grpo")
					return `${resp(fl, i)}, token ${t + 1}: (${x.r} − ${f(m[x.g])}) / (${f(s[x.g])} + 1e-6) = ${f(seqAdv[i])}`;
				if (est === "drgrpo")
					return `${resp(fl, i)}, token ${t + 1}: ${x.r} − ${f(m[x.g])} = ${f(seqAdv[i])}`;
				if (est === "rloo")
					return `${resp(fl, i)}, token ${t + 1}: ${x.r} − ${f(base[i] ?? 0)} (mean of the others) = ${f(seqAdv[i])}`;
				if (est === "opo")
					return `${resp(fl, i)}, token ${t + 1}: ${x.r} − ${f(base[i] ?? 0)} = ${f(seqAdv[i])}`;
				return `${resp(fl, i)}, token ${t + 1}: advantage ${f(seqAdv[i])}`;
			}),
		});
		return { advantages: adv, stages };
	}

	if (est === "rpp" || est === "remax" || est === "rppb") {
		const stages: AdvStage[] = [scoreStage];
		if (est === "rppb") {
			const { m } = groupStats(b, fl);
			const centred = fl.map((x) => x.r - m[x.g]);
			const rows = fillRow(fl, centred);
			stages.push({
				label: "minus group mean",
				note: "First subtract each prompt's mean reward, as in Dr. GRPO, and copy the result to every token.",
				cells: rows,
				side: [
					scoreCol,
					{ title: "group mean", values: fl.map((x) => m[x.g]) },
				],
				tips: tipsOf(
					fl,
					(i) =>
						`${resp(fl, i)}: ${fl[i].r} − ${f(m[fl[i].g])} = ${f(centred[i])}`,
				),
			});
			const w = whiten(rows);
			stages.push({
				label: "whiten batch",
				note: `Then whiten over <em>all tokens in the batch</em>: subtract the token mean ${f(w.mu)} and divide by the token std ${f(w.sd)}. Long answers have more tokens, so they count more in these statistics.`,
				cells: w.out,
				side: [scoreCol],
				tips: tipsOf(
					fl,
					(i, t) =>
						`${resp(fl, i)}, token ${t + 1}: (${f(rows[i][t])} − ${f(w.mu)}) / ${f(w.sd)} = ${f(w.out[i][t])}`,
				),
			});
			return { advantages: w.out, stages };
		}
		// returns: reward on the last token, discounted backwards
		const ret = fl.map((x) =>
			Array.from({ length: x.len }, (_, t) => x.r * gamma ** (x.len - 1 - t)),
		);
		stages.push({
			label: "returns",
			note: `The return of token t is the discounted sum of rewards after it, Σ γ^k r_(t+k). The only reward is at the last token and γ = ${gamma}, so every token's return is the answer's reward.`,
			cells: ret,
			side: [scoreCol],
			tips: tipsOf(
				fl,
				(i, t) => `${resp(fl, i)}, token ${t + 1}: return ${f(ret[i][t])}`,
			),
		});
		if (est === "remax") {
			const g = fl.map((x) => b.groups[x.g].greedy ?? 0);
			const adv = ret.map((r, i) => r.map((v) => v - g[i]));
			stages.push({
				label: "minus greedy",
				note: "ReMax samples one extra, greedy (temperature 0) answer per prompt and uses its reward as the baseline. An answer that does as well as greedy decoding gets 0.",
				cells: adv,
				side: [scoreCol, { title: "greedy reward", values: g }],
				tips: tipsOf(
					fl,
					(i, t) =>
						`${resp(fl, i)}, token ${t + 1}: ${f(ret[i][t])} − ${g[i]} = ${f(adv[i][t])}`,
				),
			});
			return { advantages: adv, stages };
		}
		const w = whiten(ret);
		stages.push({
			label: "whiten batch",
			note: `REINFORCE++ has no per-prompt baseline. It whitens the returns over every token of the whole batch: mean ${f(w.mu)}, std ${f(w.sd)}. A prompt that every answer gets right still produces positive advantages, because the baseline is the batch average.`,
			cells: w.out,
			side: [scoreCol],
			tips: tipsOf(
				fl,
				(i, t) =>
					`${resp(fl, i)}, token ${t + 1}: (${f(ret[i][t])} − ${f(w.mu)}) / ${f(w.sd)} = ${f(w.out[i][t])}`,
			),
		});
		return { advantages: w.out, stages };
	}

	// GAE
	const V = fl.map(
		(x) => b.groups[x.g].values?.[x.k] ?? new Array<number>(x.len).fill(0),
	);
	const delta = fl.map((x, i) =>
		Array.from(
			{ length: x.len },
			(_, t) =>
				(t === x.len - 1 ? x.r : 0) +
				gamma * (t + 1 < x.len ? V[i][t + 1] : 0) -
				V[i][t],
		),
	);
	const raw = fl.map((x, i) => {
		const a = new Array<number>(x.len).fill(0);
		let last = 0;
		for (let t = x.len - 1; t >= 0; t--) {
			last = delta[i][t] + gamma * lam * last;
			a[t] = last;
		}
		return a;
	});
	const subsV = V.map((r) => r.map((v) => `V ${f(v, 2)}`));
	const w = whiten(raw);
	const stages: AdvStage[] = [
		scoreStage,
		{
			label: "values",
			note: "The critic predicts, for every prefix, the reward it expects the answer to end with: V(s_t). These are made-up numbers that drift towards the final reward as the answer is written.",
			cells: V,
			side: [scoreCol],
			tips: tipsOf(
				fl,
				(i, t) => `${resp(fl, i)}, token ${t + 1}: V = ${f(V[i][t], 2)}`,
			),
		},
		{
			label: "TD errors δ",
			note: `δ_t = r_t + γ V(s_(t+1)) − V(s_t): how much better the next state looks than the critic expected. Only the last token has a reward; the value after the last token is 0. γ = ${gamma}.`,
			cells: delta,
			subs: subsV,
			side: [scoreCol],
			tips: tipsOf(fl, (i, t) => {
				const last = t === fl[i].len - 1;
				return `δ_${t + 1} = ${last ? fl[i].r : 0} + ${gamma} × ${last ? "0" : f(V[i][t + 1], 2)} − ${f(V[i][t], 2)} = ${f(delta[i][t])}`;
			}),
		},
		{
			label: "λ-advantage",
			note: `Run backwards from the last token: A_t = δ_t + γλ A_(t+1), with λ = ${lam}. Each token's advantage adds up the surprises after it, discounted by λ per step. This is verl's <code>compute_gae_advantage_return</code> loop.`,
			cells: raw,
			subs: delta.map((r) => r.map((v) => `δ ${f(v, 2)}`)),
			side: [scoreCol],
			tips: tipsOf(fl, (i, t) => {
				const nxt = t + 1 < fl[i].len ? raw[i][t + 1] : 0;
				return `A_${t + 1} = ${f(delta[i][t])} + ${gamma} × ${lam} × ${f(nxt)} = ${f(raw[i][t])}`;
			}),
		},
		{
			label: "whiten",
			note: `verl then whitens the advantages over all tokens in the batch (mean ${f(w.mu)}, std ${f(w.sd)}). The returns A + V, not the whitened advantages, are the critic's regression targets.`,
			cells: w.out,
			subs: raw.map((r, i) => r.map((v, t) => `R ${f(v + V[i][t], 2)}`)),
			side: [scoreCol],
			tips: tipsOf(
				fl,
				(i, t) =>
					`(${f(raw[i][t])} − ${f(w.mu)}) / ${f(w.sd)} = ${f(w.out[i][t])}; return R = A + V = ${f(raw[i][t] + V[i][t])}`,
			),
		},
	];
	return { advantages: w.out, stages };
}

export function batchLayout(b: AdvBatch) {
	const fl = flatten(b);
	return {
		rows: fl.map((x) => ({
			group: x.g,
			k: x.k,
			len: x.len,
			prompt: b.groups[x.g].prompt,
		})),
		maxLen: Math.max(...fl.map((x) => x.len)),
	};
}

export type AggMode =
	| "token-mean"
	| "seq-mean-token-mean"
	| "seq-mean-token-sum"
	| "seq-mean-token-sum-norm";

/**
 * How hard each token's log-probability is pushed by verl's agg_loss for a given loss mode, at
 * ratio 1: the derivative of −loss with respect to log π of that token. `adv` is one advantage
 * per sequence; `horizon` is the padded response length used by seq-mean-token-sum-norm.
 */
export function aggWeights(
	lengths: number[],
	adv: number[],
	mode: AggMode,
	horizon = Math.max(...lengths),
): number[][] {
	const B = lengths.length;
	const N = lengths.reduce((a, b) => a + b, 0);
	return lengths.map((len, i) => {
		const w =
			mode === "token-mean"
				? 1 / N
				: mode === "seq-mean-token-mean"
					? 1 / (B * len)
					: mode === "seq-mean-token-sum"
						? 1 / B
						: 1 / (B * horizon);
		return new Array<number>(len).fill(adv[i] * w);
	});
}

/** Result of the Optimal Token Baseline for one prompt group. */
export interface OtbResult {
	/** Logit-gradient proxy ŵ_t = 1 − 2π(y_t) + Σ_v π(v)² per token. */
	w: number[][];
	/** Realized energy Ŵ_t = Σ_{j ≤ t} ŵ_j per token. */
	W: number[][];
	/** Baseline B_t per position (shared by the group; NaN where no answer is alive). */
	baseline: number[];
	/** Per-token advantage G_t − B_t (outcome reward, so G_t = R for every token). */
	adv: number[][];
	/** Optimal Global Baseline (total-energy weighted) and its per-answer advantage, for comparison. */
	ogbBaseline: number;
	ogbAdv: number[];
}

/**
 * Optimal Token Baseline (Li et al., 2026) for one prompt group with an outcome reward, as verl's
 * compute_optimal_token_baseline_advantage computes it: B_t = Σ_i G_t^i Ŵ_t^i / Σ_i Ŵ_t^i over the
 * answers still alive at position t. With zeroTail, the part of a single longest answer beyond the
 * second-longest gets baseline 0 (verl's handle_zero_tail, on by default).
 */
export function otbAdvantages(
	probs: number[][],
	sumPi2: number[][],
	rewards: number[],
	zeroTail = true,
	epsilon = 1e-8,
): OtbResult {
	const w = probs.map((row, i) => row.map((p, t) => 1 - 2 * p + sumPi2[i][t]));
	const W = w.map((row) => {
		let acc = 0;
		return row.map((x) => {
			acc += x;
			return acc;
		});
	});
	const H = Math.max(...probs.map((r) => r.length));
	const baseline = Array.from({ length: H }, (_, t) => {
		let num = 0;
		let den = 0;
		let alive = 0;
		W.forEach((row, i) => {
			if (t < row.length) {
				num += rewards[i] * row[t];
				den += row[t];
				alive++;
			}
		});
		return alive === 0 ? Number.NaN : num / (den + epsilon);
	});
	const lens = probs.map((r) => r.length);
	const sorted = [...lens].sort((a, b) => a - b);
	const maxLen = sorted[sorted.length - 1];
	const second = sorted.length > 1 ? sorted[sorted.length - 2] : 0;
	const longest =
		lens.filter((l) => l === maxLen).length === 1 ? lens.indexOf(maxLen) : -1;
	const single = probs.length === 1;
	const adv = probs.map((row, i) =>
		row.map((_, t) => {
			if (single) return rewards[i];
			const b =
				zeroTail && i === longest && maxLen > second && t >= second
					? 0
					: baseline[t];
			return rewards[i] - b;
		}),
	);
	const tot = w.map((row) => row.reduce((a, b) => a + b, 0));
	const ogbBaseline =
		tot.reduce((a, x, i) => a + x * rewards[i], 0) /
		tot.reduce((a, b) => a + b, 0);
	return {
		w,
		W,
		baseline,
		adv,
		ogbBaseline,
		ogbAdv: rewards.map((r) => r - ogbBaseline),
	};
}
