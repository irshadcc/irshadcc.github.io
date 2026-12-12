// Figure data for the post on reinforcement learning for LLMs and its code in verl and miles.
// Numbers come from scratch scripts that call verl's own core_algos.py (commit bb7ae42); the toy
// training curves come from a PyTorch tabular policy (llmRlToyRun.json, 5 seeds).
// Source links are pinned: verl bb7ae42, miles aa39f1d.
import type { LayoutPanel } from "../cute/layoutPanels";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Message, Participant } from "../payments/sequence";
import {
	type AdvBatch,
	type AggMode,
	aggWeights,
	otbAdvantages,
} from "./llmAdvantage";
import toy from "./llmRlToyRun.json";

const VERL =
	"https://github.com/volcengine/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49";
const MILES =
	"https://github.com/radixark/miles/blob/aa39f1daaf6432b8dfc8c91d1db40d6b83ab7e59";
const v = (path: string, line: number, text: string) =>
	`<a href="${VERL}/${path}#L${line}"><code>${text}</code></a>`;
const m = (path: string, line: number, text: string) =>
	`<a href="${MILES}/${path}#L${line}"><code>${text}</code></a>`;

// ------------------------------------------------------------------ the running batch
// Two prompts, four sampled answers each. Lengths in tokens, reward 1 = correct. Critic values
// are made up: they start at the prompt's prior (0.3, 0.7) and drift towards the final reward.
export const advBatch: AdvBatch = {
	gamma: 1,
	lam: 0.95,
	groups: [
		{
			prompt: "P1: 17 × 24 = ?",
			lengths: [3, 5, 4, 6],
			rewards: [1, 0, 0, 0],
			greedy: 0,
			values: [
				[0.3, 0.58, 0.86],
				[0.3, 0.24, 0.18, 0.12, 0.06],
				[0.3, 0.22, 0.14, 0.06],
				[0.3, 0.25, 0.2, 0.16, 0.11, 0.06],
			],
		},
		{
			prompt: "P2: 3 + 4 × 2 = ?",
			lengths: [4, 2, 5, 3],
			rewards: [1, 1, 0, 1],
			greedy: 1,
			values: [
				[0.7, 0.78, 0.86, 0.94],
				[0.7, 0.94],
				[0.7, 0.56, 0.42, 0.28, 0.14],
				[0.7, 0.82, 0.94],
			],
		},
	],
};

const lengths = advBatch.groups.flatMap((g) => g.lengths);
/** GRPO advantages of the running batch (verl, std with n − 1). */
export const grpoAdv = [1.5, -0.5, -0.5, -0.5, 0.5, 0.5, -1.5, 0.5];

const aggModes: { mode: AggMode; tab: string; caption: string }[] = [
	{
		mode: "token-mean",
		tab: "token-mean",
		caption:
			"token-mean: every token weighs 1 / (all 32 tokens); verl's default, DAPO's choice",
	},
	{
		mode: "seq-mean-token-mean",
		tab: "seq-mean-token-mean",
		caption:
			"seq-mean-token-mean: average within an answer, then over answers (original GRPO, GSPO)",
	},
	{
		mode: "seq-mean-token-sum-norm",
		tab: "seq-mean-token-sum-norm",
		caption:
			"seq-mean-token-sum-norm: sum within an answer, divide by B × 6 (Dr. GRPO)",
	},
];

/** Per-token push on log π (×100) under verl's agg_loss modes, for the GRPO advantages. */
export const aggPanels: LayoutPanel[] = aggModes.map(
	({ mode, tab, caption }) => {
		const w = aggWeights(lengths, grpoAdv, mode, 6);
		const H = 6;
		const cells = w.map((row) =>
			Array.from({ length: H }, (_, t) =>
				t < row.length ? (row[t] * 100).toFixed(2) : "",
			),
		);
		const groups = w.map((row) =>
			Array.from({ length: H }, (_, t) =>
				t < row.length ? (row[t] > 0 ? "pushed up" : "pushed down") : null,
			),
		);
		const tips = w.map((row, i) =>
			Array.from({ length: H }, (_, t) =>
				t < row.length
					? `answer ${i + 1} (${lengths[i]} tokens, A = ${grpoAdv[i]}): token ${t + 1} gets ${(row[t] * 100).toFixed(2)} × 10⁻²; whole answer ${(row[t] * row.length * 100).toFixed(2)} × 10⁻²`
					: "padding",
			),
		);
		return {
			tab,
			caption,
			rowHeads: lengths.map(
				(L, i) =>
					`${i < 4 ? "P1" : "P2"}·${(i % 4) + 1} (A ${grpoAdv[i] > 0 ? "+" : ""}${grpoAdv[i]})`,
			),
			colHeads: Array.from({ length: H }, (_, t) => `t${t + 1}`),
			cells,
			groups,
			groupHues: { "pushed up": 150, "pushed down": 25 },
			tips,
			rowTitle: "answer",
			colTitle: "token",
			note: "Values are ∂(−loss)/∂ log π × 100 at ratio 1. Hover a token.",
		};
	},
);

// ------------------------------------------------------------------ Optimal Token Baseline
// Prompt P2 of the running batch with made-up token probabilities. The rest of each token's
// probability mass is assumed split evenly over two other tokens, so Σπ² = p² + (1 − p)² / 2
// and ŵ = 1.5 (1 − p)². Numbers checked against verl's compute_optimal_token_baseline_advantage.
export const otbProbs = [
	[0.9, 0.6, 0.95, 0.85],
	[0.7, 0.9],
	[0.3, 0.5, 0.4, 0.8, 0.6],
	[0.9, 0.95, 0.7],
];
export const otbRewards = [1, 1, 0, 1];
const otbSumPi2 = otbProbs.map((r) => r.map((p) => p * p + (1 - p) ** 2 / 2));
export const otb = otbAdvantages(otbProbs, otbSumPi2, otbRewards);

const otbH = 5;
const otbRows = otbProbs.map((_, i) => `P2·${i + 1} (R ${otbRewards[i]})`);
const otbGrid = (
	f: (i: number, t: number) => number,
	group: (i: number, t: number, v: number) => string,
	tip: (i: number, t: number, v: number) => string,
	digits = 3,
) => {
	const cell = (i: number, t: number) => t < otbProbs[i].length;
	return {
		cells: otbProbs.map((_, i) =>
			Array.from({ length: otbH }, (_, t) =>
				cell(i, t) ? f(i, t).toFixed(digits) : "",
			),
		),
		groups: otbProbs.map((_, i) =>
			Array.from({ length: otbH }, (_, t) =>
				cell(i, t) ? group(i, t, f(i, t)) : null,
			),
		),
		subs: otbProbs.map((r, i) =>
			Array.from({ length: otbH }, (_, t) =>
				cell(i, t) ? `π ${r[t].toFixed(2)}` : "",
			),
		),
		tips: otbProbs.map((_, i) =>
			Array.from({ length: otbH }, (_, t) =>
				cell(i, t) ? tip(i, t, f(i, t)) : "finished: drops out of the baseline",
			),
		),
	};
};
const sign = (v: number) =>
	v > 0 ? "pushed up" : v < 0 ? "pushed down" : "zero";
const otbHues = { energy: 285, "pushed up": 150, "pushed down": 25, zero: 250 };
const otbBase = {
	rowHeads: otbRows,
	colHeads: Array.from({ length: otbH }, (_, t) => `t${t + 1}`),
	rowTitle: "answer",
	colTitle: "token",
	groupHues: otbHues,
};
const f3 = (v: number) => v.toFixed(3);
export const otbPanels: LayoutPanel[] = [
	{
		...otbBase,
		tab: "1. energy ŵ",
		caption: "ŵ_t = 1 − 2π(y_t) + Σπ²: confident tokens carry almost no energy",
		...otbGrid(
			(i, t) => otb.w[i][t],
			() => "energy",
			(i, t, v) =>
				`P2·${i + 1} token ${t + 1}: π = ${otbProbs[i][t]}, Σπ² = ${f3(otbSumPi2[i][t])}, ŵ = 1 − 2·${otbProbs[i][t]} + ${f3(otbSumPi2[i][t])} = ${f3(v)}`,
		),
		note: "The wrong answer (row 3) was written with low-probability tokens, so it has high energy. Hover a token.",
	},
	{
		...otbBase,
		tab: "2. realized energy Ŵ",
		caption: "Ŵ_t = ŵ_1 + … + ŵ_t: the gradient noise accumulated so far",
		...otbGrid(
			(i, t) => otb.W[i][t],
			() => "energy",
			(i, t, v) =>
				`P2·${i + 1}: Ŵ_${t + 1} = ${t === 0 ? "" : `Ŵ_${t} ${f3(otb.W[i][t - 1])} + `}ŵ_${t + 1} ${f3(otb.w[i][t])} = ${f3(v)}`,
		),
		note: "Each answer's weight at position t is its realized energy. Hover a token.",
	},
	{
		...otbBase,
		tab: "3. baseline B_t",
		caption: "B_t = Σ R·Ŵ_t / Σ Ŵ_t over the answers still writing at t",
		...otbGrid(
			(_, t) => otb.baseline[t],
			() => "energy",
			(_, t, v) => {
				const alive = otbProbs
					.map((r, i) => (t < r.length ? i : -1))
					.filter((i) => i >= 0);
				const num = alive
					.map((i) => `${otbRewards[i]}·${f3(otb.W[i][t])}`)
					.join(" + ");
				const den = alive.map((i) => f3(otb.W[i][t])).join(" + ");
				return `B_${t + 1} = (${num}) / (${den}) = ${f3(v)}`;
			},
		),
		note: "Three of four answers are correct (mean 0.75), but the baseline is near 0.2: the high-energy wrong answer dominates the weighted average.",
	},
	{
		...otbBase,
		tab: "4. OTB advantage",
		caption: "A_t = R − B_t: a different advantage for every token",
		...otbGrid(
			(i, t) => otb.adv[i][t],
			(_, __, v) => sign(v),
			(i, t, v) =>
				`P2·${i + 1} token ${t + 1}: ${otbRewards[i]} − ${f3(otb.baseline[t])} = ${f3(v)}${i === 2 && t === 4 ? " (only answer left; verl's zero-tail rule sets B = 0)" : ""}`,
		),
		note: "Correct answers get about +0.8, the noisy wrong answer only about −0.2.",
	},
	{
		...otbBase,
		tab: "5. compare: OGB and group mean",
		caption: "OGB: one baseline from total energy; Dr. GRPO: R − mean(R)",
		...otbGrid(
			(i) => otb.ogbAdv[i],
			(_, __, v) => sign(v),
			(i, _t, v) =>
				`P2·${i + 1}: OGB ${otbRewards[i]} − ${f3(otb.ogbBaseline)} = ${f3(v)}; group mean ${otbRewards[i]} − 0.75 = ${(otbRewards[i] - 0.75).toFixed(2)}`,
		),
		note: `OGB baseline ${f3(otb.ogbBaseline)} for every token. A plain mean baseline would give +0.25 and −0.75: it pushes hardest on the noisiest answer.`,
	},
];

// ------------------------------------------------------------------ toy training run
interface ToyAlgo {
	reward: number[];
	entropy: number[];
	zeroFrac: number[];
	generated: number[];
	length: number[];
	finalEval: number;
}
export const toyRun = toy as {
	steps: number;
	seeds: number;
	algos: Record<string, ToyAlgo>;
};
const toyAt = (name: string, key: keyof Omit<ToyAlgo, "finalEval">) => {
	const xs = toyRun.algos[name][key];
	return (x: number) =>
		xs[Math.max(0, Math.min(xs.length - 1, Math.round(x) - 1))];
};
export const toySteps = () =>
	Array.from({ length: toyRun.steps }, (_, i) => i + 1);
export const toySeries = (
	names: string[],
	key: keyof Omit<ToyAlgo, "finalEval">,
) => names.map((name) => ({ name, fn: toyAt(name, key) }));
/** Reward against responses generated (thousands), by linear interpolation. */
export const toyByGenerated = (names: string[]) =>
	names.map((name) => {
		const a = toyRun.algos[name];
		const g = a.generated.map((x) => x / 1000);
		return {
			name,
			fn: (x: number) => {
				if (x <= g[0]) return a.reward[0];
				if (x >= g[g.length - 1]) return Number.NaN;
				let i = 1;
				while (g[i] < x) i++;
				const t = (x - g[i - 1]) / (g[i] - g[i - 1]);
				return a.reward[i - 1] + t * (a.reward[i] - a.reward[i - 1]);
			},
		};
	});

// ------------------------------------------------------------------ verl architecture
export const verlNodes: BoxNode[] = [
	{
		id: "ctl",
		label: "PPOTrainer (single controller)",
		sub: "one Python process drives the loop",
		col: 1,
		row: 0,
		w: 3,
		group: 5,
		note: `The whole algorithm is ordinary sequential Python in one Ray actor: ${v("verl/trainer/main_ppo.py", 119, "TaskRunnerV1")} builds the trainer and calls ${v("verl/trainer/ppo/v1/trainer_base.py", 482, "fit")}, whose ${v("verl/trainer/ppo/v1/trainer_base.py", 677, "_step_once")} reads like the algorithm on paper. Heavy work is a method call on a worker group; verl calls this design <em>HybridFlow</em>: a single controller for the control flow, many SPMD workers for the computation.`,
	},
	{
		id: "loader",
		label: "StreamingDataloader",
		sub: "prompts → rollout, replay, DAPO filter",
		col: 0,
		row: 1,
		w: 2,
		group: 1,
		note: `A Ray actor that owns the dataset. It sends prompts to the rollout servers, collects finished trajectories and hands the trainer a batch of keys. With DAPO's <code>filter_groups</code> it evicts groups whose rewards all agree (${v("verl/trainer/ppo/v1/streaming_dataloader.py", 604, "_dapo_filtered_keys")}) and keeps sampling until the batch is full.`,
	},
	{
		id: "tq",
		label: "TransferQueue",
		sub: "data plane: tensors by key",
		col: 2,
		row: 1,
		w: 1,
		group: 3,
		note: "Tensors do not travel through the controller. Rollouts, log-probs, values and advantages are written to and read from a distributed key–value store; the controller passes only <code>KVBatchMeta</code> (keys and tags).",
	},
	{
		id: "reward",
		label: "RewardLoopManager",
		sub: "rule-based or model reward",
		col: 3,
		row: 1,
		w: 2,
		group: 1,
		note: "Scores finished responses: a rule (math answer checker, unit tests) or a reward model on its own GPUs. Scores land in TransferQueue as <code>rm_scores</code>.",
	},
	{
		id: "rollout",
		label: "Rollout replicas",
		sub: "vLLM / SGLang servers",
		col: 0,
		row: 2,
		w: 2,
		group: 0,
		note: "Inference engines behind an <code>LLMServerManager</code>. In the default <em>hybrid</em> layout they sit on the same GPUs as the training workers and are put to sleep (weights and KV cache freed) while training runs.",
	},
	{
		id: "actor",
		label: "ActorRolloutRef workers",
		sub: "FSDP / Megatron engine",
		col: 2,
		row: 2,
		w: 2,
		group: 2,
		note: `One process per GPU (${v("verl/workers/engine_workers.py", 490, "ActorRolloutRefWorker")}). Methods marked with ${v("verl/single_controller/base/decorator.py", 473, "@register")} are callable from the controller: <code>compute_log_prob</code>, <code>compute_ref_log_prob</code>, <code>update_actor</code>. The decorator's dispatch mode splits the batch over data-parallel ranks and gathers the results.`,
	},
	{
		id: "critic",
		label: "Critic workers",
		sub: "value model (PPO only)",
		col: 4,
		row: 2,
		w: 1,
		group: 2,
		note: "A second model of the same size with a scalar head. Only created when the advantage estimator needs it (GAE).",
	},
	{
		id: "ckpt",
		label: "CheckpointEngineManager",
		sub: "weights: trainer → rollout",
		col: 1,
		row: 3,
		w: 2,
		group: 4,
		note: `After each update the new weights are pushed to the rollout engines (${v("verl/checkpoint_engine/base.py", 736, "update_weights")}): in place through CUDA IPC when they share GPUs, over NCCL, NIXL or Mooncake when they do not.`,
	},
];
export const verlEdges: BoxEdge[] = [
	{ from: "ctl", to: "loader", label: "sample" },
	{ from: "loader", to: "rollout", label: "prompts × n" },
	{ from: "rollout", to: "tq", label: "trajectories" },
	{ from: "reward", to: "tq", label: "scores" },
	{ from: "ctl", to: "actor", label: "RPC" },
	{ from: "ctl", to: "critic", label: "RPC" },
	{ from: "actor", to: "tq", both: true },
	{ from: "actor", to: "ckpt", label: "new θ" },
	{ from: "ckpt", to: "rollout", label: "load" },
];

export const verlStepParticipants: Participant[] = [
	{ id: "ctl", label: "PPOTrainer", sub: "controller" },
	{ id: "loader", label: "Dataloader", sub: "Ray actor" },
	{ id: "rollout", label: "Rollout", sub: "vLLM / SGLang" },
	{ id: "actor", label: "Actor WG", sub: "FSDP / Megatron" },
	{ id: "critic", label: "Critic WG", sub: "PPO only" },
];
const tb = "verl/trainer/ppo/v1/trainer_base.py";
export const verlStepMessages: Message[] = [
	{
		from: "ctl",
		to: "loader",
		label: "sample(step, batch_size)",
		step: "sample",
		phase: "Rollout",
		note: `Step 1 of ${v(tb, 677, "_step_once")}. The controller asks for <code>train_batch_size</code> prompts' worth of finished trajectories.`,
	},
	{
		from: "loader",
		to: "rollout",
		label: "generate n answers per prompt",
		step: "generate",
		note: "Each prompt is sent <code>rollout.n</code> times (the group size G). The engine returns tokens and, if asked, the log-probability of each sampled token under the rollout engine (<code>rollout_log_probs</code>). Rewards are computed as trajectories finish.",
	},
	{
		from: "loader",
		to: "ctl",
		label: "batch keys",
		step: "keys",
		reply: true,
		note: "The controller gets only keys; tensors stay in TransferQueue. With DAPO filtering, groups whose rewards all agree were already dropped and replaced.",
	},
	{
		from: "ctl",
		to: "rollout",
		label: "sleep_replicas()",
		step: "sleep",
		tone: 1,
		note: `In ${v("verl/trainer/ppo/v1/trainer_sync.py", 25, "PPOTrainerSync")} the engines free their weights and KV cache so the training engine can use the memory.`,
	},
	{
		from: "ctl",
		to: "actor",
		label: "compute_log_prob → old_log_probs",
		step: "old logp",
		phase: "Score",
		note: `${v(tb, 1660, "_compute_old_log_prob")}: one forward pass of the current weights over every response gives log π_old for each token, plus entropy. In <em>bypass</em> mode verl reuses <code>rollout_log_probs</code> instead.`,
	},
	{
		from: "ctl",
		to: "actor",
		label: "compute_ref_log_prob",
		step: "ref logp",
		note: "Only if a KL term is used. The frozen reference policy scores the same tokens. With LoRA the reference is the base model with the adapter turned off, in the same worker.",
	},
	{
		from: "ctl",
		to: "critic",
		label: "infer_batch → values",
		step: "values",
		note: "Only for PPO with GAE: the critic predicts V(s_t) for every response token.",
	},
	{
		from: "ctl",
		to: "ctl",
		label: "advantages (core_algos)",
		step: "advantage",
		phase: "Advantage",
		tone: 2,
		note: `${v(tb, 1769, "_compute_advantage")} runs on the controller: optional KL penalty in the reward, then the registered estimator, e.g. ${v("verl/trainer/ppo/core_algos.py", 268, "compute_grpo_outcome_advantage")} or ${v("verl/trainer/ppo/core_algos.py", 216, "compute_gae_advantage_return")}.`,
	},
	{
		from: "ctl",
		to: "critic",
		label: "train_mini_batch (value loss)",
		step: "critic",
		phase: "Update",
		note: `PPO only: regress values on the returns with ${v("verl/trainer/ppo/core_algos.py", 2152, "compute_value_loss")}.`,
	},
	{
		from: "ctl",
		to: "actor",
		label: "update_actor → ppo_loss",
		step: "actor",
		tone: 2,
		note: `${v(tb, 1859, "_update_actor")} → ${v("verl/workers/engine_workers.py", 283, "train_mini_batch")}: split into <code>ppo_mini_batch_size</code> mini-batches, run <code>ppo_epochs</code> passes, one optimizer step per mini-batch. Each micro-batch's loss is ${v("verl/workers/utils/losses.py", 57, "ppo_loss")}.`,
	},
	{
		from: "ctl",
		to: "rollout",
		label: "update_weights(step)",
		step: "sync",
		phase: "Sync",
		tone: 1,
		note: "<code>on_step_end</code> wakes the engines and copies the new weights into them. The next step's rollouts come from the updated policy.",
	},
];

// ------------------------------------------------------------------ miles architecture
export const milesNodes: BoxNode[] = [
	{
		id: "drv",
		label: "train.py (driver)",
		sub: "asyncio loop over rollout_id",
		col: 1,
		row: 0,
		w: 3,
		group: 5,
		note: `The loop at ${m("train.py", 112, "train.py:112")}: get a rollout, train the actor (and critic), save, push weights. ${m("train_async.py", 1, "train_async.py")} overlaps the next rollout with the current training step.`,
	},
	{
		id: "exec",
		label: "RolloutExecutor",
		sub: "data source, generate, reward, filter",
		col: 0,
		row: 1,
		w: 2,
		group: 1,
		note: `Pulls prompts, calls the rollout function (default ${m("miles/rollout/sglang_rollout.py", 497, "generate_rollout_async")}), scores answers, applies dynamic-sampling filters and turns samples into train data, including GRPO's group normalisation in ${m("miles/ray/rollout/train_data_conversion.py", 385, "_post_process_rewards")}.`,
	},
	{
		id: "ctl",
		label: "InferenceController",
		sub: "engine fleet: onload, offload, weights",
		col: 3,
		row: 1,
		w: 2,
		group: 4,
		note: "Owns the SGLang engines' life cycle: prepare for rollout, offload weights / KV cache / CUDA graphs while training runs (colocated mode), and open and close weight-update sessions.",
	},
	{
		id: "router",
		label: "Router",
		sub: "spreads requests",
		col: 0,
		row: 2,
		w: 1,
		group: 0,
		note: "Every <code>/generate</code> request goes through a router that load-balances across engines and keeps per-request metadata (for example routed experts for Rollout Routing Replay).",
	},
	{
		id: "sgl",
		label: "SGLang engines",
		sub: "token-in, token-out + logprobs",
		col: 1,
		row: 2,
		w: 1,
		group: 0,
		note: "Generate with <code>return_logprob: True</code>, so each sampled token comes back with its rollout log-probability. Token IDs, not text, go to training (no re-tokenisation).",
	},
	{
		id: "actor",
		label: "Megatron actor",
		sub: "RayTrainGroup, TP/PP/CP/EP",
		col: 3,
		row: 2,
		w: 1,
		group: 2,
		note: `${m("miles/backends/megatron_utils/actor.py", 783, "_train_actor")}: reference and old log-probs, advantages, then Megatron's training loop with ${m("miles/backends/training_utils/loss/hub/losses.py", 81, "policy_loss_function")}. The reference model is not a separate worker: its weights are kept on the CPU and swapped into the same model (${m("miles/backends/megatron_utils/actor.py", 822, '_switch_model("ref")')}).`,
	},
	{
		id: "critic",
		label: "Megatron critic",
		sub: "--use-critic (PPO)",
		col: 4,
		row: 2,
		w: 1,
		group: 2,
		note: "Only for <code>--advantage-estimator ppo</code>: it trains first and ships its values to the actor through the object store.",
	},
	{
		id: "wt",
		label: "Weight transfer",
		sub: "CUDA IPC · NCCL broadcast · P2P RDMA",
		col: 1,
		row: 3,
		w: 3,
		group: 3,
		note: `${m("miles/backends/training_utils/weight_update/protocol.py", 80, "get_weight_transfer_protocol")}: colocated runs pass CUDA IPC handles to engines on the same GPU; disaggregated runs broadcast over NCCL from DP = TP = 0 of each pipeline stage, or use P2P RDMA.`,
	},
];
export const milesEdges: BoxEdge[] = [
	{ from: "drv", to: "exec", label: "get(rollout_id)" },
	{ from: "drv", to: "ctl", label: "offload / onload" },
	{ from: "exec", to: "router", label: "/generate" },
	{ from: "router", to: "sgl" },
	{ from: "ctl", to: "sgl", label: "manage" },
	{ from: "drv", to: "actor", label: "train" },
	{ from: "critic", to: "actor", label: "values" },
	{ from: "actor", to: "wt", label: "new θ" },
	{ from: "wt", to: "sgl", label: "load" },
];

export const milesStepParticipants: Participant[] = [
	{ id: "drv", label: "train.py", sub: "driver" },
	{ id: "exec", label: "RolloutExecutor", sub: "Ray actor" },
	{ id: "sgl", label: "SGLang", sub: "router + engines" },
	{ id: "actor", label: "Megatron actor", sub: "RayTrainGroup" },
];
export const milesStepMessages: Message[] = [
	{
		from: "drv",
		to: "exec",
		label: "get(rollout_id)",
		step: "rollout",
		phase: "Rollout",
		note: `${m("train.py", 112, "train.py:112")}: one iteration per <code>rollout_id</code>. A rollout is <code>rollout_batch_size</code> prompts × <code>n_samples_per_prompt</code> answers.`,
	},
	{
		from: "exec",
		to: "sgl",
		label: "POST /generate, return_logprob",
		step: "generate",
		note: `${m("miles/rollout/sglang_rollout.py", 164, "generate")} sends token IDs to the router. Groups are submitted in over-sampled batches so filtered groups can be replaced.`,
	},
	{
		from: "sgl",
		to: "exec",
		label: "tokens + rollout log-probs",
		step: "answers",
		reply: true,
		note: "Each sample comes back with its response tokens and per-token rollout log-probabilities.",
	},
	{
		from: "exec",
		to: "exec",
		label: "reward, filter, normalise",
		step: "reward",
		tone: 2,
		note: `Score each answer; drop groups with zero reward std if ${m("miles/rollout/filter_hub/common_filters.py", 105, "apply_reward_nonzero_std_filter")} is the dynamic filter; then ${m("miles/ray/rollout/train_data_conversion.py", 334, "_normalize_rewards_by_rollout")} subtracts the group mean and divides by the std (GRPO/GSPO). The advantage is ready before training starts.`,
	},
	{
		from: "exec",
		to: "drv",
		label: "rollout data (object refs)",
		step: "data",
		reply: true,
		note: "Train data is split by data-parallel rank and handed over as object-store references.",
	},
	{
		from: "drv",
		to: "sgl",
		label: "offload weights / KV cache",
		step: "offload",
		tone: 1,
		note: "In colocated mode the engines release GPU memory (CUDA graphs, KV cache, optionally weights) before Megatron wakes up.",
	},
	{
		from: "drv",
		to: "actor",
		label: "train(rollout_id, data)",
		step: "train",
		phase: "Train",
		note: `${m("miles/backends/megatron_utils/actor.py", 783, "_train_actor")} on every Megatron rank.`,
	},
	{
		from: "actor",
		to: "actor",
		label: "ref weights → ref_log_probs",
		step: "ref",
		note: "Swap the CPU-backed reference weights into the model, run a forward-only pass, swap the actor back.",
	},
	{
		from: "actor",
		to: "actor",
		label: "forward → log_probs (π_old)",
		step: "old logp",
		note: "Recompute the old log-probs with the training engine, unless <code>--use-rollout-logprobs</code> uses SGLang's numbers instead.",
	},
	{
		from: "actor",
		to: "actor",
		label: "compute_advantages_and_returns",
		step: "advantage",
		tone: 2,
		note: `${m("miles/backends/training_utils/loss/objective.py", 47, "compute_advantages_and_returns")}: KL per token, then the estimator. For GRPO it only broadcasts the normalised reward to every token (${m("miles/backends/training_utils/loss/hub/math_utils.py", 552, "get_grpo_returns")}).`,
	},
	{
		from: "actor",
		to: "actor",
		label: "policy_loss_function, optimizer step",
		step: "update",
		tone: 2,
		note: `Megatron's pipeline schedule calls ${m("miles/backends/training_utils/loss/objective.py", 159, "loss_function")} per micro-batch: clipped loss (${m("miles/backends/training_utils/loss/hub/math_utils.py", 255, "compute_policy_loss")}), optional TIS / OPSM, entropy and KL terms, then rescaling for gradient accumulation.`,
	},
	{
		from: "drv",
		to: "sgl",
		label: "update_weights",
		step: "sync",
		phase: "Sync",
		tone: 1,
		note: `${m("miles/ray/placement_group.py", 434, "update_weights")}: open a session on the engines, stream the new weights in buckets, check and close. The next rollout samples from the new policy.`,
	},
];
