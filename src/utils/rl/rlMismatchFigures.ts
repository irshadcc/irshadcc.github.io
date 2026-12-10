// Figure data for the post on train/rollout mismatch and RL-Kernel.
// Source links are pinned: RL-Kernel ea0528a, vLLM v0.16.0 (89a77b1), vime f624df3.
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Message, Participant } from "../payments/sequence";

const RLK =
	"https://github.com/RL-Align/RL-Kernel/blob/ea0528a8762eeac6341f072401c0681bbc605f3e";
const VIME =
	"https://github.com/vllm-project/vime/blob/f624df3f437c92fffa99ec072a20e088e687f476";

const rlk = (path: string, line: number, text: string) =>
	`<a href="${RLK}/${path}#L${line}"><code>${text}</code></a>`;
const vime = (path: string, line: number, text: string) =>
	`<a href="${VIME}/${path}#L${line}"><code>${text}</code></a>`;

// ------------------------------------------------------------------ one RL step
export const rlStepParticipants: Participant[] = [
	{ id: "vime", label: "vime", sub: "orchestrator" },
	{ id: "vllm", label: "vLLM", sub: "rollout engine" },
	{ id: "meg", label: "Megatron", sub: "training engine" },
];

export const rlStepMessages: Message[] = [
	{
		from: "vime",
		to: "vllm",
		label: "load weights θ_k",
		step: "sync",
		phase: "Rollout",
		note: "Both engines must hold the same weight version. vime tracks which version produced which batch; this is the <em>timeline</em> half of the problem.",
	},
	{
		from: "vime",
		to: "vllm",
		label: "prompts",
		step: "prompts",
		note: "A batch of prompts, each to be sampled several times (GRPO groups).",
	},
	{
		from: "vllm",
		to: "vllm",
		label: "decode: sample a_t, keep ℓᴿ = log μ(a_t | h_t)",
		step: "decode",
		note: "vLLM generates one token per step per request with a KV cache, CUDA graphs and whatever batch the scheduler formed. For every sampled token it can return the log-probability it used, <code>ℓᴿ</code>.",
	},
	{
		from: "vllm",
		to: "vime",
		label: "tokens + rollout logprobs",
		step: "return",
		reply: true,
		note: "The responses come back with their rollout logprobs. Rewards and advantages are computed from the tokens.",
	},
	{
		from: "vime",
		to: "meg",
		label: "packed sequences",
		step: "pack",
		phase: "Training",
		note: "Training packs whole sequences (prompt + response) into micro-batches and splits them over tensor- and context-parallel ranks.",
	},
	{
		from: "meg",
		to: "meg",
		label: "forward: ℓᵀ = log q(a_t | h_t) with θ_k",
		step: "rescore",
		note: "One prefill-style forward over every token at once, with different kernels, a different batch, different parallel layout and different reductions from the rollout.",
	},
	{
		from: "meg",
		to: "meg",
		label: "ρ_t = exp(ℓᵀ − ℓᴿ)  (should be 1)",
		step: "ratio",
		tone: 2,
		note: `Same weights, same tokens, so the ratio should be exactly 1 before the first update. In practice it is not: the gap is the train/rollout mismatch. vime chooses the old logprobs at ${vime("vime/backends/megatron_utils/loss.py", 1161, "loss.py:1161")}, rollout or recomputed, and reports the gap as <code>train_rollout_logprob_abs_diff</code> at ${vime("vime/backends/megatron_utils/loss.py", 1349, "loss.py:1349")}.`,
	},
	{
		from: "meg",
		to: "meg",
		label: "clipped loss → backward → θ_{k+1}",
		step: "update",
		note: "The clipped PPO/GRPO objective, gradients and the optimizer step. Any spurious ρ ≠ 1 has already been folded into the gradient.",
	},
	{
		from: "meg",
		to: "vllm",
		label: "new weights θ_{k+1}",
		step: "sync",
		note: "The updated weights are pushed back to the rollout engine and the loop repeats.",
	},
];

// ------------------------------------------------------------------ architecture
export const rlkArchNodes: BoxNode[] = [
	{
		id: "vime",
		label: "vime",
		sub: "timeline: batches, weight versions",
		col: 1,
		row: 0,
		w: 3,
		group: 5,
		note: "Orchestrates rollout and training: which batch belongs to which step, which weight version produced it, when weights are synced. It does not decide any arithmetic.",
	},
	{
		id: "vllm",
		label: "vLLM rollout",
		sub: "paged KV, CUDA graphs",
		col: 0,
		row: 1,
		w: 2,
		group: 0,
		note: `Unchanged scheduler and sampler. At start-up ${rlk("rl_engine/integrations/engines/rollout/vllm/runtime.py", 1071, "_patch_qwen3_strict_model")} replaces the Qwen3 RMSNorm, projection GEMMs and attention; the MLP and selected logprob go through <code>VllmFFNOperator</code> and <code>VllmLogpOperator</code>.`,
	},
	{
		id: "meg",
		label: "Megatron training",
		sub: "TP / CP / SP, packed THD",
		col: 3,
		row: 1,
		w: 2,
		group: 0,
		note: `Unchanged optimizer and schedule. ${rlk("rl_engine/integrations/engines/train/megatron/operators.py", 486, "MegatronFFNOperator")} and its attention and logprob siblings unwrap TE's fused <code>LayerNormLinear</code> and call the same semantic operators as the rollout side.`,
	},
	{
		id: "ops",
		label: "semantic operators + contracts",
		sub: "attention · ffn · logprob · norm",
		col: 1,
		row: 2,
		w: 3,
		group: 2,
		note: "Engines ask for an operator by meaning (<code>rlkernel.ffn.qwen3.deterministic.v1</code>) with a contract: roles, dtype, TP/CP layout, split-KV policy, vocab range. The registry rejects any backend that cannot honour the contract instead of silently falling back.",
	},
	{
		id: "gemm",
		label: "det_gemm",
		sub: "mid-split K tree",
		col: 0,
		row: 3,
		group: 1,
		note: `${rlk("csrc/cuda/gemm/det_gemm_kernel.cu", 96, "k_tree_naive")} and the SM90 TMA + <code>mma.sync</code> kernel: no split-K, BF16 at fixed tree nodes, so a half-K GEMM is exactly one child of the full GEMM.`,
	},
	{
		id: "norm",
		label: "RMSNorm",
		sub: "row-local, one rounding",
		col: 1,
		row: 3,
		group: 1,
		note: `${rlk("csrc/cuda/norm/rmsnorm.cu", 106, "rmsnorm_fwd_kernel")}: one block per row, thread count chosen from the hidden size only, a fixed shared-memory tree and a single BF16 store.`,
	},
	{
		id: "attn",
		label: "attention",
		sub: "FA4, num_splits = 1",
		col: 2,
		row: 3,
		group: 1,
		note: `${rlk("rl_engine/backends/cuda/attention/flash_attn.py", 65, "StrictFlashAttention4Core")} on CUDA; a pinned CK tile on ROCm. Split-KV is part of the contract and must match on both sides.`,
	},
	{
		id: "logp",
		label: "logprob",
		sub: "64 fixed vocab tiles",
		col: 3,
		row: 3,
		group: 1,
		note: `${rlk("rl_engine/reference/logprob/vocab_parallel_logp.py", 194, "_local_tile_stats")} + ${rlk("rl_engine/reference/logprob/vocab_parallel_logp.py", 355, "_merge_tile_partials")}: the TP degree decides who computes which tile, never how tiles are grouped.`,
	},
	{
		id: "coll",
		label: "collectives",
		sub: "IPC fixed tree",
		col: 4,
		row: 3,
		group: 3,
		note: `${rlk("rl_engine/distributed/algorithms/collectives.py", 152, "DeterministicCollective")}: CUDA IPC staging and ${rlk("csrc/cuda/collectives/deterministic_collective.cu", 662, "fixed_tree_reduce")}. NCCL/RCCL only move bytes in the strict path.`,
	},
	{
		id: "hw",
		label: "backends",
		sub: "CUDA SM90 · ROCm gfx942 · Ascend (partial)",
		col: 1,
		row: 4,
		w: 3,
		group: 4,
		note: "Native sources live in <code>csrc/{cuda,rocm,ascend}</code>; Triton kernels shared across devices live in <code>rl_engine/backends/shared/triton</code>.",
	},
];

export const rlkArchEdges: BoxEdge[] = [
	{ from: "vime", to: "vllm" },
	{ from: "vime", to: "meg" },
	{ from: "vllm", to: "ops", label: "adapter" },
	{ from: "meg", to: "ops", label: "adapter" },
	{ from: "ops", to: "gemm" },
	{ from: "ops", to: "norm" },
	{ from: "ops", to: "attn" },
	{ from: "ops", to: "logp" },
	{ from: "ops", to: "coll" },
	{ from: "gemm", to: "hw" },
	{ from: "norm", to: "hw" },
	{ from: "attn", to: "hw" },
	{ from: "logp", to: "hw" },
	{ from: "coll", to: "hw" },
];

// ------------------------------------------------------------------ IPC all-reduce protocol
export const ipcParticipants: Participant[] = [
	{ id: "r0", label: "rank 0", sub: "staging buf 0" },
	{ id: "r1", label: "rank 1", sub: "staging buf 1" },
	{ id: "r2", label: "rank 2", sub: "staging buf 2" },
	{ id: "r3", label: "rank 3", sub: "staging buf 3" },
];

export const ipcMessages: Message[] = [
	{
		from: "r0",
		to: "r0",
		label: "wait: every peer's done_seq ≥ seq",
		step: "reuse?",
		phase: "Stage",
		note: "The staging buffer from the previous call may still be read by a peer. Before overwriting it, each rank waits for every peer's <em>done</em> sequence number (acquire loads at system scope). Every rank does the same; rank 0 is shown.",
	},
	{
		from: "r0",
		to: "r0",
		label: "copy partial → own staging buffer",
		step: "copy",
		note: "The rank copies its BF16 partial (e.g. its row-parallel GEMM output) into its own IPC-mapped buffer. For small messages this copy and the wait are fused into one launch.",
	},
	{
		from: "r0",
		to: "r3",
		label: "publish stage_seq + 1 (release)",
		step: "publish",
		tone: 1,
		note: "A system-scope release store tells every peer that the bytes in this rank's staging buffer are ready.",
	},
	{
		from: "r3",
		to: "r0",
		label: "peers' stage_seq observed (acquire)",
		step: "wait",
		reply: true,
		note: "Each rank spins until all peers have published the same sequence number. No data has been combined yet.",
	},
	{
		from: "r0",
		to: "r0",
		label: "read 4 peer buffers: (b0 + b1) + (b2 + b3)",
		step: "reduce",
		phase: "Reduce",
		tone: 3,
		note: `Each thread reads one element from every peer's buffer through the IPC pointers and evaluates ${rlk("csrc/cuda/collectives/deterministic_collective.cu", 662, "fixed_tree_reduce")}: lower subtree first, BF16 after each add. Every rank evaluates the same expression in the same order, so every rank gets the same bits, and the expression never depends on message size.`,
	},
	{
		from: "r0",
		to: "r3",
		label: "publish done_seq (release)",
		step: "done",
		tone: 1,
		note: "The rank has finished reading its peers' buffers; the next call may overwrite them once every rank has published this.",
	},
];
