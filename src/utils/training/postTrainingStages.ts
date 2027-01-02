// Data for the post-training stage diagram in post-training-data-formats.mdx: which stage reads
// which kind of record, and which tokens of that record receive loss. Layout is drawn by
// BoxDiagram (src/utils/payments/boxDiagram.ts).
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

export const stageNodes: BoxNode[] = [
	{
		id: "pre",
		label: "Pre-trained model",
		sub: "next-token loss",
		col: 0,
		row: 1,
		group: 0,
		note: "Trained on raw documents with the next-token loss on every token. Post-training starts from its weights.",
	},
	{
		id: "sft",
		label: "SFT",
		sub: "prompt + response",
		col: 1,
		row: 1,
		group: 1,
		note: "Cross-entropy on the target tokens only. Llama 2 zeroes the loss on the user's prompt tokens (§3.1). Llama 3 masks the prompt tokens too (§4.1.3), and its targets include rejection-sampled and synthetic answers.",
	},
	{
		id: "rm",
		label: "Reward model",
		sub: "chosen vs rejected",
		col: 2,
		row: 0,
		group: 2,
		note: "Trained on pairs with the loss −log σ(r(x, y<sub>w</sub>) − r(x, y<sub>l</sub>)) (DPO paper, eq. 2). Each pair is one record; no token is predicted, only one scalar is scored per response.",
	},
	{
		id: "dpo",
		label: "DPO",
		sub: "chosen vs rejected",
		col: 2,
		row: 2,
		group: 3,
		note: "Loss on the log-probabilities of both responses under the policy and a frozen reference (DPO paper, eq. 7). Llama 3 drops header and termination tokens from this loss and adds an NLL term on the chosen response.",
	},
	{
		id: "rl",
		label: "RL",
		sub: "prompt, sample, reward",
		col: 3,
		row: 1,
		group: 4,
		note: "The prompt has no target. The policy samples a response, a reward scores it, and only the sampled tokens receive gradient. InstructGPT's step 3 uses PPO with the reward model's score (arXiv 2203.02155).",
	},
];

export const stageEdges: BoxEdge[] = [
	{ from: "pre", to: "sft", label: "init" },
	{ from: "pre", to: "rm", label: "init" },
	{ from: "sft", to: "dpo", label: "init" },
	{ from: "rm", to: "rl", label: "reward" },
	{ from: "sft", to: "rl", label: "init" },
];
