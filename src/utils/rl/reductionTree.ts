// Reduction trees for ReductionTree.astro: one dot product of K = 256 BF16 products, cut into
// eight 32-product chunks, summed by the schemes a training engine, a rollout engine and
// RL-Kernel use. FP32 adds go through Math.fround and BF16 rounding is round-to-nearest-even on
// the top 16 bits of the FP32 pattern (what __float2bfloat16 does), so every node value is the
// exact bit pattern the scheme would produce. Checked against a NumPy emulation of the same
// schemes (post scratch script, seed 23): ring -1.578125, one-stage -1.5859375, tree -1.59375.

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);

export const fp32 = (x: number): number => Math.fround(x);

export function bf16(x: number): number {
	f32buf[0] = x;
	const u = u32buf[0];
	const lsb = (u >>> 16) & 1;
	u32buf[0] = ((u + 0x7fff + lsb) & 0xffff0000) >>> 0;
	return f32buf[0];
}

export function bits(x: number, kind: "bf16" | "fp32"): string {
	f32buf[0] = x;
	const u = u32buf[0];
	return kind === "bf16"
		? `0x${(u >>> 16).toString(16).padStart(4, "0")}`
		: `0x${u.toString(16).padStart(8, "0")}`;
}

const addF = (a: number, b: number) => fp32(fp32(a) + fp32(b));
const addB = (a: number, b: number) => bf16(fp32(a) + fp32(b));

export type ModeId =
	| "megatron-ring"
	| "vllm-1stage"
	| "rlk-tp1"
	| "rlk-tp2"
	| "rlk-tp4"
	| "rlk-tp8";

export interface TreeNode {
	id: string;
	x: number;
	y: number;
	value: number;
	kind: "bf16" | "fp32";
	/** Rank that computes this node; null = computed by the collective. */
	rank: number | null;
	/** Text under the value, e.g. "r1 + r2". */
	label: string;
}

export interface TreeEdge {
	from: string;
	to: string;
}

export interface TreeMode {
	id: ModeId;
	label: string;
	summary: string;
	nodes: TreeNode[];
	edges: TreeEdge[];
	result: number;
	expression: string;
}

/** FP32 sums of 32 BF16 products each (seed 23 of the scratch search). */
export const exampleChunks: readonly number[] = [
	-0.28165769577026367, -0.25330978631973267, -0.1418513059616089,
	0.28430286049842834, -0.7112689018249512, 0.6193708777427673,
	-0.8030468225479126, -0.30121588706970215,
];

export const WIDTH = 640;
export const HEIGHT = 330;
const LEAF_Y = 290;
const LEVEL_DY = 62;
const leafX = (i: number) => 50 + i * ((WIDTH - 100) / 7);

function leaves(
	chunks: readonly number[],
	kind: "bf16" | "fp32",
	owner: (i: number) => number,
): TreeNode[] {
	return chunks.map((c, i) => ({
		id: `c${i}`,
		x: leafX(i),
		y: LEAF_Y,
		value: kind === "bf16" ? bf16(c) : fp32(c),
		kind,
		rank: owner(i),
		label: `k ${i * 32}–${i * 32 + 31}`,
	}));
}

/** Native TP = 4 rank partials: each rank's local GEMM adds its two chunks in FP32, then rounds. */
function rankPartials(chunks: readonly number[]): {
	nodes: TreeNode[];
	edges: TreeEdge[];
} {
	const nodes: TreeNode[] = [];
	const edges: TreeEdge[] = [];
	for (let r = 0; r < 4; r++) {
		nodes.push({
			id: `r${r}`,
			x: (leafX(2 * r) + leafX(2 * r + 1)) / 2,
			y: LEAF_Y - LEVEL_DY,
			value: bf16(addF(chunks[2 * r], chunks[2 * r + 1])),
			kind: "bf16",
			rank: r,
			label: `rank ${r} partial`,
		});
		edges.push(
			{ from: `c${2 * r}`, to: `r${r}` },
			{ from: `c${2 * r + 1}`, to: `r${r}` },
		);
	}
	return { nodes, edges };
}

function megatronRing(chunks: readonly number[]): TreeMode {
	const base = leaves(chunks, "fp32", (i) => i >> 1);
	const { nodes, edges } = rankPartials(chunks);
	// The chunk owned by rank 0: the ring starts at rank 1 and adds one rank per hop,
	// storing BF16 between hops.
	const order = [1, 2, 3, 0];
	let acc = nodes[order[0]].value;
	let prev = `r${order[0]}`;
	let name = "r1";
	const chain: TreeNode[] = [];
	for (let h = 1; h < 4; h++) {
		const r = order[h];
		acc = addB(acc, nodes[r].value);
		name = `(${name} + r${r})`;
		const id = `h${h}`;
		chain.push({
			id,
			x: 140 + h * 120,
			y: LEAF_Y - LEVEL_DY * (1 + h),
			value: acc,
			kind: "bf16",
			rank: null,
			label: `hop ${h}: + r${r}`,
		});
		edges.push({ from: prev, to: id }, { from: `r${r}`, to: id });
		prev = id;
	}
	return {
		id: "megatron-ring",
		label: "Training: NCCL ring, TP = 4",
		summary:
			"Megatron's row-parallel layer hands the four BF16 partials to NCCL. A ring adds one rank per hop and stores BF16 between hops; for the chunk owned by rank 0 the order is r1, r2, r3, r0.",
		nodes: [...base, ...nodes, ...chain],
		edges,
		result: acc,
		expression: `${name}  [bf16 after every hop]`,
	};
}

function vllmOneStage(chunks: readonly number[]): TreeMode {
	const base = leaves(chunks, "fp32", (i) => i >> 1);
	const { nodes, edges } = rankPartials(chunks);
	let acc = fp32(nodes[0].value);
	let prev = "r0";
	const chain: TreeNode[] = [];
	for (let r = 1; r < 4; r++) {
		acc = addF(acc, nodes[r].value);
		const id = `a${r}`;
		chain.push({
			id,
			x: 100 + r * 110,
			y: LEAF_Y - LEVEL_DY * (1 + r) + 20,
			value: acc,
			kind: "fp32",
			rank: null,
			label: `fp32 + r${r}`,
		});
		edges.push({ from: prev, to: id }, { from: `r${r}`, to: id });
		prev = id;
	}
	const out = bf16(acc);
	chain.push({
		id: "out",
		x: 565,
		y: LEAF_Y - LEVEL_DY * 4,
		value: out,
		kind: "bf16",
		rank: null,
		label: "round once",
	});
	edges.push({ from: prev, to: "out" });
	return {
		id: "vllm-1stage",
		label: "Rollout: vLLM custom all-reduce, TP = 4",
		summary:
			"vLLM's one-stage custom all-reduce (used below 512 KiB at TP = 4) upcasts the four BF16 partials, adds them in rank order in FP32 and rounds once.",
		nodes: [...base, ...nodes, ...chain],
		edges,
		result: out,
		expression: "bf16(((r0 + r1) + r2) + r3)  [adds in fp32]",
	};
}

function rlkTree(chunks: readonly number[], tp: 1 | 2 | 4 | 8): TreeMode {
	// Ranks own contiguous K ranges: leaf i belongs to rank floor(i / (8 / tp)).
	const per = 8 / tp;
	const owner = (lo: number, hi: number): number | null => {
		const r0 = Math.floor(lo / per);
		const r1 = Math.floor((hi - 1) / per);
		return r0 === r1 ? r0 : null;
	};
	const nodes = leaves(chunks, "bf16", (i) => Math.floor(i / per));
	const edges: TreeEdge[] = [];
	let level = nodes.map((n, i) => ({ node: n, lo: i, hi: i + 1 }));
	let depth = 1;
	while (level.length > 1) {
		const next: typeof level = [];
		for (let i = 0; i < level.length; i += 2) {
			const a = level[i];
			const b = level[i + 1];
			const id = `t${depth}_${i / 2}`;
			const rank = owner(a.lo, b.hi);
			const node: TreeNode = {
				id,
				x: (a.node.x + b.node.x) / 2,
				y: LEAF_Y - LEVEL_DY * depth,
				value: addB(a.node.value, b.node.value),
				kind: "bf16",
				rank,
				label:
					rank === null ? "fixed-tree all-reduce" : `det_gemm, rank ${rank}`,
			};
			nodes.push(node);
			edges.push({ from: a.node.id, to: id }, { from: b.node.id, to: id });
			next.push({ node, lo: a.lo, hi: b.hi });
		}
		level = next;
		depth++;
	}
	const comm =
		tp === 1
			? "No collective: one GPU evaluates the whole tree."
			: `Each rank's det_gemm evaluates its own subtree; the deterministic all-reduce evaluates the ${tp - 1} node${tp > 2 ? "s" : ""} above them, lower subtree first.`;
	return {
		id: `rlk-tp${tp}` as ModeId,
		label: `RL-Kernel, TP = ${tp}`,
		summary: `The mid-split K tree: each 32-product leaf is rounded to BF16 and pairs are added in BF16. ${comm}`,
		nodes,
		edges,
		result: level[0].node.value,
		expression:
			"((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))  [bf16 at every node]",
	};
}

export function buildModes(
	chunks: readonly number[] = exampleChunks,
): TreeMode[] {
	return [
		megatronRing(chunks),
		vllmOneStage(chunks),
		rlkTree(chunks, 1),
		rlkTree(chunks, 2),
		rlkTree(chunks, 4),
		rlkTree(chunks, 8),
	];
}

/** Exact sum of the chunks in double precision, for reference. */
export const exactSum = (chunks: readonly number[] = exampleChunks): number =>
	chunks.reduce((s, c) => s + c, 0);

export function formatValue(v: number, kind: "bf16" | "fp32"): string {
	return kind === "bf16" ? String(Number(v.toPrecision(5))) : v.toPrecision(7);
}
