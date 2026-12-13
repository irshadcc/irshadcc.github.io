// Logic for PallasGridSteps.astro: a pallas_call grid walked one program at a time, at block
// granularity. Each operand is an array cut into blocks; its index_map picks one block per grid
// point. The copy rules are the ones JAX's TPU interpreter implements
// (jax/_src/pallas/mosaic/interpret/interpret_pallas_call.py at jax-v0.12.1):
//   - an input block is copied HBM → VMEM on the first step and whenever its start index differs
//     from the previous step's;
//   - an output block is copied VMEM → HBM on the last step and whenever the next step's index
//     differs;
//   - an output block that is left and later visited again is an error ("Revisited block").
// The grid runs in lexicographic order (last axis fastest), as on a single TensorCore.

export type Role = "in" | "out" | "scratch";

export interface Operand {
	name: string;
	role: Role;
	/** Array shape in blocks: rows × columns. */
	blocks: [number, number];
	/** Block shape as written in the BlockSpec, e.g. "(bm, bk)". */
	blockShape: string;
	/** index_map source, e.g. "lambda i, j, k: (i, k)". */
	mapText: string;
	/** index_map: grid point → block index. Not used for scratch. */
	map: (g: number[]) => [number, number];
}

export interface GridPreset {
	id: string;
	title: string;
	grid: number[];
	axes: string[];
	operands: Operand[];
	/** Kernel body runs its work at this grid point (false = pl.when skipped everything). */
	active?: (g: number[]) => boolean;
	/** One line describing what the kernel body does at this grid point. */
	action: (g: number[], grid: number[]) => string;
	/** Sentence shown under the figure before stepping. */
	intro: string;
}

export interface StepState {
	g: number[];
	/** Block index per operand ([-1, -1] for scratch). */
	blocks: [number, number][];
	/** Inputs: copied in at this step. Outputs: written back at the end of this step. */
	dma: boolean[];
	active: boolean;
	action: string;
	/** Revisit error message for this step, if any. */
	error?: string;
}

/** All grid points in lexicographic order (last axis fastest). */
export function gridPoints(grid: number[]): number[][] {
	const pts: number[][] = [];
	const total = grid.reduce((a, b) => a * b, 1);
	for (let t = 0; t < total; t++) {
		const g: number[] = new Array(grid.length);
		let r = t;
		for (let d = grid.length - 1; d >= 0; d--) {
			g[d] = r % grid[d];
			r = Math.floor(r / grid[d]);
		}
		pts.push(g);
	}
	return pts;
}

const same = (a: [number, number], b: [number, number]) =>
	a[0] === b[0] && a[1] === b[1];

export function simulate(p: GridPreset): StepState[] {
	const pts = gridPoints(p.grid);
	const idx = pts.map((g) =>
		p.operands.map((o) =>
			o.role === "scratch" ? ([-1, -1] as [number, number]) : o.map(g),
		),
	);
	const visited = p.operands.map(() => new Set<string>());
	return pts.map((g, t) => {
		let error: string | undefined;
		const dma = p.operands.map((o, k) => {
			if (o.role === "in") return t === 0 || !same(idx[t][k], idx[t - 1][k]);
			if (o.role === "out")
				return t === pts.length - 1 || !same(idx[t][k], idx[t + 1][k]);
			return false;
		});
		p.operands.forEach((o, k) => {
			if (o.role !== "out") return;
			const key = idx[t][k].join(",");
			const entering = t === 0 || !same(idx[t][k], idx[t - 1][k]);
			if (entering && visited[k].has(key))
				error = `Revisited block (${key}) of ${o.name} at grid point (${g.join(", ")}): it was left earlier, so its first partial result has already been written to HBM and the VMEM copy is gone.`;
			visited[k].add(key);
		});
		return {
			g,
			blocks: idx[t],
			dma,
			active: p.active ? p.active(g) : true,
			action: p.action(g, p.grid),
			error,
		};
	});
}

/** Number of DMAs per operand over the whole grid. */
export function dmaCounts(states: StepState[]): number[] {
	const n = states[0]?.dma.length ?? 0;
	const c = new Array(n).fill(0);
	for (const s of states) s.dma.forEach((d, k) => d && c[k]++);
	return c;
}

// --- Presets ----------------------------------------------------------------------------------

const last = (g: number[], grid: number[], d: number) => g[d] === grid[d] - 1;

export const PRESETS: Record<string, GridPreset> = {
	add: {
		id: "add",
		title: "Elementwise add: grid (2, 3)",
		grid: [2, 3],
		axes: ["i", "j"],
		intro:
			"Every grid point owns a different block of x, y and o, so every step copies two blocks in and one block out.",
		operands: [
			{
				name: "x",
				role: "in",
				blocks: [2, 3],
				blockShape: "(bm, bn)",
				mapText: "lambda i, j: (i, j)",
				map: (g) => [g[0], g[1]],
			},
			{
				name: "y",
				role: "in",
				blocks: [2, 3],
				blockShape: "(bm, bn)",
				mapText: "lambda i, j: (i, j)",
				map: (g) => [g[0], g[1]],
			},
			{
				name: "o",
				role: "out",
				blocks: [2, 3],
				blockShape: "(bm, bn)",
				mapText: "lambda i, j: (i, j)",
				map: (g) => [g[0], g[1]],
			},
		],
		action: () => "o_ref[...] = x_ref[...] + y_ref[...]",
	},
	matmul: {
		id: "matmul",
		title: "Matmul: grid (M/bm, N/bn, K/bk) = (2, 2, 3)",
		grid: [2, 2, 3],
		axes: ["i", "j", "k"],
		intro:
			"The output block stays in VMEM for the three k steps and is written once; x and y change every step, so each of their blocks is copied N/bn = 2 or M/bm = 2 times.",
		operands: [
			{
				name: "x",
				role: "in",
				blocks: [2, 3],
				blockShape: "(bm, bk)",
				mapText: "lambda i, j, k: (i, k)",
				map: (g) => [g[0], g[2]],
			},
			{
				name: "y",
				role: "in",
				blocks: [3, 2],
				blockShape: "(bk, bn)",
				mapText: "lambda i, j, k: (k, j)",
				map: (g) => [g[2], g[1]],
			},
			{
				name: "z",
				role: "out",
				blocks: [2, 2],
				blockShape: "(bm, bn)",
				mapText: "lambda i, j, k: (i, j)",
				map: (g) => [g[0], g[1]],
			},
			{
				name: "acc",
				role: "scratch",
				blocks: [1, 1],
				blockShape: "(bm, bn) f32",
				mapText: "scratch_shapes",
				map: () => [0, 0],
			},
		],
		action: (g, grid) =>
			`${g[2] === 0 ? "k = 0: acc = 0; " : ""}acc += x(${g[0]},${g[2]}) @ y(${g[2]},${g[1]})${last(g, grid, 2) ? `; k is last: z(${g[0]},${g[1]}) = acc` : ""}`,
	},
	gemv: {
		id: "gemv",
		title: "GEMV y = W x: grid (M/bm, K/bk) = (2, 4)",
		grid: [2, 4],
		axes: ["i", "k"],
		intro:
			"Each W block is used once, by one grid point: W is streamed through VMEM exactly once. The x block changes with k, so x is read M/bm = 2 times, but x is tiny.",
		operands: [
			{
				name: "W",
				role: "in",
				blocks: [2, 4],
				blockShape: "(bm, bk)",
				mapText: "lambda i, k: (i, k)",
				map: (g) => [g[0], g[1]],
			},
			{
				name: "x",
				role: "in",
				blocks: [1, 4],
				blockShape: "(1, bk)",
				mapText: "lambda i, k: (0, k)",
				map: (g) => [0, g[1]],
			},
			{
				name: "y",
				role: "out",
				blocks: [2, 1],
				blockShape: "(bm, 1)",
				mapText: "lambda i, k: (i, 0)",
				map: (g) => [g[0], 0],
			},
			{
				name: "acc",
				role: "scratch",
				blocks: [1, 1],
				blockShape: "(bm, 128) f32",
				mapText: "scratch_shapes",
				map: () => [0, 0],
			},
		],
		action: (g, grid) =>
			`${g[1] === 0 ? "k = 0: acc = 0; " : ""}acc += W(${g[0]},${g[1]}) * x(0,${g[1]}) lane by lane${last(g, grid, 1) ? `; k is last: y(${g[0]},0) = sum(acc, axis=1)` : ""}`,
	},
	softmaxLong: {
		id: "softmaxLong",
		title: "Long-row softmax: grid (M/bm, 2 passes, N/bn) = (2, 2, 3)",
		grid: [2, 2, 3],
		axes: ["i", "p", "j"],
		intro:
			"Pass p = 0 reads the row's column blocks and keeps a running max and sum. The output index map is (i, j·p), so during pass 0 the output parks on block (i, 0) and nothing is written; pass 1 reads x again and writes each block once.",
		operands: [
			{
				name: "x",
				role: "in",
				blocks: [2, 3],
				blockShape: "(bm, bn)",
				mapText: "lambda i, p, j: (i, j)",
				map: (g) => [g[0], g[2]],
			},
			{
				name: "o",
				role: "out",
				blocks: [2, 3],
				blockShape: "(bm, bn)",
				mapText: "lambda i, p, j: (i, j * p)",
				map: (g) => [g[0], g[2] * g[1]],
			},
			{
				name: "m, l",
				role: "scratch",
				blocks: [1, 1],
				blockShape: "(bm, 1) f32 ×2",
				mapText: "scratch_shapes",
				map: () => [0, 0],
			},
		],
		action: (g) =>
			g[1] === 0
				? `${g[2] === 0 ? "start of row block: m = −∞, l = 0; " : ""}pass 0: update m and l from x(${g[0]},${g[2]})`
				: `pass 1: o(${g[0]},${g[2]}) = exp(x − m) / l`,
	},
	flashCausal: {
		id: "flashCausal",
		title: "Causal flash attention, one head: grid (Nq/bq, Nk/bk) = (4, 4)",
		grid: [4, 4],
		axes: ["i", "j"],
		active: (g) => g[1] <= g[0],
		intro:
			"Blocks above the diagonal (j > i) are fully masked: pl.when skips the work, and the K/V index map is clamped to min(j, i), so the block already in VMEM is reused and no DMA is issued.",
		operands: [
			{
				name: "q",
				role: "in",
				blocks: [4, 1],
				blockShape: "(bq, d)",
				mapText: "lambda i, j: (i, 0)",
				map: (g) => [g[0], 0],
			},
			{
				name: "k, v",
				role: "in",
				blocks: [4, 1],
				blockShape: "(bk, d)",
				mapText: "lambda i, j: (min(j, i), 0)",
				map: (g) => [Math.min(g[1], g[0]), 0],
			},
			{
				name: "o",
				role: "out",
				blocks: [4, 1],
				blockShape: "(bq, d)",
				mapText: "lambda i, j: (i, 0)",
				map: (g) => [g[0], 0],
			},
			{
				name: "m, l, acc",
				role: "scratch",
				blocks: [1, 1],
				blockShape: "(bq,1),(bq,1),(bq,d) f32",
				mapText: "scratch_shapes",
				map: () => [0, 0],
			},
		],
		action: (g, grid) =>
			(g[1] === 0 ? "j = 0: m = −∞, l = 0, acc = 0; " : "") +
			(g[1] <= g[0]
				? `online-softmax update with K/V block ${g[1]}${g[1] === g[0] ? " (diagonal: element mask applied)" : ""}`
				: "block above the diagonal: pl.when skips it") +
			(last(g, grid, 1) ? `; j is last: o(${g[0]}) = acc / l` : ""),
	},
	badSum: {
		id: "badSum",
		title: "Wrong: reduction axis first, grid (R, M/bm) = (3, 2)",
		grid: [3, 2],
		axes: ["r", "i"],
		intro:
			"The reduction axis r is the outer loop, so the output alternates between blocks 0 and 1. Block 0 is written back after step 0 and revisited at step 2: TPU interpret mode raises an error there, and on hardware the partial sums would be lost.",
		operands: [
			{
				name: "x",
				role: "in",
				blocks: [3, 2],
				blockShape: "(None, bm, n)",
				mapText: "lambda r, i: (r, i)",
				map: (g) => [g[0], g[1]],
			},
			{
				name: "o",
				role: "out",
				blocks: [2, 1],
				blockShape: "(bm, n)",
				mapText: "lambda r, i: (i, 0)",
				map: (g) => [g[1], 0],
			},
		],
		action: (g) => `o(${g[1]}) += x(${g[0]},${g[1]})`,
	},
};
