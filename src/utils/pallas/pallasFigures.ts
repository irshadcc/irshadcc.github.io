// Figure data for the Pallas post: the compile path of a pallas_call (BoxDiagram), the TPU
// memory hierarchy (BoxDiagram), program-id grids produced by running pallas_call in interpret
// mode (programIds.json, generated with JAX 0.12.1), and a scaled-down picture of how an array is
// tiled into (8, 128) vector registers (LayoutPanels).

import type { LayoutPanel } from "../cute/layoutPanels";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import programIds from "./programIds.json";

// --- How a pallas_call is compiled -------------------------------------------------------------

export const compileNodes: BoxNode[] = [
	{
		id: "kernel",
		label: "Kernel function",
		sub: "def kernel(x_ref, y_ref, o_ref)",
		col: 1,
		row: 0,
		w: 2,
		group: 0,
		note: "Plain Python. It takes one <code>Ref</code> per input, output and scratch buffer, reads them with <code>x_ref[...]</code>, computes with <code>jnp</code> / <code>lax</code> and writes with <code>o_ref[...] = …</code>. It returns nothing.",
	},
	{
		id: "trace",
		label: "Kernel jaxpr",
		sub: "Ref reads (<-), writes, ops",
		col: 1,
		row: 1,
		w: 2,
		group: 0,
		note: "<code>_trace_kernel_to_jaxpr</code> traces the kernel once, with abstract <code>Ref</code>s whose shapes are the <em>block</em> shapes. Reads and writes become <code>get</code> / <code>swap</code> equations. The kernel may not capture array constants: they must be passed in.",
	},
	{
		id: "prim",
		label: "pallas_call primitive",
		sub: "jaxpr + GridMapping",
		col: 1,
		row: 2,
		w: 2,
		group: 1,
		note: "The outer program sees one equation, <code>pallas_call</code>, carrying the kernel jaxpr, the grid and one <code>BlockMapping</code> per operand. It has a batching rule (so <code>vmap</code> works) and a JVP rule that differentiates the kernel body (so <code>jax.jvp</code> works), but <code>jax.grad</code> fails with “Linearization failed”: reverse mode needs a hand-written backward kernel through <code>jax.custom_vjp</code>.",
	},
	{
		id: "tpu",
		label: "Mosaic TPU",
		sub: "tpu_custom_call",
		col: 0,
		row: 3,
		group: 2,
		note: "Lowered to an MLIR module in the <code>tpu</code>, <code>vector</code> and <code>arith</code> dialects. Each BlockSpec becomes a <code>window_params</code> entry with a <code>transform_indices</code> function; the module is serialized into a <code>tpu_custom_call</code>, and libtpu compiles it and generates the HBM ↔ VMEM pipeline.",
	},
	{
		id: "triton",
		label: "Triton (GPU)",
		sub: "__gpu$xla.gpu.triton",
		col: 1,
		row: 3,
		group: 3,
		note: "The default GPU backend: the kernel jaxpr is lowered to Triton IR and wrapped in a custom call that XLA's GPU compiler hands to Triton. Each grid point becomes a Triton program (a CUDA block).",
	},
	{
		id: "mgpu",
		label: "Mosaic GPU",
		sub: "mosaic_gpu_v2",
		col: 2,
		row: 3,
		group: 3,
		note: "Chosen with <code>plgpu.CompilerParams</code> or <code>plgpu.kernel</code>. Targets Hopper and Blackwell: TMA copies, <code>wgmma</code>/<code>tcgen05</code>, barriers and warp specialization are exposed directly.",
	},
	{
		id: "interp",
		label: "Interpret mode",
		sub: "interpret=True / InterpretParams",
		col: 3,
		row: 3,
		group: 4,
		note: "The only way to run on a CPU. <code>interpret=True</code> evaluates the kernel jaxpr in a loop over the grid. <code>pltpu.InterpretParams()</code> also simulates HBM, VMEM, DMAs and semaphores and checks for races and revisited output blocks.",
	},
];

export const compileEdges: BoxEdge[] = [
	{ from: "kernel", to: "trace", label: "trace" },
	{ from: "trace", to: "prim" },
	{ from: "prim", to: "tpu", label: "TPU" },
	{ from: "prim", to: "triton", label: "GPU" },
	{ from: "prim", to: "mgpu" },
	{ from: "prim", to: "interp", label: "CPU" },
];

// --- TPU memory hierarchy ---------------------------------------------------------------------

export const memoryNodes: BoxNode[] = [
	{
		id: "hbm",
		label: "HBM",
		sub: "17–103 GB, 0.8–3.7 TB/s",
		col: 0,
		row: 0,
		w: 3,
		group: 0,
		note: "Device memory. <code>pallas_call</code>'s inputs and outputs live here. The kernel cannot load from it directly: data has to be copied to VMEM by a DMA. TPU v5e: 17.2 GB at 820 GB/s.",
	},
	{
		id: "vmem",
		label: "VMEM",
		sub: "vector SRAM, 64–128 MiB",
		col: 0,
		row: 1,
		w: 2,
		group: 1,
		note: "Where the kernel's <code>Ref</code>s point by default. Reads and writes go in (8, 128) tiles of 32-bit values. The pipeline keeps two buffers per BlockSpec here. TPU v5e: 128 MiB.",
	},
	{
		id: "smem",
		label: "SMEM",
		sub: "scalar SRAM, 1 MiB",
		col: 2,
		row: 1,
		group: 1,
		note: "Small memory for the scalar unit: 32-bit loads and stores at any address. Put indices and control data here, e.g. scalar-prefetch arguments read by index maps.",
	},
	{
		id: "vreg",
		label: "Vector registers",
		sub: "8 sublanes × 128 lanes",
		col: 0,
		row: 2,
		w: 2,
		group: 2,
		note: "<code>x = x_ref[...]</code> loads into vector registers. The last two axes of an array are tiled onto (8, 128) registers; leading axes are just more registers.",
	},
	{
		id: "sreg",
		label: "Scalar registers",
		sub: "program_id, loop counters",
		col: 2,
		row: 2,
		group: 2,
		note: "0-d values such as <code>pl.program_id(0)</code> live here and run on the scalar unit, which also drives control flow and issues DMAs.",
	},
	{
		id: "vpu",
		label: "VPU",
		sub: "elementwise, reductions",
		col: 0,
		row: 3,
		group: 3,
		note: "The vector unit: one operation on a whole (8, 128) register per instruction. Adds and selects are cheap; <code>exp</code> and division cost more. Reductions along the last axis (across lanes) are the slowest.",
	},
	{
		id: "mxu",
		label: "MXU",
		sub: "128×128 or 256×256 systolic array",
		col: 1,
		row: 3,
		group: 3,
		note: "The matrix unit, fed from vector registers. <code>jnp.dot</code> / <code>lax.dot_general</code> run here, accumulating in float32. v5e has four 128 × 128 MXUs per core; v6e and TPU7x have two 256 × 256.",
	},
	{
		id: "scalar",
		label: "Scalar unit",
		sub: "control, addresses",
		col: 2,
		row: 3,
		group: 3,
		note: "Runs the grid loop, evaluates index maps and <code>pl.when</code> conditions, and starts DMAs.",
	},
];

export const memoryEdges: BoxEdge[] = [
	{ from: "hbm", to: "vmem", label: "DMA", both: true },
	{ from: "hbm", to: "smem", label: "DMA", both: true },
	{ from: "vmem", to: "vreg", label: "load / store", both: true },
	{ from: "smem", to: "sreg", both: true },
	{ from: "vreg", to: "vpu", both: true },
	{ from: "vreg", to: "mxu", both: true },
	{ from: "sreg", to: "scalar", both: true },
];

// --- program ids (generated) ------------------------------------------------------------------

export const programIdPanels = programIds as LayoutPanel[];

// --- (8, 128) register tiling, scaled down -----------------------------------------------------

/** An R × C array tiled by (tr, tc) registers: cells name the register; padding is dimmed. */
function tilingPanel(
	R: number,
	C: number,
	tr: number,
	tc: number,
): LayoutPanel {
	const rows = Math.ceil(R / tr) * tr;
	const cols = Math.ceil(C / tc) * tc;
	const perRow = cols / tc;
	const cells: string[][] = [];
	const groups: (string | null)[][] = [];
	const tips: string[][] = [];
	for (let r = 0; r < rows; r++) {
		cells.push([]);
		groups.push([]);
		tips.push([]);
		for (let c = 0; c < cols; c++) {
			const reg = Math.floor(r / tr) * perRow + Math.floor(c / tc);
			const inside = r < R && c < C;
			cells[r].push(inside ? `v${reg}` : "pad");
			groups[r].push(inside ? `v${reg}` : null);
			tips[r].push(
				inside
					? `element (${r}, ${c}) → register v${reg}, sublane ${r % tr}, lane ${c % tc}`
					: `padding in register v${reg}: computed on, never stored`,
			);
		}
	}
	return {
		caption: `a (${R}, ${C}) array in (${tr}, ${tc}) registers: ${Math.ceil(R / tr)} × ${perRow} = ${(rows / tr) * perRow} registers`,
		rowHeads: Array.from({ length: rows }, (_, r) => String(r)),
		colHeads: Array.from({ length: cols }, (_, c) => String(c)),
		cells,
		groups,
		tips,
		rowTitle: "sublane axis (rows)",
		colTitle: "lane axis (columns)",
		note: `${R * C} real elements occupy ${rows * cols} register slots: ${(((rows * cols - R * C) / (rows * cols)) * 100).toFixed(0)}% padding. Hover a cell for its register, sublane and lane.`,
	};
}

/** (12, 320) in (8, 128) registers, scaled down by 4 in rows and 32 in columns: (3, 10) in (2, 4). */
export const vregTiling: LayoutPanel[] = [tilingPanel(3, 10, 2, 4)];
