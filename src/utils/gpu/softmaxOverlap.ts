// Three schedules of FlashAttention's inner loop on two hardware units, for SoftmaxOverlap.astro:
// the tensor cores (QKᵀ and PV) and the units that compute exponentials (softmax).
//
// A model, not a measurement. Each multiply runs at the H100's peak rate and the softmax takes
// one exponential per score at its peak rate; loads, maxima, sums and synchronisation are free.
// Times are in units of one multiply.

export type Schedule = "inorder" | "pingpong" | "twostage";
export type Precision = "fp16" | "fp8";

export const SCHEDULES: { id: Schedule; label: string }[] = [
	{ id: "inorder", label: "In order" },
	{ id: "pingpong", label: "Ping-pong" },
	{ id: "twostage", label: "Two-stage pipeline" },
];

/** H100 SXM5 peaks: FP16 tensor-core FLOP/s, and 16 exponentials per clock on each of 132 SMs. */
export const MATMUL = 989e12;
export const EXP = 16 * 132 * 1.83e9;

/** Softmax time over the time of one multiply (2d FLOPs per score). */
export function softmaxTime(d: number, precision: Precision): number {
	const rate = precision === "fp8" ? 2 * MATMUL : MATMUL;
	return 1 / EXP / ((2 * d) / rate);
}

export interface Op {
	unit: "gemm" | "exp";
	kind: "QK" | "PV" | "softmax";
	/** Warpgroup 0 or 1. */
	group: number;
	iteration: number;
	start: number;
	end: number;
}

export function simulate(
	schedule: Schedule,
	soft: number,
	iterations: number,
): Op[] {
	const ops: Op[] = [];
	const free = { gemm: 0, exp: 0 };
	const run = (
		kind: Op["kind"],
		group: number,
		iteration: number,
		ready: number,
	) => {
		const unit = kind === "softmax" ? "exp" : "gemm";
		const start = Math.max(ready, free[unit]);
		const end = start + (kind === "softmax" ? soft : 1);
		free[unit] = end;
		ops.push({ unit, kind, group, iteration, start, end });
		return end;
	};
	if (schedule === "inorder") {
		let t = 0;
		for (let j = 0; j < iterations; j++) {
			t = run("QK", 0, j, t);
			t = run("softmax", 0, j, t);
			t = run("PV", 0, j, t);
		}
	} else if (schedule === "twostage") {
		let t = run("softmax", 0, 0, run("QK", 0, 0, 0));
		for (let j = 1; j < iterations; j++) {
			const scores = run("QK", 0, j, t);
			const values = run("PV", 0, j - 1, t);
			t = Math.max(values, run("softmax", 0, j, scores));
		}
		run("PV", 0, iterations - 1, t);
	} else {
		// Each turn on the tensor cores is PV of one iteration and QKᵀ of the next.
		const ready = [0, 0];
		for (let g = 0; g < 2; g++)
			ready[g] = run("softmax", g, 0, run("QK", g, 0, 0));
		for (let j = 1; j <= iterations; j++)
			for (let g = 0; g < 2; g++) {
				const t = run("PV", g, j - 1, ready[g]);
				if (j < iterations) ready[g] = run("softmax", g, j, run("QK", g, j, t));
			}
	}
	return ops;
}

/** Share of time the tensor cores are busy once the loop has settled. */
export function busy(schedule: Schedule, soft: number): number {
	if (schedule === "inorder") return 2 / (2 + soft);
	if (schedule === "twostage") return 2 / (1 + Math.max(1, soft));
	return Math.min(1, 2 / soft);
}

export function drawOverlap(
	schedule: Schedule,
	soft: number,
	window = 14,
): string {
	const LEFT = 92;
	const WIDTH = 560;
	const H = 34;
	const TOP = 8;
	const GAP = 10;
	const scale = WIDTH / window;
	const rows = { gemm: TOP, exp: TOP + H + GAP };
	const bottom = TOP + 2 * H + GAP;
	const out = [
		`<text class="lane" x="${LEFT - 10}" y="${rows.gemm + H / 2 + 4}">tensor cores</text>`,
		`<text class="lane" x="${LEFT - 10}" y="${rows.exp + H / 2 + 4}">exponentials</text>`,
		`<rect class="idle" x="${LEFT}" y="${rows.gemm}" width="${WIDTH}" height="${H}"/>`,
		`<rect class="idle" x="${LEFT}" y="${rows.exp}" width="${WIDTH}" height="${H}"/>`,
	];
	for (const o of simulate(schedule, soft, 16)) {
		if (o.start >= window) continue;
		const end = Math.min(o.end, window);
		const w = (end - o.start) * scale;
		const x = LEFT + o.start * scale;
		const name = o.kind === "QK" ? "QKᵀ" : o.kind;
		const short = o.kind === "softmax" ? "exp" : name;
		const label =
			w >= 30 ? `${short}${o.iteration}` : w >= 12 ? o.iteration : "";
		out.push(
			`<g class="op g${o.group} k${o.kind}"><title>Warpgroup ${o.group}, iteration ${o.iteration}: ${name}</title><rect x="${x}" y="${rows[o.unit]}" width="${w}" height="${H}"/><text x="${x + w / 2}" y="${rows[o.unit] + H / 2 + 4}">${label}</text></g>`,
		);
	}
	out.push(
		`<path class="axis" d="M${LEFT},${bottom + 8} H${LEFT + WIDTH}"/>`,
		`<text class="tick" x="${LEFT + WIDTH}" y="${bottom + 22}">time →</text>`,
	);
	return `<svg viewBox="0 0 ${LEFT + WIDTH + 6} ${bottom + 28}" role="img" aria-label="Timeline of the tensor cores and the exponential units">${out.join("")}</svg>`;
}

export function readout(
	schedule: Schedule,
	d: number,
	precision: Precision,
): string {
	const soft = softmaxTime(d, precision);
	const pct = Math.round(100 * busy(schedule, soft));
	return `The exponentials take <b>${Math.round(50 * soft)}%</b> as long as the two multiplies. Tensor cores busy, at best: <b>${pct}%</b>.`;
}
