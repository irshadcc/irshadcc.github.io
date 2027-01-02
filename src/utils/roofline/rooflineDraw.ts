// The drawing and text of TransformerRoofline.astro: a log-log roofline with one numbered point
// per operation, and the table under it. Both are strings, so the page is complete at build time
// and the browser redraws it with the same code when a slider moves.
import {
	type BlockTime,
	type Gpu,
	type Timed,
	cacheBytes,
} from "./rooflineModel";
import type { Block, Workload } from "./rooflineModel";

export const HEIGHT = 330;
const X = { min: 0.05, max: 100000 };
const Y = { min: 0.1e12, max: 15000e12 };

const r = (v: number) => String(Math.round(v * 10) / 10);

/** Three significant digits with an SI unit. */
export function si(v: number, unit: string): string {
	const steps: [number, string][] = [
		[1e15, "P"],
		[1e12, "T"],
		[1e9, "G"],
		[1e6, "M"],
		[1e3, "k"],
	];
	const [div, prefix] = steps.find(([d]) => v >= d * 0.9995) ?? [1, ""];
	return `${Number((v / div).toPrecision(3))} ${prefix}${unit}`;
}

export function seconds(t: number): string {
	if (t >= 1) return `${Number(t.toPrecision(3))} s`;
	if (t >= 0.9995e-3) return `${Number((t * 1e3).toPrecision(3))} ms`;
	if (t >= 0.9995e-6) return `${Number((t * 1e6).toPrecision(3))} µs`;
	return `${Number((t * 1e9).toPrecision(3))} ns`;
}

export const number3 = (v: number) =>
	v >= 1000
		? Math.round(v).toLocaleString("en-US")
		: String(Number(v.toPrecision(3)));

export function percent(v: number): string {
	if (v > 0 && v < 0.001) return "<0.1%";
	return `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`;
}

/** Positions at least `gap` apart and inside [lo, hi], as close to the wanted ones as a sweep gets. */
export function spread(
	want: number[],
	gap: number,
	lo: number,
	hi: number,
): number[] {
	const order = want
		.map((_, i) => i)
		.sort((a, b) => want[a] - want[b] || a - b);
	// Groups of touching badges, each centred on the mean of what its members want.
	const groups: { ids: number[]; start: number }[] = [];
	const place = (ids: number[]) => {
		const width = (ids.length - 1) * gap;
		const mid = ids.reduce((s, i) => s + want[i], 0) / ids.length;
		return Math.max(lo, Math.min(hi - width, mid - width / 2));
	};
	for (const i of order) {
		let g = { ids: [i], start: place([i]) };
		for (;;) {
			const last = groups[groups.length - 1];
			if (!last || last.start + last.ids.length * gap <= g.start) break;
			groups.pop();
			const ids = [...last.ids, ...g.ids];
			g = { ids, start: place(ids) };
		}
		groups.push(g);
	}
	const out: number[] = [];
	for (const g of groups)
		g.ids.forEach((id, k) => {
			out[id] = g.start + k * gap;
		});
	return out;
}

export function drawRoofline(ops: Timed[], gpu: Gpu, width: number): string {
	const left = 50;
	const right = width - 12;
	const top = 12;
	const bottom = HEIGHT - 44;
	const px = (v: number) =>
		left + (Math.log(v / X.min) / Math.log(X.max / X.min)) * (right - left);
	const py = (v: number) =>
		bottom - (Math.log(v / Y.min) / Math.log(Y.max / Y.min)) * (bottom - top);
	const out: string[] = [];
	const line = (a: number[], cls: string) =>
		out.push(
			`<line x1="${r(a[0])}" y1="${r(a[1])}" x2="${r(a[2])}" y2="${r(a[3])}" class="${cls}"/>`,
		);
	const text = (
		x: number,
		y: number,
		s: string,
		cls: string,
		anchor = "middle",
		more = "",
	) =>
		out.push(
			`<text x="${r(x)}" y="${r(y)}" class="${cls}" text-anchor="${anchor}"${more}>${s}</text>`,
		);

	const knee = gpu.tensor / gpu.hbm;
	const narrow = width < 480;
	// Left of the knee no kernel can reach the tensor cores' peak.
	out.push(
		`<rect x="${r(left)}" y="${r(top)}" width="${r(px(knee) - left)}" height="${r(bottom - top)}" class="rf-zone"/>`,
	);
	for (const t of [0.1, 1, 10, 100, 1000]) {
		const y = py(t * 1e12);
		line([left, y, right, y], "rf-grid");
		text(left - 6, y + 4, t.toLocaleString("en-US"), "rf-tick", "end");
	}
	for (const t of [0.1, 1, 10, 100, 1000, 10000])
		text(px(t), bottom + 16, t.toLocaleString("en-US"), "rf-tick");
	text(
		(left + right) / 2,
		HEIGHT - 7,
		"FLOPs per byte of HBM traffic",
		"rf-name",
	);
	const cy = (top + bottom) / 2;
	text(
		11,
		cy,
		"best TFLOP/s",
		"rf-name",
		"middle",
		` transform="rotate(-90 11 ${r(cy)})"`,
	);

	line([px(knee), py(gpu.tensor), px(knee), bottom], "rf-knee");
	text(
		px(knee) + 5,
		bottom - 8,
		`knee: ${Math.round(knee)}`,
		"rf-note",
		"start",
	);
	text(left + 8, top + 14, "memory-bound", "rf-note", "start");
	text(right - 4, top + 14, "compute-bound", "rf-note", "end");

	const vectorKnee = gpu.vector / gpu.hbm;
	line([px(vectorKnee), py(gpu.vector), right, py(gpu.vector)], "rf-vector");
	text(
		right - 4,
		py(gpu.vector) + 14,
		narrow ? "vector peak" : "vector peak (norms, adds, softmax)",
		"rf-note",
		"end",
	);
	out.push(
		`<path d="M${r(px(X.min))} ${r(py(X.min * gpu.hbm))}L${r(px(knee))} ${r(py(gpu.tensor))}L${r(right)} ${r(py(gpu.tensor))}" class="rf-roof"/>`,
	);

	const at = ops.map((o) => [px(o.intensity), py(o.rate)]);
	const bx = spread(
		at.map((p) => p[0]),
		18,
		left + 10,
		right - 10,
	);
	ops.forEach((o, i) => {
		const [x, y] = at[i];
		const by = y - 30;
		out.push(
			`<g class="rf-op k-${o.kind}" data-id="${o.id}"><title>${o.name}: ${number3(o.intensity)} FLOP/byte, ${o.bound}-bound</title>` +
				`<line x1="${r(x)}" y1="${r(y)}" x2="${r(bx[i])}" y2="${r(by)}"/>` +
				`<circle cx="${r(x)}" cy="${r(y)}" r="4"/>` +
				`<circle cx="${r(bx[i])}" cy="${r(by)}" r="8" class="rf-badge"/>` +
				`<text x="${r(bx[i])}" y="${r(by + 3.5)}" text-anchor="middle">${i + 1}</text></g>`,
		);
	});
	return out.join("");
}

export function tableRows(b: BlockTime): string {
	return b.ops
		.map((o, i) => {
			const share = o.time / b.time;
			const slow = (on: boolean) => (on ? ' class="rf-slow"' : "");
			return (
				`<tr class="k-${o.kind}" data-id="${o.id}" tabindex="0"><th scope="row"><i>${i + 1}</i>${o.name}</th>` +
				`<td class="rf-wide">${si(o.flops, "")}</td><td class="rf-wide">${si(o.bytes, "B")}</td>` +
				`<td>${number3(o.intensity)}</td>` +
				`<td${slow(o.bound === "compute")}>${seconds(o.compute)}</td><td${slow(o.bound === "memory")}>${seconds(o.memory)}</td>` +
				`<td class="rf-share"><b style="width:${r(100 * share)}%"></b><span>${percent(share)}</span></td></tr>`
			);
		})
		.join("");
}

export interface Readout {
	time: string;
	ceiling: string;
	memory: string;
	extraName: string;
	extra: string;
}

export function readout(m: Block, w: Workload, b: BlockTime): Readout {
	const memory = b.ops
		.filter((o) => o.bound === "memory")
		.reduce((s, o) => s + o.time, 0);
	const stored = w.phase === "full" && w.attention === "stored";
	return {
		time: seconds(b.time),
		ceiling: percent(b.ceiling),
		memory: percent(memory / b.time),
		extraName: stored ? "S and P in HBM" : "K and V of this block",
		extra: si(
			stored
				? 2 * m.bytes * w.batch * m.heads * w.length * w.length
				: cacheBytes(m, w),
			"B",
		),
	};
}
