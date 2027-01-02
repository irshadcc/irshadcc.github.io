// HTML for MeshPlanner.astro and ServingPlanner.astro, built from meshPlanner.ts. Strings, so the
// same code draws the figures at build time and again in the browser.
import {
	type Cost,
	LAYOUTS,
	type Model,
	type Plan,
	RATES,
	serve,
} from "./meshPlanner";

const gb = (bytes: number): string => {
	const v = bytes / 1e9;
	if (v === 0) return "0";
	if (v < 0.1) return "<0.1";
	return v < 100 ? v.toFixed(1) : Math.round(v).toLocaleString("en-US");
};
export const seconds = (s: number): string => {
	if (s === 0) return "0";
	if (s < 0.001) return "<1 ms";
	if (s < 0.9995) return `${Number((s * 1000).toPrecision(3))} ms`;
	return `${Number(s.toPrecision(3))} s`;
};
const pct = (v: number) => `${Math.round(100 * v)}%`;

interface Part {
	key: string;
	name: string;
	value: number;
	note?: string;
	sent?: number;
}

function stack(parts: Part[], full: number): string {
	return parts
		.filter((p) => p.value > 0)
		.map(
			(p) =>
				`<i class="k-${p.key}" style="width:${((100 * p.value) / full).toFixed(3)}%" title="${p.name}"></i>`,
		)
		.join("");
}

const mark = (at: number, cls: string) =>
	`<b class="${cls}" style="left:${(100 * at).toFixed(3)}%"></b>`;

const row = (p: Part, show: (v: number) => string, extra = "") =>
	`<tr class="${p.value > 0 ? "" : "off"}"><th scope="row"><i class="k-${p.key}"></i>${p.name}</th>${extra}<td>${show(p.value)}</td></tr>`;

/** Memory of the fullest GPU as a bar against its 80 GB, and the same numbers as a table. */
export function drawMemory(c: Cost): string {
	const parts: Part[] = [
		{ key: "w", name: "weights and gradients", value: c.weights },
		{ key: "o", name: "optimizer state", value: c.optimizer },
		{ key: "g", name: "gathered layers", value: c.gathered },
		{ key: "a", name: "activations", value: c.activations },
	];
	const full = Math.max(c.memory, RATES.memory);
	const over = c.memory > RATES.usable;
	return `<div class="mp-bar">${stack(parts, full)}${mark(RATES.usable / full, "mp-cap")}</div>
<table class="mp-table"><tbody>${parts.map((p) => row(p, (v) => `${gb(v)} GB`)).join("")}
<tr class="mp-sum"><th scope="row">total, of ${RATES.usable / 1e9} GB</th><td class="${over ? "over" : "fits"}">${gb(c.memory)} GB</td></tr></tbody></table>`;
}

/** One step as a bar with nothing hidden; the mark is the step if all communication overlaps. */
export function drawTime(c: Cost): string {
	const link = (near: boolean) => (near ? "NVLink" : "network");
	const parts: (Part & { link?: string })[] = [
		{ key: "c", name: "compute", value: c.compute },
		{ key: "r", name: "recompute", value: c.again },
		{ key: "b", name: "pipeline bubble", value: c.bubble },
		{
			key: "tp",
			name: "TP",
			value: c.tpTime,
			sent: c.sent.tp,
			link: link(c.local.tp),
		},
		{
			key: "cp",
			name: "CP",
			value: c.cpTime,
			sent: c.sent.cp,
			link: link(c.local.cp),
		},
		{
			key: "pp",
			name: "PP",
			value: c.ppTime,
			sent: c.sent.pp,
			link: link(c.local.pp),
		},
		{
			key: "dp",
			name: "gradients and weights",
			value: c.dpTime,
			sent: c.sent.dp,
			link: link(c.local.dp),
		},
	];
	const body = parts
		.map((p) =>
			row(
				p,
				seconds,
				`<td class="mp-wide">${p.sent ? p.link : ""}</td><td>${p.sent ? `${gb(p.sent)} GB` : ""}</td>`,
			),
		)
		.join("");
	return `<div class="mp-bar">${stack(parts, c.exposed)}${mark(c.hidden / c.exposed, "mp-best")}</div>
<table class="mp-table"><thead><tr><th></th><th class="mp-wide">link</th><th>one GPU sends</th><th>time</th></tr></thead><tbody>${body}
<tr class="mp-sum"><th scope="row">step</th><td class="mp-wide"></td><td></td><td>${seconds(c.hidden)} to ${seconds(c.exposed)}</td></tr></tbody></table>`;
}

export function meshLine(p: Plan, c: Cost): string {
	if (c.error) return c.error;
	const copies = c.dp * p.cp;
	return `TP ${p.tp} × CP ${p.cp} × DP ${c.dp} × PP ${p.pp} = ${p.gpus.toLocaleString("en-US")} GPUs. Each pipeline runs ${c.m} microbatch${c.m === 1 ? "" : "es"} per step; ${copies === 1 ? "no GPU shares" : `${copies} GPUs share`} the same weights.`;
}

export function verdict(c: Cost): {
	fits: string;
	ok: boolean;
	mfu: string;
	step: string;
} {
	return {
		fits: c.fits
			? `yes, ${pct(c.memory / RATES.usable)} full`
			: `no, ${(c.memory / RATES.usable).toFixed(1)}× too big`,
		ok: c.fits,
		step: `${seconds(c.hidden)} to ${seconds(c.exposed)}`,
		mfu: `${pct(c.mfuExposed)} to ${pct(c.mfuHidden)}`,
	};
}

/** One row per serving layout, the best output per GPU marked. */
export function servingRows(
	model: Model,
	bytes: number,
	context: number,
	target: number,
): string {
	const rows = LAYOUTS.map(([tp, pp]) =>
		serve({ model, bytes, tp, pp, context }, target),
	);
	const best = Math.max(...rows.map((r) => r.perGpu));
	const why = {
		memory: "memory is full",
		target: "the time target",
		weights: "does not fit",
		latency: "too slow with one sequence",
	};
	return rows
		.map((r) => {
			const per =
				r.tp * r.pp > 8 ? "1 per 2 servers" : `${8 / (r.tp * r.pp)} per server`;
			const win = r.perGpu > 0 && r.perGpu === best;
			const width = best ? (100 * r.perGpu) / best : 0;
			const value =
				r.perGpu >= 1000
					? Math.round(r.perGpu).toLocaleString("en-US")
					: r.perGpu.toFixed(0);
			return `<tr class="${r.seats ? "" : "off"}${win ? " win" : ""}"><th scope="row">TP ${r.tp}${r.pp > 1 ? ` × PP ${r.pp}` : ""}<small>${per}</small></th><td>${r.seats ? r.seats.toLocaleString("en-US") : "–"}</td><td>${r.seats ? `${(r.time * 1000).toFixed(1)} ms` : "–"}</td><td class="mp-share"><b style="width:${width.toFixed(1)}%"></b><span>${r.seats ? value : "–"}</span></td><td class="mp-why">${why[r.limit]}</td></tr>`;
		})
		.join("");
}
