// Logic for CommOverlap.astro: when do gradient and parameter collectives hide behind compute?
// One training step of a model with L equal layers, as spans on a compute lane and one or two
// network lanes. Times are in units of one layer's forward pass; a layer's backward pass takes 2.
//
// "ddp": gradients of `perBucket` consecutive layers share one all-reduce, which is queued when
// the last of them is ready. The network runs one collective at a time, in order.
//
// "fsdp": every layer is gathered before it runs (forward and backward) and its gradients are
// reduce-scattered afterwards. With prefetching, the gather of the next layer is queued when the
// current layer starts; without, when the current layer is done. As in PyTorch's FSDP2
// (_fsdp_param_group.py, post_backward), at most one reduce-scatter is outstanding: the next
// layer's post-backward waits for the previous one. With `keep`, the forward pass's parameters
// stay in memory and the backward gathers disappear. With `hsdp`, gathers and reduce-scatters run
// on a faster lane, and an all-reduce of the layer's shard follows on the network lane.
//
// It is a model of the schedule, not a measurement.

export type SpanKind = "F" | "B" | "U" | "AG" | "RS" | "AR";

export interface Span {
	kind: SpanKind;
	lane: number;
	start: number;
	end: number;
	label: string;
	note: string;
}

export interface Schedule {
	lanes: string[];
	spans: Span[];
	total: number;
	/** Time the compute lane has nothing to run. */
	idle: number;
}

export const T_FWD = 1;
export const T_BWD = 2;
export const T_OPT = 0.5;

/** One collective at a time, in the order they are queued. */
class Lane {
	free = 0;
	run(ready: number, duration: number): { start: number; end: number } {
		const start = Math.max(ready, this.free);
		this.free = start + duration;
		return { start, end: this.free };
	}
}

function finish(lanes: string[], spans: Span[]): Schedule {
	const total = Math.max(...spans.map((s) => s.end));
	const busy = spans
		.filter((s) => s.lane === 0)
		.reduce((sum, s) => sum + s.end - s.start, 0);
	return { lanes, spans, total, idle: total - busy };
}

/** `comm`: time to all-reduce one layer's gradients. `latency`: fixed cost of one collective. */
export function ddpSchedule(
	layers: number,
	perBucket: number,
	comm: number,
	latency: number,
): Schedule {
	const spans: Span[] = [];
	const net = new Lane();
	let t = 0;
	for (let i = 0; i < layers; i++) {
		spans.push({
			kind: "F",
			lane: 0,
			start: t,
			end: t + T_FWD,
			label: `F${i}`,
			note: `forward, layer ${i}`,
		});
		t += T_FWD;
	}
	let bucket: number[] = [];
	for (let i = layers - 1; i >= 0; i--) {
		spans.push({
			kind: "B",
			lane: 0,
			start: t,
			end: t + T_BWD,
			label: `B${i}`,
			note: `backward, layer ${i}`,
		});
		t += T_BWD;
		bucket.push(i);
		if (bucket.length === perBucket || i === 0) {
			const span = net.run(t, latency + comm * bucket.length);
			const name =
				bucket.length === 1
					? `${i}`
					: `${bucket[0]}–${bucket[bucket.length - 1]}`;
			spans.push({
				kind: "AR",
				lane: 1,
				...span,
				label: name,
				note: `all-reduce gradients, layer${bucket.length > 1 ? "s" : ""} ${name}`,
			});
			bucket = [];
		}
	}
	const start = Math.max(t, net.free);
	spans.push({
		kind: "U",
		lane: 0,
		start,
		end: start + T_OPT,
		label: "",
		note: "optimizer step",
	});
	return finish(["GPU compute", "network"], spans);
}

export interface FsdpOptions {
	prefetch: boolean;
	/** reshard_after_forward=False: no second gather. */
	keep?: boolean;
	/** Gathers stay in the server; the shards are all-reduced between servers. */
	hsdp?: boolean;
}

/** HSDP's fast lane against the network, and the GPUs per server. Both are illustrative. */
export const HSDP_SPEEDUP = 4;
export const HSDP_GPUS = 8;

/** `comm`: time to gather (or reduce-scatter) one layer over the network. */
export function fsdpSchedule(
	layers: number,
	comm: number,
	{ prefetch, keep = false, hsdp = false }: FsdpOptions,
): Schedule {
	const spans: Span[] = [];
	const near = new Lane(); // gathers and reduce-scatters
	const far = new Lane(); // HSDP's all-reduces
	const cost = hsdp ? comm / HSDP_SPEEDUP : comm;
	const gather = (i: number, ready: number, when: string): number => {
		const span = near.run(ready, cost);
		const note = `all-gather parameters, layer ${i} (${when})`;
		spans.push({ kind: "AG", lane: 1, ...span, label: `${i}`, note });
		return span.end;
	};

	let t = 0;
	let here = gather(0, 0, "forward");
	for (let i = 0; i < layers; i++) {
		const start = Math.max(t, here);
		t = start + T_FWD;
		spans.push({
			kind: "F",
			lane: 0,
			start,
			end: t,
			label: `F${i}`,
			note: `forward, layer ${i}`,
		});
		if (i + 1 < layers) here = gather(i + 1, prefetch ? start : t, "forward");
	}

	let reduced = 0; // end of the previous layer's reduce-scatter
	let last = 0;
	here = keep ? t : gather(layers - 1, t, "backward");
	for (let i = layers - 1; i >= 0; i--) {
		const start = Math.max(t, here);
		const end = start + T_BWD;
		spans.push({
			kind: "B",
			lane: 0,
			start,
			end,
			label: `B${i}`,
			note: `backward, layer ${i}`,
		});
		if (i > 0 && !keep && prefetch) here = gather(i - 1, start, "backward");
		t = Math.max(end, reduced); // wait for the one outstanding reduce-scatter
		const rs = near.run(t, cost);
		reduced = rs.end;
		last = Math.max(last, rs.end);
		spans.push({
			kind: "RS",
			lane: 1,
			...rs,
			label: `${i}`,
			note: `reduce-scatter gradients, layer ${i}`,
		});
		if (hsdp) {
			// An all-reduce sends twice what a gather does, but only of a 1/HSDP_GPUS shard.
			const ar = far.run(rs.end, (2 * comm) / HSDP_GPUS);
			last = Math.max(last, ar.end);
			spans.push({
				kind: "AR",
				lane: 2,
				...ar,
				label: `${i}`,
				note: `all-reduce this GPU's gradient shard, layer ${i}`,
			});
		}
		if (i > 0 && !keep && !prefetch) here = gather(i - 1, t, "backward");
		if (keep) here = t;
	}
	const start = Math.max(t, last);
	spans.push({
		kind: "U",
		lane: 0,
		start,
		end: start + T_OPT,
		label: "",
		note: "optimizer step",
	});
	return finish(
		hsdp ? ["GPU compute", "NVLink", "network"] : ["GPU compute", "network"],
		spans,
	);
}

/** Finish time of the last of `k` equal all-reduces spread over a backward pass of length `back`. */
export function bucketFinish(
	back: number,
	k: number,
	latency: number,
	transfer: number,
): number {
	const c = latency + transfer / k;
	return Math.max(back / k + k * c, back + c);
}

const W = 680;
const LEFT = 84;
const ROW = 34;

/** The schedule as an SVG, on a time axis of length `tMax`. */
export function drawSchedule(s: Schedule, tMax: number): string {
	const x = (t: number) => LEFT + ((W - LEFT - 6) * t) / tMax;
	const height = s.lanes.length * ROW + 20;
	const parts = [
		`<svg viewBox="0 0 ${W} ${height}" role="img" aria-label="Timeline of one training step, ${s.total.toFixed(1)} time units long">`,
	];
	s.lanes.forEach((name, i) => {
		const y = i * ROW + 4;
		parts.push(
			`<text class="co-lane" x="0" y="${y + 17}">${name}</text>`,
			`<rect class="co-track" x="${LEFT}" y="${y}" width="${(x(s.total) - LEFT).toFixed(1)}" height="26"/>`,
		);
	});
	for (const span of s.spans) {
		const y = span.lane * ROW + 4;
		const w = x(span.end) - x(span.start);
		const title = `${span.note}: ${span.start.toFixed(2)} to ${span.end.toFixed(2)}`;
		const text =
			w > span.label.length * 6.5 + 3
				? `<text x="${(x(span.start) + w / 2).toFixed(1)}" y="${y + 17}">${span.label}</text>`
				: "";
		parts.push(
			`<g class="co-span ${span.kind}"><title>${title}</title><rect x="${x(span.start).toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="26" rx="2"/>${text}</g>`,
		);
	}
	const end = x(s.total);
	const base = s.lanes.length * ROW;
	parts.push(
		`<line class="co-end" x1="${end.toFixed(1)}" x2="${end.toFixed(1)}" y1="0" y2="${base + 4}"/>`,
		`<text class="co-endtext" x="${end.toFixed(1)}" y="${base + 16}">done at ${s.total.toFixed(1)}</text>`,
		"</svg>",
	);
	return parts.join("");
}
