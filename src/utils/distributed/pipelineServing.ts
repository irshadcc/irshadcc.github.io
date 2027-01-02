// Pipeline parallelism without a backward pass, as in serving, used by PipelineServing.astro.
//
// Every stage takes one unit of time per step, and a result reaches the next stage after `hop`.
//
//   decode   `q` batches of sequences share p stages. A batch can only start its next token once
//            the last stage has produced the current one, so it has one step in flight at a time.
//   prefill  one prompt is cut into `q` chunks. All its tokens are known, so a chunk can start as
//            soon as the one before it has left the stage. A stage takes one unit for the whole
//            prompt and 1 / q for a chunk.

export type ServingMode = "decode" | "prefill";

export interface ServingConfig {
	mode: ServingMode;
	/** Pipeline stages. */
	p: number;
	/** Batches in flight (decode) or chunks of the prompt (prefill). */
	q: number;
	/** Time from one stage to the next, in stage times. */
	hop?: number;
}

export interface Block {
	stage: number;
	/** Batch, or chunk of the prompt. */
	item: number;
	/** Token the batch is producing; 0 in prefill. */
	token: number;
	start: number;
	end: number;
}

export interface ServingResult {
	config: Required<ServingConfig>;
	blocks: Block[];
	/** Time drawn. */
	horizon: number;
	/** Steady-state time between two tokens of a sequence, or time to the first token. */
	latency: number;
	/** Batch steps finished per stage time (decode), or prompts per stage time if they queue up. */
	throughput: number;
	/** Fraction of the time a GPU works: steady state in decode, until the first token in prefill. */
	busy: number;
}

export const DECODE_HORIZON = 24;

export function simulateServing(c: ServingConfig): ServingResult {
	const config = { hop: 0, ...c };
	const { mode, p, q, hop } = config;
	if (p < 1 || q < 1 || hop < 0)
		throw new Error("PipelineServing: need p, q >= 1 and hop >= 0");
	const work = mode === "decode" ? 1 : 1 / q;
	const tokens = mode === "decode" ? 60 : 1;
	const free = new Array(p).fill(0);
	const ready = new Array(q).fill(0);
	const finished: number[][] = Array.from({ length: q }, () => []);
	const blocks: Block[] = [];
	for (let token = 0; token < tokens; token++)
		for (let item = 0; item < q; item++) {
			let t = ready[item];
			for (let stage = 0; stage < p; stage++) {
				const start = Math.max(t, free[stage]);
				const end = start + work;
				blocks.push({ stage, item, token, start, end });
				free[stage] = end;
				t = end + hop;
			}
			// The sampled token travels from the last stage back to the first.
			ready[item] = t;
			finished[item].push(t - hop);
		}
	if (mode === "prefill") {
		const latency = finished[q - 1][0];
		return {
			config,
			blocks,
			horizon: latency,
			latency,
			throughput: 1,
			busy: 1 / latency,
		};
	}
	// Once the start-up is over, every batch produces a token per cycle.
	const f = finished[0];
	const latency = (f[tokens - 1] - f[tokens - 21]) / 20;
	return {
		config,
		blocks: blocks.filter((b) => b.start < DECODE_HORIZON),
		horizon: DECODE_HORIZON,
		latency,
		throughput: q / latency,
		busy: q / latency,
	};
}

const LETTERS = "ABCDEFGH";

/** The stages as rows of a timeline, one block per batch step or prompt chunk. */
export function drawServing(r: ServingResult): string {
	const { mode, p, q, hop } = r.config;
	const ROW = 26;
	const GAP = 5;
	const LEFT = 54;
	const W = 640;
	// Prefill keeps one scale for every chunk count, so that bars can be compared.
	const span = mode === "decode" ? r.horizon : p * (1 + hop);
	const unit = (W - LEFT - 10) / span;
	const H = p * (ROW + GAP) + 24;
	const x = (t: number) => LEFT + t * unit;
	const y = (d: number) => 2 + d * (ROW + GAP);
	const name = mode === "decode" ? "batches in flight" : "chunks of one prompt";
	const out = [
		`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${p} pipeline stages, ${q} ${name}">`,
	];
	for (let d = 0; d < p; d++)
		out.push(
			`<text class="dev" x="${LEFT - 8}" y="${y(d) + ROW / 2 + 4}">Stage ${d}</text>`,
			`<rect class="idle" x="${LEFT}" y="${y(d)}" width="${span * unit}" height="${ROW}"/>`,
		);
	for (const b of r.blocks) {
		const w = (Math.min(b.end, span) - b.start) * unit - 1;
		const label =
			mode === "decode" ? `${LETTERS[b.item]}${b.token + 1}` : `${b.item + 1}`;
		const what =
			mode === "decode"
				? `Batch ${LETTERS[b.item]}, token ${b.token + 1}`
				: `Chunk ${b.item + 1} of ${q}`;
		out.push(
			`<g class="op" data-item="${b.item}"><title>${what}, stage ${b.stage}</title>`,
			`<rect class="c${b.item % 6}" x="${x(b.start)}" y="${y(b.stage)}" width="${Math.max(1, w)}" height="${ROW}"/>`,
		);
		if (w > 14)
			out.push(
				`<text x="${x(b.start) + w / 2}" y="${y(b.stage) + ROW / 2 + 3.5}">${label}</text>`,
			);
		out.push("</g>");
	}
	const axis = y(p - 1) + ROW + 4;
	const step = mode === "decode" ? 4 : 1;
	out.push(
		`<line class="axis" x1="${LEFT}" y1="${axis}" x2="${x(span)}" y2="${axis}"/>`,
	);
	for (let t = 0; t <= span + 1e-9; t += step)
		out.push(
			`<line class="axis" x1="${x(t)}" y1="${axis}" x2="${x(t)}" y2="${axis + 4}"/>`,
			`<text class="tick" x="${x(t)}" y="${axis + 15}">${t}</text>`,
		);
	if (mode === "prefill")
		out.push(
			`<line class="done" x1="${x(r.latency)}" y1="0" x2="${x(r.latency)}" y2="${axis + 4}"/>`,
		);
	out.push("</svg>");
	return out.join("");
}

export function summarizeServing(
	r: ServingResult,
): { label: string; value: string }[] {
	const num = (x: number) => `${+x.toFixed(2)}`;
	const busy = {
		label: "Each GPU busy",
		value: `${(r.busy * 100).toFixed(0)}%`,
	};
	return r.config.mode === "decode"
		? [
				{ label: "Time per token", value: `${num(r.latency)} stage times` },
				{ label: "Batch steps per stage time", value: num(r.throughput) },
				busy,
			]
		: [
				{
					label: "Time to first token",
					value: `${num(r.latency)} stage times`,
				},
				{
					label: "Against one chunk",
					value: `${num(r.latency / (r.config.p * (1 + r.config.hop) - r.config.hop))}×`,
				},
				busy,
			];
}
