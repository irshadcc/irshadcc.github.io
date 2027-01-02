// A small causal attention layer for ReachExplorer.astro: which keys each query reads under full
// attention, DeepSeek sparse attention (DSA), native sparse attention (NSA) and a Mamba-2 layer.
// The 96 tokens are made up: each belongs to one of five topics that come in runs, and queries
// match keys of their own topic. Selection is then computed from these vectors with the rules of
// the papers, with sizes scaled down.

export type Mode = "full" | "dsa" | "nsa" | "mamba";

export const SIZE = 96;
/** DSA: keys kept, and cost of one indexer score in full reads (1/17 in DeepSeek-V3.2). */
export const TOP_K = 8;
export const INDEX_COST = 1 / 17;
/** NSA with compression blocks = stride = selection blocks, the simple case of the paper. */
export const BLOCK = 8;
export const BLOCKS_KEPT = 2;
export const WINDOW = 8;

const DIM = 12;
const SHARPNESS = 5;

function random(seed: number) {
	let s = seed;
	return () => {
		s = (s + 0x6d2b79f5) | 0;
		let t = Math.imul(s ^ (s >>> 15), 1 | s);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}
const dot = (a: number[], b: number[], dims = a.length) => {
	let s = 0;
	for (let i = 0; i < dims; i++) s += a[i] * b[i];
	return s;
};
export function softmax(x: number[]): number[] {
	const top = Math.max(...x);
	const e = x.map((v) => Math.exp(v - top));
	const sum = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / sum);
}

export interface Tokens {
	topic: number[];
	query: number[][];
	key: number[][];
	/** Share of the Mamba state that token t lets through, a_t. */
	decay: number[];
}

export function makeTokens(seed = 11): Tokens {
	const r = random(seed);
	const normal = () =>
		Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
	const topics = Array.from({ length: 5 }, () => {
		const v = Array.from({ length: DIM }, normal);
		const len = Math.sqrt(dot(v, v));
		return v.map((x) => x / len);
	});
	const topic: number[] = [];
	while (topic.length < SIZE) {
		let next = Math.floor(r() * 5);
		if (next === topic.at(-1)) next = (next + 1) % 5;
		const run = 4 + Math.floor(r() * 7);
		for (let i = 0; i < run && topic.length < SIZE; i++) topic.push(next);
	}
	const noisy = (k: number, amount: number) =>
		topics[k].map((x) => x + amount * normal());
	return {
		topic,
		query: topic.map((k) => noisy(k, 0.1)),
		key: topic.map((k) => noisy(k, 0.16)),
		decay: topic.map((k, t) => (t > 0 && k !== topic[t - 1] ? 0.72 : 0.95)),
	};
}

export interface Row {
	/** Weight full attention gives each earlier key (and the query's own). */
	weight: number[];
	/** Keys read one by one at full cost. */
	exact: boolean[];
	/** Of these, the ones read for NSA's sliding window. */
	window: boolean[];
	/** DSA's index score per key, 0 to 1; empty in other modes. */
	score: number[];
	/** NSA: softmax weight of each complete block's summary; empty in other modes. */
	summary: number[];
	/** Mamba: share of each token still in the state; empty in other modes. */
	left: number[];
	/** Work, in units of one key read at full cost. */
	cost: number;
	/** Full attention's weight on the keys read one by one. */
	covered: number;
}

/** Indices of the k largest values; ties go to the later one. */
export const topK = (x: number[], k: number) =>
	x
		.map((v, i) => [v, i])
		.sort((a, b) => b[0] - a[0] || b[1] - a[1])
		.slice(0, k)
		.map(([, i]) => i);

export function readRow(tok: Tokens, mode: Mode, t: number): Row {
	const n = t + 1;
	const q = tok.query[t];
	const keys = tok.key.slice(0, n);
	const weight = softmax(keys.map((k) => SHARPNESS * dot(q, k)));
	const row: Row = {
		weight,
		exact: new Array(n).fill(mode === "full"),
		window: new Array(n).fill(false),
		score: [],
		summary: [],
		left: [],
		cost: n,
		covered: 1,
	};
	if (mode === "dsa") {
		// The indexer sees half of the numbers and clips negative matches, like DSA's ReLU.
		const raw = keys.map((k) => Math.max(0, dot(q, k, DIM / 2)));
		const top = Math.max(...raw, 1e-9);
		row.score = raw.map((v) => v / top);
		for (const s of topK(raw, TOP_K)) row.exact[s] = true;
		row.cost = n * INDEX_COST + Math.min(n, TOP_K);
	} else if (mode === "nsa") {
		const blocks = Math.floor(n / BLOCK);
		// A summary is the mean of the block's keys here; the paper learns a small network.
		const means = Array.from({ length: blocks }, (_, b) =>
			q.map(
				(_, d) =>
					keys.slice(b * BLOCK, (b + 1) * BLOCK).reduce((s, k) => s + k[d], 0) /
					BLOCK,
			),
		);
		if (blocks > 0)
			row.summary = softmax(means.map((m) => SHARPNESS * dot(q, m)));
		const chosen = topK(row.summary, BLOCKS_KEPT);
		for (const b of chosen)
			for (let i = 0; i < BLOCK; i++) row.exact[b * BLOCK + i] = true;
		for (let s = Math.max(0, n - WINDOW); s < n; s++) {
			row.exact[s] = true;
			row.window[s] = true;
		}
		// Each branch reads its own keys, so a token in two branches is paid for twice.
		row.cost = blocks + chosen.length * BLOCK + Math.min(n, WINDOW);
	} else if (mode === "mamba") {
		let product = 1;
		row.left = new Array(n).fill(0);
		for (let s = t; s >= 0; s--) {
			row.left[s] = product;
			product *= tok.decay[s];
		}
		row.cost = 0;
	}
	row.covered = weight.reduce((s, w, i) => s + (row.exact[i] ? w : 0), 0);
	return row;
}

const pct = (v: number) => `${Math.round(100 * v)}%`;

export function describe(mode: Mode, t: number, row: Row): string {
	const n = t + 1;
	const exact = row.exact.filter(Boolean).length;
	if (mode === "full") return `Query ${t} reads all ${n} keys. Work: ${n}.`;
	if (mode === "mamba")
		return `Query ${t} reads no keys, only the state left by token ${Math.max(0, t - 1)}. Work does not depend on the position. Of token 0, ${row.left[0] < 0.005 ? "under 1%" : pct(row.left[0])} is left in the state.`;
	const share = `${pct(row.cost / n)} of full attention`;
	if (mode === "dsa")
		return `Query ${t} scores ${n} keys cheaply and reads ${exact} in full. Work: ${n}/17 + ${exact} = ${row.cost.toFixed(1)}, ${share}. The keys it reads hold ${pct(row.covered)} of the weight.`;
	const blocks = row.summary.length;
	const picked = Math.min(blocks, BLOCKS_KEPT) * BLOCK;
	return `Query ${t} reads ${blocks} summaries, ${picked} keys in chosen blocks and ${Math.min(n, WINDOW)} in the window. Work: ${row.cost}, ${share}. The keys it reads one by one hold ${pct(row.covered)} of the weight.`;
}

/** SVG path of unit cells [column, row], joined along rows. */
const cells = (list: [number, number][]) => {
	let d = "";
	for (let i = 0; i < list.length; ) {
		const [x, y] = list[i];
		let w = 1;
		while (list[i + w]?.[1] === y && list[i + w]?.[0] === x + w) w++;
		d += `M${x} ${y}h${w}v1h-${w}z`;
		i += w;
	}
	return d;
};

/** The whole layer, one row per query: what each query reads. */
export function drawMap(tok: Tokens, mode: Mode, selected: number): string {
	const tones: Record<string, [number, number][]> = {
		past: [],
		exact: [],
		window: [],
		s1: [],
		s2: [],
		s3: [],
	};
	for (let t = 0; t < SIZE; t++) {
		const row = readRow(tok, mode, t);
		for (let s = 0; s <= t; s++) {
			let tone = "past";
			if (row.window[s]) tone = "window";
			else if (row.exact[s]) tone = "exact";
			else if (mode === "mamba")
				tone =
					row.left[s] > 0.5
						? "s3"
						: row.left[s] > 0.2
							? "s2"
							: row.left[s] > 0.05
								? "s1"
								: "past";
			tones[tone].push([s, t]);
		}
	}
	const paths = Object.entries(tones)
		.map(([k, v]) => `<path class="rx-${k}" d="${cells(v)}"/>`)
		.join("");
	return `<svg viewBox="-0.6 -0.6 ${SIZE + 1.2} ${SIZE + 1.2}" role="img" aria-label="Queries as rows, keys as columns">${paths}<rect class="rx-row" x="-0.3" y="${selected - 0.3}" width="${selected + 1.6}" height="1.6"/></svg>`;
}

/** One lane of bars over the 96 positions; heights 0 to 1, `tone` names a class. */
export function drawLane(
	heights: number[],
	tone: (i: number) => string,
	width = 1,
): string {
	const bars = heights
		.map(
			(h, i) =>
				`<rect class="rx-${tone(i)}" x="${i * width + 0.08 * width}" y="${(10 * (1 - Math.max(h, 0.03))).toFixed(2)}" width="${0.84 * width}" height="${(10 * Math.max(h, 0.03)).toFixed(2)}"/>`,
		)
		.join("");
	return `<svg viewBox="0 0 ${SIZE} 10" preserveAspectRatio="none" aria-hidden="true">${bars}</svg>`;
}

export interface Lane {
	label: string;
	svg: string;
}
export function lanes(tok: Tokens, mode: Mode, t: number): Lane[] {
	const row = readRow(tok, mode, t);
	const top = Math.max(...row.weight);
	const out: Lane[] = [
		{
			label: "weight full attention gives each key",
			svg: drawLane(
				row.weight.map((w) => w / top),
				() => "weight",
			),
		},
	];
	if (mode === "dsa")
		out.push({
			label: "index score (cheap, every key)",
			svg: drawLane(row.score, () => "s2"),
		});
	if (mode === "nsa")
		out.push({
			label: "one summary per block of 8",
			svg: drawLane(
				row.summary.map((v) => v / Math.max(...row.summary)),
				() => "s2",
				BLOCK,
			),
		});
	out.push(
		mode === "mamba"
			? {
					label: "share of each token left in the state",
					svg: drawLane(row.left, () => "s3"),
				}
			: {
					label:
						mode === "nsa"
							? "keys read one by one: blocks, window"
							: "keys read in full",
					svg: drawLane(
						row.exact.map((e) => (e ? 1 : 0)),
						(i) => (row.window[i] ? "window" : row.exact[i] ? "exact" : "past"),
					),
				},
	);
	return out;
}
