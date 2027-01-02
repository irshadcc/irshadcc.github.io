// Ring attention on a small sequence, used by RingAttentionSteps.astro.
//
// p ranks share L tokens. Each rank keeps the queries of its c = L / p tokens, and the key/value
// blocks move one rank to the right after every round, so in round i rank r meets the block that
// started on rank r - i. `planRing` counts the query-key pairs each rank has to compute in each
// round under three ways of giving tokens to ranks, and `drawRing` returns the figure's HTML, so
// the same code draws it at build time and in the browser.

export type Placement = "contiguous" | "paired" | "striped";

export interface RingConfig {
	p: number;
	/** Tokens; a multiple of 2p. */
	L: number;
	placement: Placement;
	causal: boolean;
}

export interface RingPlan extends RingConfig {
	/** Tokens per rank. */
	c: number;
	/** Token positions held by each rank, in increasing order. */
	tokens: number[][];
	/** source[i][r]: home rank of the key/value block that rank r holds in round i. */
	source: number[][];
	/** pairs[i][r]: query-key pairs rank r computes in round i. */
	pairs: number[][];
	/** Pairs of the slowest rank in each round, which is how long the round lasts. */
	length: number[];
}

/** Positions owned by rank r. */
export function tokensOf(
	r: number,
	p: number,
	L: number,
	how: Placement,
): number[] {
	const c = L / p;
	const range = (from: number, n: number) =>
		Array.from({ length: n }, (_, i) => from + i);
	if (how === "contiguous") return range(r * c, c);
	if (how === "striped") return range(0, c).map((i) => r + i * p);
	// Cut into 2p chunks and give rank r chunks r and 2p - 1 - r.
	const h = c / 2;
	return [...range(r * h, h), ...range((2 * p - 1 - r) * h, h)];
}

export const allowed = (q: number, k: number, causal: boolean) =>
	!causal || k <= q;

export function planRing(config: RingConfig): RingPlan {
	const { p, L, placement, causal } = config;
	if (p < 1 || L % (2 * p) !== 0)
		throw new Error(
			`ringAttention: L = ${L} is not a multiple of 2p, p = ${p}`,
		);
	const ranks = Array.from({ length: p }, (_, r) => r);
	const tokens = ranks.map((r) => tokensOf(r, p, L, placement));
	const source = ranks.map((i) => ranks.map((r) => (r - i + p) % p));
	const pairs = source.map((row) =>
		row.map((s, r) =>
			tokens[r].reduce(
				(n, q) => n + tokens[s].filter((k) => allowed(q, k, causal)).length,
				0,
			),
		),
	);
	return {
		...config,
		c: L / p,
		tokens,
		source,
		pairs,
		length: pairs.map((row) => Math.max(...row)),
	};
}

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

/** Pairs computed by each rank over all rounds. */
export const workPerRank = (plan: RingPlan) =>
	plan.tokens.map((_, r) => sum(plan.pairs.map((row) => row[r])));

/** Time of the whole ring in pairs, when a round ends with its slowest rank. */
export const ringTime = (plan: RingPlan) => sum(plan.length);

/** "0–3", "0–1, 14–15" or "0, 4, 8, 12". */
export function describeTokens(t: number[]): string {
	const runs: number[][] = [];
	for (const x of t) {
		const last = runs.at(-1);
		if (last && x === last[last.length - 1] + 1) last.push(x);
		else runs.push([x]);
	}
	return runs
		.map((r) => (r.length > 1 ? `${r[0]}–${r[r.length - 1]}` : `${r[0]}`))
		.join(", ");
}

const CELL = 17;
const HEAD = 19;

/** One rank's queries (rows) against the key/value block it holds (columns). */
function tile(plan: RingPlan, round: number, r: number): string {
	const s = plan.source[round][r];
	const q = plan.tokens[r];
	const k = plan.tokens[s];
	const side = HEAD + plan.c * CELL + 1;
	const mid = (i: number) => HEAD + (i + 0.5) * CELL;
	const heads = q
		.map(
			(t, i) =>
				`<text class="rk" x="${HEAD - 4}" y="${mid(i) + 3.5}" text-anchor="end">${t}</text>`,
		)
		.concat(
			k.map(
				(t, j) =>
					`<text class="rk" x="${mid(j)}" y="${HEAD - 6}" text-anchor="middle">${t}</text>`,
			),
		)
		.join("");
	const cells = q
		.flatMap((a, i) =>
			k.map(
				(b, j) =>
					`<rect class="${allowed(a, b, plan.causal) ? `c${s}` : "masked"}" x="${HEAD + j * CELL}" y="${HEAD + i * CELL}" width="${CELL - 1}" height="${CELL - 1}" rx="2"/>`,
			),
		)
		.join("");
	return `<svg viewBox="0 0 ${side} ${side}" width="${side}" height="${side}" role="img" aria-label="Rank ${r}: queries ${describeTokens(q)} against keys ${describeTokens(k)}, ${plan.pairs[round][r]} pairs">${heads}${cells}</svg>`;
}

/** The whole L × L matrix in sequence order, with the blocks computed up to this round. */
function map(plan: RingPlan, round: number): string {
	const { L, p } = plan;
	const u = 10;
	const home = new Array<number>(L);
	plan.tokens.forEach((t, r) => {
		for (const x of t) home[x] = r;
	});
	let cells = "";
	for (let q = 0; q < L; q++)
		for (let k = 0; k < L; k++) {
			const when = (home[q] - home[k] + p) % p;
			const cls = !allowed(q, k, plan.causal)
				? "masked"
				: when > round
					? "todo"
					: `c${home[k]}${when < round ? " past" : ""}`;
			cells += `<rect class="${cls}" x="${14 + k * u}" y="${14 + q * u}" width="${u - 1}" height="${u - 1}"/>`;
		}
	const size = 15 + L * u;
	return `<svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" role="img" aria-label="Pairs computed after round ${round}"><text class="rk" x="${14 + (L * u) / 2}" y="9" text-anchor="middle">key position →</text><text class="rk" transform="translate(9 ${14 + (L * u) / 2}) rotate(-90)" text-anchor="middle">← query position</text>${cells}</svg>`;
}

/** One bar per rank: busy time in each round, then waiting for the slowest rank. */
function timeline(plan: RingPlan, round: number): string {
	const scale = plan.p * plan.c * plan.c;
	const pct = (n: number) => `${(100 * n) / scale}%`;
	const rows = plan.tokens.map((_, r) => {
		const segs = plan.pairs.map((row, i) => {
			const state = i === round ? " now" : i > round ? " later" : "";
			const wait = plan.length[i] - row[r];
			const busy = row[r]
				? `<i class="busy c${plan.source[i][r]}${state}" style="width:${pct(row[r])}">${row[r]}</i>`
				: "";
			return `${busy}${wait ? `<i class="wait${state}" style="width:${pct(wait)}"></i>` : ""}`;
		});
		return `<div class="ra-row"><span>rank ${r}</span><div class="ra-track">${segs.join("")}</div></div>`;
	});
	return `<div class="ra-time">${rows.join("")}</div>`;
}

export function narrate(plan: RingPlan, round: number): string {
	const row = plan.pairs[round];
	const idle = row.flatMap((n, r) => (n === 0 ? [r] : []));
	const start =
		round === 0
			? "Every rank starts with its own key/value block."
			: `Every block has moved ${round} ${round === 1 ? "rank" : "ranks"} to the right.`;
	const same = row.every((n) => n === row[0]);
	const load = same
		? `All ranks compute ${row[0]} pairs, so nobody waits.`
		: idle.length
			? `${idle.length === 1 ? "Rank" : "Ranks"} ${idle.join(" and ")} ${idle.length === 1 ? "meets" : "meet"} only future tokens and ${idle.length === 1 ? "has" : "have"} nothing to do. The round still lasts ${plan.length[round]} pairs.`
			: `The ranks compute ${row.join(", ")} pairs. The round lasts ${plan.length[round]}.`;
	return `${start} ${load}`;
}

export function drawRing(plan: RingPlan, round: number): string {
	const total = ringTime(plan);
	const work = workPerRank(plan);
	const busy = sum(work) / (plan.p * total);
	const cards = plan.tokens
		.map((t, r) => {
			const s = plan.source[round][r];
			return `<div class="ra-card"><strong>rank ${r}</strong><span>queries ${describeTokens(t)}</span><span class="ra-kv c${s}">KV of rank ${s}</span>${tile(plan, round, r)}<span>${plan.pairs[round][r]} ${plan.pairs[round][r] === 1 ? "pair" : "pairs"}</span></div>`;
		})
		.join("");
	return `<div class="ra-cards">${cards}</div>
<p class="ra-say" aria-live="polite"><strong>Round ${round}.</strong> ${narrate(plan, round)}</p>
<div class="ra-lower"><div class="ra-map">${map(plan, round)}</div><div class="ra-right"><p>Time, in query-key pairs</p>${timeline(plan, round)}<p class="ra-sum">Whole ring: <b>${total}</b> pairs long, ranks busy <b>${Math.round(100 * busy)}%</b> of it. Work per rank: ${work.join(", ")}.</p></div></div>`;
}
