// The tiled backward pass of attention on a 4-token example, for FlashBackwardSteps.astro.
//
// backwardStates walks the score matrix one tile at a time, down one column of tiles and then the
// next, as FlashAttention-2 assigns them to thread blocks. Each state holds the tile that was just
// recomputed (S, P, dP, dS) and the gradients summed so far: dK and dV belong to one thread block
// each, dQ collects from every one of them. drawBackward puts the gradients next to the rows and
// columns of the score matrix they belong to.

export type Matrix = number[][];

export interface BackwardInput {
	q: Matrix;
	k: Matrix;
	v: Matrix;
	dO: Matrix;
	/** Queries and keys per tile. */
	block: number;
}

export const BACKWARD_EXAMPLE: BackwardInput = {
	q: [
		[1, 0],
		[0, 1],
		[1, 1],
		[2, -1],
	],
	k: [
		[1, 0],
		[0, 1],
		[1, 1],
		[-1, 1],
	],
	v: [
		[1, 0],
		[0, 2],
		[1, 1],
		[2, 0],
	],
	dO: [
		[1, 0],
		[0, 1],
		[1, -1],
		[0, 1],
	],
	block: 2,
};

export interface Tile {
	/** Query tile and key tile; the key tile is also the thread block. */
	i: number;
	j: number;
	s: Matrix;
	p: Matrix;
	dP: Matrix;
	dS: Matrix;
}

export interface BackwardState {
	tile: Tile | null;
	/** dS where it has been computed, null elsewhere. */
	dS: (number | null)[][];
	dQ: Matrix;
	dK: Matrix;
	dV: Matrix;
}

const zeros = (r: number, c: number): Matrix =>
	Array.from({ length: r }, () => new Array<number>(c).fill(0));
const dot = (a: number[], b: number[]) =>
	a.reduce((sum, x, n) => sum + x * b[n], 0);

/** What the forward pass leaves behind: the output and one log-sum-exp per row. */
export function forward(x: BackwardInput): { out: Matrix; lse: number[] } {
	const scale = 1 / Math.sqrt(x.q[0].length);
	const lse: number[] = [];
	const out = x.q.map((q) => {
		const e = x.k.map((k) => Math.exp(dot(q, k) * scale));
		const sum = e.reduce((a, b) => a + b, 0);
		lse.push(Math.log(sum));
		return x.v[0].map(
			(_, c) =>
				dot(
					e,
					x.v.map((v) => v[c]),
				) / sum,
		);
	});
	return { out, lse };
}

/** D, the dot product of each row of dO with the same row of O. */
export function rowDots(x: BackwardInput): number[] {
	const { out } = forward(x);
	return x.dO.map((g, m) => dot(g, out[m]));
}

export function backwardStates(x: BackwardInput): BackwardState[] {
	const n = x.q.length;
	const m = x.k.length;
	const d = x.q[0].length;
	const b = x.block;
	const scale = 1 / Math.sqrt(d);
	const { lse } = forward(x);
	const D = rowDots(x);
	let state: BackwardState = {
		tile: null,
		dS: Array.from({ length: n }, () => new Array<number | null>(m).fill(null)),
		dQ: zeros(n, d),
		dK: zeros(m, d),
		dV: zeros(m, d),
	};
	const states = [state];
	for (let j = 0; j * b < m; j++)
		for (let i = 0; i * b < n; i++) {
			const next = structuredClone(state);
			const rows = Array.from({ length: b }, (_, r) => i * b + r).filter(
				(r) => r < n,
			);
			const cols = Array.from({ length: b }, (_, c) => j * b + c).filter(
				(c) => c < m,
			);
			const s = rows.map((r) => cols.map((c) => dot(x.q[r], x.k[c]) * scale));
			const p = rows.map((r, a) =>
				cols.map((_, e) => Math.exp(s[a][e] - lse[r])),
			);
			const dP = rows.map((r) => cols.map((c) => dot(x.dO[r], x.v[c])));
			const dS = rows.map((r, a) =>
				cols.map((_, e) => p[a][e] * (dP[a][e] - D[r])),
			);
			rows.forEach((r, a) => {
				cols.forEach((c, e) => {
					next.dS[r][c] = dS[a][e];
					for (let h = 0; h < d; h++) {
						next.dV[c][h] += p[a][e] * x.dO[r][h];
						next.dK[c][h] += dS[a][e] * x.q[r][h] * scale;
						next.dQ[r][h] += dS[a][e] * x.k[c][h] * scale;
					}
				});
			});
			next.tile = { i, j, s, p, dP, dS };
			states.push(next);
			state = next;
		}
	return states;
}

/** Two decimals, with a real minus sign and no negative zero. */
export const show = (x: number) => {
	const t = x.toFixed(2);
	return (Number(t) === 0 ? "0.00" : t).replace("-", "−");
};

/** The score matrix with dQ beside its rows and dK, dV below its columns. */
export function drawBackward(x: BackwardInput, st: BackwardState): string {
	const n = x.q.length;
	const m = x.k.length;
	const d = x.q[0].length;
	const W = 46;
	const H = 26;
	const LEFT = 62;
	const TOP = 40;
	const GAP = 7;
	const b = x.block;
	const xOf = (c: number) => LEFT + c * W + Math.floor(c / b) * GAP;
	const yOf = (r: number) => TOP + r * H + Math.floor(r / b) * GAP;
	const right = xOf(m - 1) + W;
	const bottom = yOf(n - 1) + H;
	const qx = right + 48;
	const out: string[] = [];
	const cell = (
		cx: number,
		cy: number,
		cls: string,
		text: string,
		title: string,
	) =>
		out.push(
			`<g class="cell ${cls}"><title>${title}</title><rect x="${cx}" y="${cy}" width="${W}" height="${H}"/><text x="${cx + W / 2}" y="${cy + H / 2 + 4}">${text}</text></g>`,
		);
	for (let j = 0; j * b < m; j++)
		out.push(
			`<text class="head" x="${xOf(j * b) + (W * b) / 2}" y="${TOP - 22}">thread block ${j}</text>`,
		);
	for (let c = 0; c < m; c++)
		out.push(
			`<text class="tick" x="${xOf(c) + W / 2}" y="${TOP - 7}">k${c}</text>`,
		);
	out.push(
		`<text class="head" x="${qx + (W * d) / 2}" y="${TOP - 22}">dQ (shared)</text>`,
	);
	const t = st.tile;
	for (let r = 0; r < n; r++) {
		out.push(
			`<text class="tick end" x="${LEFT - 8}" y="${yOf(r) + H / 2 + 4}">q${r}</text>`,
		);
		for (let c = 0; c < m; c++) {
			const val = st.dS[r][c];
			const j = Math.floor(c / b);
			const now = t && t.i === Math.floor(r / b) && t.j === j;
			cell(
				xOf(c),
				yOf(r),
				`${val === null ? "todo" : `b${j}`}${now ? " now" : ""}`,
				val === null ? "" : show(val),
				val === null
					? `query ${r}, key ${c}: not computed yet`
					: `dS, query ${r}, key ${c}: ${val.toFixed(4)}`,
			);
		}
		const hit = t && t.i === Math.floor(r / b);
		for (let h = 0; h < d; h++)
			cell(
				qx + h * W,
				yOf(r),
				`shared${hit ? " hit" : ""}`,
				show(st.dQ[r][h]),
				`dQ, query ${r}, component ${h}: ${st.dQ[r][h].toFixed(4)}`,
			);
	}
	const blocks: [string, Matrix][] = [
		["dK", st.dK],
		["dV", st.dV],
	];
	blocks.forEach(([name, mat], a) => {
		const y0 = bottom + 16 + a * (d * H + 10);
		out.push(
			`<text class="head end" x="${LEFT - 8}" y="${y0 + (d * H) / 2 + 4}">${name}ᵀ</text>`,
		);
		for (let c = 0; c < m; c++)
			for (let h = 0; h < d; h++) {
				const j = Math.floor(c / b);
				const began = t && t.j >= j;
				cell(
					xOf(c),
					y0 + h * H,
					`${began ? `b${j}` : "todo"}${t && t.j === j ? " hit" : ""}`,
					began ? show(mat[c][h]) : "",
					`${name}, key ${c}, component ${h}: ${mat[c][h].toFixed(4)}`,
				);
			}
	});
	if (t) {
		const y = yOf(t.i * b) + (H * b) / 2;
		const fromX = xOf(t.j * b + b - 1) + W;
		out.push(
			`<path class="flow" d="M${fromX + 2},${y} H${qx - 9}"/>`,
			`<path class="tip" d="M${qx - 10},${y - 4.5} l8,4.5 l-8,4.5 Z"/>`,
			`<text class="add" x="${(right + qx) / 2 - 4}" y="${y - 7}">+=</text>`,
		);
	}
	const width = qx + d * W + 8;
	const height = bottom + 16 + 2 * (d * H + 10);
	return `<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="dS tile by tile, with dQ beside its rows and dK and dV below its columns">${out.join("")}</svg>`;
}

const grid = (mat: Matrix) =>
	`<table><tbody>${mat.map((r) => `<tr>${r.map((c) => `<td>${show(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

/** The current tile's four small matrices and how each is made, as HTML. */
export function describeTile(x: BackwardInput, st: BackwardState): string {
	const t = st.tile;
	const D = rowDots(x);
	if (!t)
		return `<p>Before the loop, a small kernel computes <b>D</b> = row sums of dO ∘ O: ${D.map(show).join(", ")}. The LSE of each row is saved from the forward pass.</p>`;
	const parts: [string, string, Matrix][] = [
		["S", "Q Kᵀ / √d", t.s],
		["P", "e^(S − LSE)", t.p],
		["dP", "dO Vᵀ", t.dP],
		["dS", "P ∘ (dP − D)", t.dS],
	];
	return `<div class="mats">${parts.map(([n, f, mat]) => `<div><b>${n}</b><small>${f}</small>${grid(mat)}</div>`).join("")}</div>`;
}
