// Logic behind the systolic-array figures: cycle-accurate models of a weight-stationary and an
// output-stationary array, one processing element (PE) with two weight banks, and the gate-level
// arithmetic of a signed 8-bit multiply-add (Baugh-Wooley partial products, Dadda reduction).
// Checked against Verilog versions of the same circuits run in Icarus Verilog.

export type Matrix = number[][];
export type Flow = "ws" | "os";

export interface Cell {
	/** Index of the wave this PE works on: input vector t (ws) or inner index k (os); -1 = idle. */
	wave: number;
	/** Operand that moves right. */
	a: number;
	/** ws: the weight held here. os: the operand that moves down. */
	b: number;
	/** ws: partial sum arriving from above. os: value in the accumulator before this cycle. */
	before: number;
	/** before + a * b */
	after: number;
}

export interface Chip {
	value: number;
	wave: number;
	/** Row (left edge) or column (top edge) it is waiting for. */
	lane: number;
	/** Cycles until it enters the array; 1 = next cycle. */
	wait: number;
}

export interface Frame {
	phase: "load" | "compute" | "done";
	/** Cycle within the phase. */
	cycle: number;
	cells: Cell[][];
	/** ws while loading: weight held in each PE's register at the end of the cycle, or null. */
	weights: (number | null)[][];
	left: Chip[];
	top: Chip[];
	/** Results complete by the end of this cycle (null = not yet). */
	out: (number | null)[][];
}

export interface Simulation {
	flow: Flow;
	n: number;
	frames: Frame[];
	result: Matrix;
}

export const matmul = (a: Matrix, b: Matrix): Matrix =>
	a.map((row) =>
		b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)),
	);

const grid = <T>(r: number, c: number, f: (i: number, j: number) => T): T[][] =>
	Array.from({ length: r }, (_, i) =>
		Array.from({ length: c }, (_, j) => f(i, j)),
	);

/** Cycles in which at least one PE computes, for `len` waves through an r x c array. */
export const computeCycles = (len: number, r: number, c: number) =>
	len + r + c - 2;

/** Share of PE-cycles doing useful work for one tile that waits for its own weight load. */
export const utilisation = (len: number, n: number) => len / (len + 3 * n - 2);

/** Y = A W with W (n x n) held in the PEs and the rows of A (t x n) streamed in. */
export function simulateWs(A: Matrix, W: Matrix): Simulation {
	const n = W.length;
	const T = A.length;
	const result = matmul(A, W);
	const frames: Frame[] = [];
	const idle = (i: number, j: number): Cell => ({
		wave: -1,
		a: 0,
		b: W[i][j],
		before: 0,
		after: 0,
	});
	const noOut = () => grid<number | null>(T, n, () => null);
	const waiting = (now: number): Chip[] =>
		A.flatMap((row, t) =>
			row.map((value, i) => ({ value, wave: t, lane: i, wait: t + i - now })),
		).filter((c) => c.wait > 0);

	// Loading: the weights shift down one row per cycle, bottom row first.
	for (let c = 0; c < n; c++) {
		frames.push({
			phase: "load",
			cycle: c,
			cells: grid(n, n, idle),
			weights: grid(n, n, (i, j) => (i <= c ? W[n - 1 - c + i][j] : null)),
			left: waiting(-1),
			top: W.flatMap((row, r) =>
				row.map((value, j) => ({
					value,
					wave: -1,
					lane: j,
					wait: n - 1 - r - c,
				})),
			).filter((x) => x.wait > 0),
			out: noOut(),
		});
	}

	// Computing: registers between PEs hold last cycle's a and partial sum.
	let aReg = grid<{ v: number; t: number }>(n, n, () => ({ v: 0, t: -1 }));
	let pReg = grid(n, n, () => 0);
	const out = noOut();
	const total = computeCycles(T, n, n);
	for (let c = 0; c < total; c++) {
		const cells = grid<Cell>(n, n, (i, j) => {
			const t = c - i;
			const src =
				j > 0
					? aReg[i][j - 1]
					: t >= 0 && t < T
						? { v: A[t][i], t }
						: { v: 0, t: -1 };
			const before = i > 0 ? pReg[i - 1][j] : 0;
			return {
				wave: src.t,
				a: src.v,
				b: W[i][j],
				before,
				after: before + src.v * W[i][j],
			};
		});
		aReg = cells.map((r) => r.map((x) => ({ v: x.a, t: x.wave })));
		pReg = cells.map((r) => r.map((x) => x.after));
		for (let j = 0; j < n; j++) {
			const x = cells[n - 1][j];
			if (x.wave >= 0) out[x.wave][j] = x.after;
		}
		frames.push({
			phase: "compute",
			cycle: c,
			cells,
			weights: W,
			left: waiting(c),
			top: [],
			out: out.map((r) => [...r]),
		});
	}
	return { flow: "ws", n, frames, result };
}

/** Y = A B with Y accumulated in place; A enters from the left, B from the top. */
export function simulateOs(A: Matrix, B: Matrix): Simulation {
	const n = A.length;
	const K = B.length;
	const result = matmul(A, B);
	const frames: Frame[] = [];
	const none = { v: 0, k: -1 };
	let aReg = grid(n, n, () => none);
	let bReg = grid(n, n, () => none);
	const acc = grid(n, n, () => 0);
	const total = computeCycles(K, n, n);
	const out = grid<number | null>(n, n, () => null);
	for (let c = 0; c < total; c++) {
		const cells = grid<Cell>(n, n, (i, j) => {
			const ka = c - i;
			const kb = c - j;
			const a =
				j > 0
					? aReg[i][j - 1]
					: ka >= 0 && ka < K
						? { v: A[i][ka], k: ka }
						: none;
			const b =
				i > 0
					? bReg[i - 1][j]
					: kb >= 0 && kb < K
						? { v: B[kb][j], k: kb }
						: none;
			if (a.k !== b.k) throw new Error("operands met out of step");
			return {
				wave: a.k,
				a: a.v,
				b: b.v,
				before: acc[i][j],
				after: acc[i][j] + a.v * b.v,
			};
		});
		aReg = cells.map((r) => r.map((x) => ({ v: x.a, k: x.wave })));
		bReg = cells.map((r) => r.map((x) => ({ v: x.b, k: x.wave })));
		cells.forEach((r, i) =>
			r.forEach((x, j) => {
				acc[i][j] = x.after;
				if (x.wave === K - 1) out[i][j] = x.after;
			}),
		);
		frames.push({
			phase: "compute",
			cycle: c,
			cells,
			weights: grid(n, n, () => null),
			left: A.flatMap((row, i) =>
				row.map((value, k) => ({ value, wave: k, lane: i, wait: k + i - c })),
			).filter((x) => x.wait > 0),
			top: B.flatMap((row, k) =>
				row.map((value, j) => ({ value, wave: k, lane: j, wait: k + j - c })),
			).filter((x) => x.wait > 0),
			out: out.map((r) => [...r]),
		});
	}
	return { flow: "os", n, frames, result };
}

// ---------------------------------------------------------------- one PE

export interface PeInput {
	a: number;
	p: number;
	w: number;
	sel: 0 | 1;
	ld: 0 | 1;
}
export interface PeRegs {
	a: number;
	p: number;
	w: number;
	w0: number;
	w1: number;
}

/** One clock edge of the PE in the post's `pe.v`. */
export function stepPe(r: PeRegs, x: PeInput): PeRegs {
	const active = x.sel ? r.w1 : r.w0;
	return {
		a: x.a,
		p: x.p + x.a * active,
		w: x.sel ? r.w0 : r.w1,
		w0: x.ld && x.sel ? x.w : r.w0,
		w1: x.ld && !x.sel ? x.w : r.w1,
	};
}

/** Register contents before each cycle's edge; one longer than the inputs. */
export function tracePe(start: PeRegs, inputs: PeInput[]): PeRegs[] {
	const out = [start];
	for (const x of inputs) out.push(stepPe(out[out.length - 1], x));
	return out;
}

// ---------------------------------------------------------------- multiply-add

/** Bits of the partial sum, and so of the whole compressor tree. */
export const WIDTH = 20;

export type BitKind = "and" | "nand" | "const" | "psum" | "sum" | "carry";
export interface Bit {
	v: 0 | 1;
	kind: BitKind;
	/** How it was made, e.g. "a3·w5". */
	label: string;
}
/** One full adder (3 bits) or half adder (2 bits) applied to a column. */
export interface Compressor {
	col: number;
	/** Indices into the column's bits. */
	from: number[];
}
export interface Stage {
	/** cols[c] = bits of weight 2^c. */
	cols: Bit[][];
	/** Compressors that turn this stage into the next one. */
	compressors: Compressor[];
}

const bit = (x: number, i: number): 0 | 1 => ((x >> i) & 1) as 0 | 1;

/** Value of a set of columns, wrapped to a signed WIDTH-bit number. */
export function columnsValue(cols: Bit[][]): number {
	const m = 2 ** WIDTH;
	const s = cols.reduce(
		(acc, col, c) => acc + col.reduce((k, b) => k + b.v, 0) * 2 ** c,
		0,
	);
	const r = s % m;
	return r >= m / 2 ? r - m : r;
}

/** Baugh-Wooley partial products of signed 8-bit a * w, plus the bits of p. */
export function partialProducts(a: number, w: number, p: number): Bit[][] {
	const cols: Bit[][] = Array.from({ length: WIDTH }, () => []);
	for (let j = 0; j < 8; j++)
		for (let i = 0; i < 8; i++) {
			const and = bit(a, i) & bit(w, j);
			const inverted = (i === 7) !== (j === 7);
			cols[i + j].push({
				v: (inverted ? 1 - and : and) as 0 | 1,
				kind: inverted ? "nand" : "and",
				label: `${inverted ? "NOT " : ""}(a${i} AND w${j})`,
			});
		}
	for (const c of [8, 15, 16, 17, 18, 19])
		cols[c].push({
			v: 1,
			kind: "const",
			label: "constant 1 (sign correction)",
		});
	for (let c = 0; c < WIDTH; c++)
		cols[c].push({
			v: bit(p, c),
			kind: "psum",
			label: `p${c} (partial sum in)`,
		});
	return cols;
}

/** Dadda reduction until no column has more than two bits. */
export function reduceColumns(first: Bit[][]): Stage[] {
	const targets = [2];
	const tallest = Math.max(...first.map((c) => c.length));
	while (targets[0] < tallest) targets.unshift(Math.floor(targets[0] * 1.5));
	targets.shift();
	const stages: Stage[] = [];
	let cols = first;
	for (const d of targets) {
		const next: Bit[][] = cols.map(() => []);
		const compressors: Compressor[] = [];
		for (let c = 0; c < WIDTH; c++) {
			// Carries from column c-1 already sit in next[c] and count towards the height.
			let used = 0;
			let height = cols[c].length + next[c].length;
			while (height > d) {
				const size = height === d + 1 ? 2 : 3;
				const from = Array.from({ length: size }, (_, k) => used + k);
				used += size;
				height -= size - 1;
				const ones = from.reduce((s, k) => s + cols[c][k].v, 0);
				compressors.push({ col: c, from });
				next[c].push({
					v: (ones & 1) as 0 | 1,
					kind: "sum",
					label: `sum of ${size} bits`,
				});
				if (c + 1 < WIDTH)
					next[c + 1].push({
						v: (ones >> 1) as 0 | 1,
						kind: "carry",
						label: `carry from column ${c}`,
					});
			}
			next[c].push(...cols[c].slice(used));
		}
		stages.push({ cols, compressors });
		cols = next;
	}
	stages.push({ cols, compressors: [] });
	return stages;
}
