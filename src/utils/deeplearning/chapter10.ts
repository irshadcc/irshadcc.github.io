// Logic of the Ch. 10 figures (convolutional networks): convolution, pooling and transposed
// convolution on small grids with the cells each step touches, output sizes, receptive fields,
// Gabor filters, intersection-over-union and non-max suppression. Checked against PyTorch.

export type Grid = number[][];

/** Output length for input n, kernel m, padding p and stride s. */
export const outSize = (n: number, m: number, p: number, s: number) =>
	n + 2 * p < m ? 0 : Math.floor((n + 2 * p - m) / s) + 1;

/** One step of a grid figure: the cells it reads, the cells it writes, and the arithmetic. */
export interface GridStep {
	/** Top-left corner and side of the block in the (padded) input. */
	from: [number, number];
	fromSize: number;
	to: [number, number];
	toSize: number;
	text: string;
	/** Output after this step; null marks a cell not written yet. */
	out: (number | null)[][];
}

export const pad = (x: Grid, p: number): Grid => {
	const w = x[0].length + 2 * p;
	const zeros = () => Array.from({ length: p }, () => new Array(w).fill(0));
	const side = new Array(p).fill(0);
	return [...zeros(), ...x.map((r) => [...side, ...r, ...side]), ...zeros()];
};

const blank = (r: number, c: number): (number | null)[][] =>
	Array.from({ length: r }, () => new Array(c).fill(null));
const num = (v: number) => String(Math.round(v * 100) / 100).replace("-", "−");
const signed = (v: number) => (v < 0 ? `(${num(v)})` : num(v));

/** Slide a window over the input; `f` turns the block under it into a value and its arithmetic. */
function slide(
	x: Grid,
	m: number,
	s: number,
	f: (block: Grid) => [number, string],
): GridStep[] {
	const rows = outSize(x.length, m, 0, s);
	const cols = outSize(x[0].length, m, 0, s);
	let out = blank(rows, cols);
	const steps: GridStep[] = [];
	for (let j = 0; j < rows; j++)
		for (let k = 0; k < cols; k++) {
			const block = x
				.slice(j * s, j * s + m)
				.map((r) => r.slice(k * s, k * s + m));
			const [v, text] = f(block);
			out = out.map((r) => [...r]);
			out[j][k] = v;
			steps.push({
				from: [j * s, k * s],
				fromSize: m,
				to: [j, k],
				toSize: 1,
				text: `C(${j + 1}, ${k + 1}) = ${text} = ${num(v)}`,
				out,
			});
		}
	return steps;
}

/** Equation (10.2) with padding p and stride s. The input is padded first. */
export const convSteps = (x: Grid, w: Grid, p: number, s: number) =>
	slide(pad(x, p), w.length, s, (b) => {
		const terms = w.flatMap((r, l) => r.map((v, m) => [b[l][m], v]));
		return [
			terms.reduce((a, [q, v]) => a + q * v, 0),
			terms
				.filter(([, v]) => v !== 0)
				.map(([q, v]) => `${signed(q)}·${signed(v)}`)
				.join(" + "),
		];
	});

export const poolSteps = (
	x: Grid,
	m: number,
	s: number,
	kind: "max" | "average",
) =>
	slide(x, m, s, (b) => {
		const v = b.flat();
		const list = v.map(num).join(", ");
		return kind === "max"
			? [Math.max(...v), `max(${list})`]
			: [v.reduce((a, q) => a + q, 0) / v.length, `average(${list})`];
	});

/** Transposed convolution: every input value stamps a scaled kernel; overlaps are added. */
export function transposeSteps(x: Grid, w: Grid, s: number): GridStep[] {
	const m = w.length;
	let out = blank((x.length - 1) * s + m, (x[0].length - 1) * s + m);
	return x.flatMap((row, j) =>
		row.map((v, k) => {
			out = out.map((r) => [...r]);
			w.forEach((r, a) =>
				r.forEach((q, b) => {
					const [y, z] = [j * s + a, k * s + b];
					out[y][z] = (out[y][z] ?? 0) + v * q;
				}),
			);
			return {
				from: [j, k] as [number, number],
				fromSize: 1,
				to: [j * s, k * s] as [number, number],
				toSize: m,
				text: `input (${j + 1}, ${k + 1}) = ${num(v)}: add ${num(v)} × kernel to the marked block`,
				out,
			};
		}),
	);
}

export const conv1d = (x: number[], w: number[], b = 0) =>
	x
		.slice(0, x.length - w.length + 1)
		.map((_, j) => w.reduce((a, v, l) => a + v * x[j + l], b));

export const relu = (v: number) => Math.max(0, v);

export const maxPool1d = (x: number[], m: number) =>
	Array.from({ length: Math.floor(x.length / m) }, (_, j) =>
		Math.max(...x.slice(j * m, j * m + m)),
	);

/** Input units seen by one unit after `layers` layers of kernel m and stride s. */
export function receptiveField(layers: number, m: number, s: number): number {
	let r = 1;
	for (let l = 0; l < layers; l++) r += (m - 1) * s ** l;
	return r;
}

/** Gabor filter (10.6)–(10.8) on an n × n kernel over [-1.6, 1.6]², centred at 0. */
export function gabor(
	n: number,
	theta: number,
	omega: number,
	phi = 0,
	alpha = 1.6,
	beta = 1.6,
): Grid {
	const at = (i: number) => -1.6 + (3.2 * i) / (n - 1);
	return Array.from({ length: n }, (_, i) =>
		Array.from({ length: n }, (_, j) => {
			const x = at(j) * Math.cos(theta) + at(i) * Math.sin(theta);
			const y = -at(j) * Math.sin(theta) + at(i) * Math.cos(theta);
			return (
				Math.exp(-alpha * x * x - beta * y * y) * Math.sin(omega * x + phi)
			);
		}),
	);
}

/** Left, top, right, bottom. */
export type Box = [number, number, number, number];

const areaOf = (b: Box) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);

export function overlap(a: Box, b: Box) {
	const inter: Box = [
		Math.max(a[0], b[0]),
		Math.max(a[1], b[1]),
		Math.min(a[2], b[2]),
		Math.min(a[3], b[3]),
	];
	const i = inter[2] > inter[0] && inter[3] > inter[1] ? areaOf(inter) : 0;
	const union = areaOf(a) + areaOf(b) - i;
	return { box: i > 0 ? inter : null, inter: i, union, iou: i / union };
}

export interface Detection {
	cls: string;
	p: number;
	box: Box;
}

export interface NmsStep {
	/** Index of the box accepted now, or -1 for the first and last step. */
	pick: number;
	/** State of every box: waiting, kept, removed, or below the probability threshold. */
	state: ("open" | "kept" | "gone" | "low")[];
	removed: number[];
}

/** Non-max suppression, one accepted box per step, per class. */
export function nmsSteps(d: Detection[], minP: number, maxIou: number) {
	let state = d.map((b) => (b.p < minP ? "low" : "open")) as NmsStep["state"];
	const steps: NmsStep[] = [{ pick: -1, state, removed: [] }];
	while (state.includes("open")) {
		let pick = -1;
		d.forEach((b, i) => {
			if (state[i] === "open" && (pick < 0 || b.p > d[pick].p)) pick = i;
		});
		const removed: number[] = [];
		state = state.map((s, i) => {
			if (i === pick) return "kept";
			const hit =
				s === "open" &&
				d[i].cls === d[pick].cls &&
				overlap(d[i].box, d[pick].box).iou > maxIou;
			if (hit) removed.push(i);
			return hit ? "gone" : s;
		});
		steps.push({ pick, state, removed });
	}
	return steps;
}
