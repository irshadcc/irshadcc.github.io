// Logic of MatrixMemory.astro: one d × d weight matrix used as a memory for random facts.
// A fact is a pair of random unit vectors, a question (key) and an answer (value). It is stored
// by adding the outer product value · keyᵀ, and read back by multiplying the matrix by the key
// and scoring the result against every possible answer. Seeded, so the figure and the text of
// the post show the same numbers.
import { type Rng, gaussian, mulberry32 } from "../experimentation/nullWorld";

/** The first facts carry names; the rest are only numbered. */
export const NAMED: [question: string, answer: string][] = [
	["the Eiffel Tower", "Paris"],
	["Mozart", "Austria"],
	["sushi", "Japan"],
	["the kangaroo", "Australia"],
	["the Kremlin", "Moscow"],
	["penicillin", "Fleming"],
	["Hamlet", "Shakespeare"],
	["table salt", "sodium chloride"],
];

export interface Memory {
	d: number;
	/** Number of possible answers. */
	V: number;
	/** Row j is the question of fact j. */
	keys: Float32Array;
	/** Row v is the vector of answer v. */
	answers: Float32Array;
	/** The right answer of fact j. */
	answerOf: number[];
}

function unitRows(rows: number, d: number, rng: Rng): Float32Array {
	const out = new Float32Array(rows * d);
	for (let i = 0; i < rows; i++) {
		let s = 0;
		for (let j = 0; j < d; j++) {
			const g = gaussian(rng);
			out[i * d + j] = g;
			s += g * g;
		}
		s = Math.sqrt(s);
		for (let j = 0; j < d; j++) out[i * d + j] /= s;
	}
	return out;
}

export function makeMemory(
	d: number,
	facts: number,
	V = 1000,
	seed = 7,
): Memory {
	const rng = mulberry32(seed);
	const keys = unitRows(facts, d, rng);
	const answers = unitRows(V, d, rng);
	const answerOf = Array.from({ length: facts }, (_, j) =>
		j < NAMED.length ? j : Math.floor(rng() * V),
	);
	return { d, V, keys, answers, answerOf };
}

export const questionName = (j: number) => NAMED[j]?.[0] ?? `question ${j}`;
export const answerName = (v: number) => NAMED[v]?.[1] ?? `answer ${v}`;

/** The weights after storing the first n facts: the sum of their outer products. */
export function store(m: Memory, n: number): Float32Array {
	const { d } = m;
	const W = new Float32Array(d * d);
	for (let j = 0; j < n; j++) {
		const v = m.answerOf[j] * d;
		for (let r = 0; r < d; r++) {
			const a = m.answers[v + r];
			for (let c = 0; c < d; c++) W[r * d + c] += a * m.keys[j * d + c];
		}
	}
	return W;
}

/** The score of every possible answer when the matrix is asked question j. */
export function ask(m: Memory, W: Float32Array, j: number): Float32Array {
	const { d, V } = m;
	const y = new Float32Array(d);
	for (let r = 0; r < d; r++) {
		let s = 0;
		for (let c = 0; c < d; c++) s += W[r * d + c] * m.keys[j * d + c];
		y[r] = s;
	}
	const out = new Float32Array(V);
	for (let v = 0; v < V; v++) {
		let s = 0;
		for (let r = 0; r < d; r++) s += m.answers[v * d + r] * y[r];
		out[v] = s;
	}
	return out;
}

/** Index of the highest score, leaving out one answer if asked to. */
export function highest(scores: Float32Array, except = -1): number {
	let best = -1;
	for (let v = 0; v < scores.length; v++)
		if (v !== except && (best < 0 || scores[v] > scores[best])) best = v;
	return best;
}

/** How many of the facts from..to come back as the highest-scoring answer. */
export function countRecalled(
	m: Memory,
	W: Float32Array,
	from: number,
	to: number,
): number {
	let ok = 0;
	for (let j = from; j < to; j++)
		if (highest(ask(m, W, j)) === m.answerOf[j]) ok++;
	return ok;
}

/**
 * Predicted standard deviation of a wrong answer's score. Its chance overlap with the right
 * answer has variance 1/d, and each of the n − 1 other facts adds 1/d².
 */
export const wrongSpread = (n: number, d: number) =>
	Math.sqrt(1 / d + (n - 1) / d ** 2);

/** Straight-line interpolation in a table of [x, y] rows sorted by x. */
export function interpolate(table: number[][], x: number): number {
	const i = table.findIndex((row) => row[0] >= x);
	if (i === 0) return table[0][1];
	if (i < 0) return table[table.length - 1][1];
	const [x0, y0] = table[i - 1];
	const [x1, y1] = table[i];
	return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
}

/** Counts of values in equal bins over [lo, hi]; values outside go to the end bins. */
export function histogram(
	values: ArrayLike<number>,
	lo: number,
	hi: number,
	bins: number,
): number[] {
	const out = new Array<number>(bins).fill(0);
	for (let i = 0; i < values.length; i++) {
		const b = Math.floor(((values[i] - lo) / (hi - lo)) * bins);
		out[Math.max(0, Math.min(bins - 1, b))]++;
	}
	return out;
}
