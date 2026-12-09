// Block-wise absmax quantization of a weight vector to a 4- or 8-bit code book, as used by
// QuantBlock.astro. Each block of `blockSize` weights is divided by its largest absolute value
// (the block's scale), every scaled weight is replaced by the nearest level of the code book,
// and dequantization multiplies back by the scale.
// The NF4 and FP4 code books are the ones hard-coded in bitsandbytes 0.50.2
// (`get_4bit_type("nf4")`, `get_4bit_type("fp4")` normalized to [-1, 1]); int4 is the symmetric
// grid k/7 and int8 the grid k/127, k an integer.

export const NF4: number[] = [
	-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
	-0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
	0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
	0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
	0.7229568362236023, 1.0,
];

// bitsandbytes FP4 (1 sign, 2 exponent, 1 mantissa bit) magnitudes 0, 0.0625, 2, 3, 4, 6, 8, 12,
// divided by 12. Zero appears once here (the format also has −0).
const FP4_MAG = [0, 0.0625, 2, 3, 4, 6, 8, 12].map((v) => v / 12);
export const FP4: number[] = [
	...FP4_MAG.slice(1)
		.map((v) => -v)
		.reverse(),
	...FP4_MAG,
];

export const INT4: number[] = Array.from({ length: 15 }, (_, i) => (i - 7) / 7);
export const INT8: number[] = Array.from(
	{ length: 255 },
	(_, i) => (i - 127) / 127,
);

export const CODEBOOKS: Record<string, number[]> = {
	int4: INT4,
	fp4: FP4,
	nf4: NF4,
	int8: INT8,
};

/** Index of the level nearest to v (levels sorted ascending); ties go to the lower level. */
export function nearest(levels: readonly number[], v: number): number {
	let lo = 0;
	let hi = levels.length - 1;
	while (hi - lo > 1) {
		const mid = (lo + hi) >> 1;
		if (levels[mid] <= v) lo = mid;
		else hi = mid;
	}
	return Math.abs(v - levels[lo]) <= Math.abs(levels[hi] - v) ? lo : hi;
}

export interface Quantized {
	/** Dequantized weights. */
	values: number[];
	/** Code (index into the code book) of each weight. */
	codes: number[];
	/** One absmax scale per block. */
	scales: number[];
}

export function quantize(
	w: readonly number[],
	levels: readonly number[],
	blockSize: number,
): Quantized {
	const values: number[] = [];
	const codes: number[] = [];
	const scales: number[] = [];
	for (let start = 0; start < w.length; start += blockSize) {
		const block = w.slice(start, start + blockSize);
		const s = Math.max(...block.map(Math.abs)) || 1;
		scales.push(s);
		for (const v of block) {
			const k = nearest(levels, v / s);
			codes.push(k);
			values.push(levels[k] * s);
		}
	}
	return { values, codes, scales };
}

/** Mean squared error, optionally skipping some indices (e.g. an injected outlier). */
export function mse(
	a: readonly number[],
	b: readonly number[],
	skip: readonly number[] = [],
): number {
	let s = 0;
	let n = 0;
	for (let i = 0; i < a.length; i++) {
		if (skip.includes(i)) continue;
		s += (a[i] - b[i]) ** 2;
		n++;
	}
	return s / n;
}

/** Entropy in bits of the empirical distribution of codes. */
export function codeEntropy(codes: readonly number[], nLevels: number): number {
	const counts = new Array(nLevels).fill(0);
	for (const c of codes) counts[c]++;
	let h = 0;
	for (const c of counts) {
		if (c === 0) continue;
		const p = c / codes.length;
		h -= p * Math.log2(p);
	}
	return h;
}

/** Seeded standard normal samples (mulberry32 + Box–Muller). */
export function gaussians(n: number, seed: number): number[] {
	let t = seed >>> 0;
	const rand = () => {
		t = (t + 0x6d2b79f5) >>> 0;
		let r = Math.imul(t ^ (t >>> 15), 1 | t);
		r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
		return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
	};
	const out: number[] = [];
	while (out.length < n) {
		const u = rand() || 1e-12;
		const v = rand();
		const rad = Math.sqrt(-2 * Math.log(u));
		out.push(rad * Math.cos(2 * Math.PI * v), rad * Math.sin(2 * Math.PI * v));
	}
	return out.slice(0, n);
}
