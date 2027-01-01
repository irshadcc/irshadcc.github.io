// NumPy-style broadcasting of two tensors, and the affine map that says which element of an
// operand each element of the result reads. Same rules as pico's inferBroadcast and broadcastMap
// (public/examples/pico/src). Used by BroadcastMap.astro.

export interface SmallTensor {
	name: string;
	/** Rank 0, 1 or 2. */
	shape: number[];
	/** Row-major. */
	values: number[];
}

/** The result shape, or undefined if the shapes don't agree. */
export function broadcastShape(
	a: readonly number[],
	b: readonly number[],
): number[] | undefined {
	const rank = Math.max(a.length, b.length);
	const out: number[] = new Array(rank);
	for (let i = 1; i <= rank; i++) {
		const x = a[a.length - i] ?? 1;
		const y = b[b.length - i] ?? 1;
		if (x !== y && x !== 1 && y !== 1) return undefined;
		out[rank - i] = x === 1 ? y : x;
	}
	return out;
}

/** For each dimension of the operand: the result dimension it follows, or null if it is read at 0. */
export function operandDims(
	shape: readonly number[],
	result: readonly number[],
): (number | null)[] {
	const missing = result.length - shape.length;
	return shape.map((n, i) =>
		n === 1 && result[missing + i] !== 1 ? null : missing + i,
	);
}

/** The map as MLIR prints it, e.g. "(d0, d1) -> (d1)". */
export function mapText(
	dims: readonly (number | null)[],
	rank: number,
): string {
	const ds = Array.from({ length: rank }, (_, i) => `d${i}`);
	return `(${ds.join(", ")}) -> (${dims.map((d) => (d === null ? "0" : `d${d}`)).join(", ")})`;
}

/** Position in the operand that the result element at `index` reads. */
export function readIndex(
	dims: readonly (number | null)[],
	index: readonly number[],
): number[] {
	return dims.map((d) => (d === null ? 0 : index[d]));
}

export function flatIndex(
	shape: readonly number[],
	index: readonly number[],
): number {
	return index.reduce((acc, x, i) => acc * shape[i] + x, 0);
}
