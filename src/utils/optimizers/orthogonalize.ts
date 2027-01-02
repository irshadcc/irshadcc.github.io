// Newton–Schulz orthogonalisation as Muon uses it, on small dense matrices, for the figures of
// the Muon post. One step applies X <- aX + b(XX^T)X + c(XX^T)^2 X, which applies the odd
// polynomial p(s) = as + bs^3 + cs^5 to every singular value of X. Coefficient sets are those
// of the cited code. No imports, so a script can run it with node --experimental-strip-types.

export type Matrix = number[][];
export type Coeffs = [number, number, number];

/** Classic quintic Newton–Schulz, which converges to 1. */
export const CLASSIC: Coeffs[] = [[15 / 8, -10 / 8, 3 / 8]];
/** Keller Jordan's Muon. */
export const MUON: Coeffs[] = [[3.4445, -4.775, 2.0315]];
/** The first five Polar Express polynomials for l = 1e-3, before the 1.01 safety factor. */
const PE_RAW: Coeffs[] = [
	[8.28721201814563, -23.595886519098837, 17.300387312530933],
	[4.107059111542203, -2.9478499167379106, 0.5448431082926601],
	[3.9486908534822946, -2.908902115962949, 0.5518191394370137],
	[3.3184196573706015, -2.488488024314874, 0.51004894012372],
	[2.300652019954817, -1.6689039845747493, 0.4188073119525673],
];
/** Polar Express with the safety factor, as in the paper's Implementation 1. */
export const POLAR_EXPRESS: Coeffs[] = PE_RAW.map(([a, b, c]) => [
	a / 1.01,
	b / 1.01 ** 3,
	c / 1.01 ** 5,
]);

export const poly = ([a, b, c]: Coeffs, s: number): number =>
	a * s + b * s ** 3 + c * s ** 5;

/** Singular value s after `steps` steps; the last set of a schedule repeats. */
export function iterate(s: number, schedule: Coeffs[], steps: number): number {
	let x = s;
	for (let k = 0; k < steps; k++)
		x = poly(schedule[Math.min(k, schedule.length - 1)], x);
	return x;
}

export const mul = (A: Matrix, B: Matrix): Matrix =>
	A.map((row) =>
		B[0].map((_, j) => row.reduce((sum, v, k) => sum + v * B[k][j], 0)),
	);
export const transpose = (A: Matrix): Matrix =>
	A[0].map((_, j) => A.map((row) => row[j]));
export const frobenius = (A: Matrix): number =>
	Math.sqrt(A.flat().reduce((sum, v) => sum + v * v, 0));

/** One Newton–Schulz step on the whole matrix. */
export function step(X: Matrix, [a, b, c]: Coeffs): Matrix {
	const A = mul(X, transpose(X));
	const AA = mul(A, A);
	const B = A.map((row, i) => row.map((v, j) => b * v + c * AA[i][j]));
	const BX = mul(B, X);
	return X.map((row, i) => row.map((v, j) => a * v + BX[i][j]));
}

/** The two singular values of a 2 × 2 matrix, larger first. */
export function singularValues2(X: Matrix): [number, number] {
	const [[a, b], [c, d]] = X;
	const q = a * a + b * b + c * c + d * d;
	const det = Math.abs(a * d - b * c);
	const plus = Math.sqrt(q + 2 * det);
	const minus = Math.sqrt(Math.max(0, q - 2 * det));
	return [(plus + minus) / 2, (plus - minus) / 2];
}
