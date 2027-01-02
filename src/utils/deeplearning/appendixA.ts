// A symmetric 2 × 2 matrix [[a, b], [b, c]]: eigenvalues, eigenvectors, trace, determinant and the
// quadratic form w·Aw. Used by SymmetricMatrixLab.astro and the figures of the linear algebra post;
// checked against NumPy's eigh.

export type Vec = [number, number];
/** The entries a, b, c of [[a, b], [b, c]]. */
export type Sym = [number, number, number];

export const apply = ([a, b, c]: Sym, w: Vec): Vec => [
	a * w[0] + b * w[1],
	b * w[0] + c * w[1],
];
export const dot = (u: Vec, v: Vec) => u[0] * v[0] + u[1] * v[1];
export const unit = (angle: number): Vec => [Math.cos(angle), Math.sin(angle)];
export const trace = ([a, , c]: Sym) => a + c;
export const det = ([a, b, c]: Sym) => a * c - b * b;

/** w·Aw for the unit vector at this angle. */
export const form = (m: Sym, angle: number) => {
	const w = unit(angle);
	return dot(w, apply(m, w));
};

/**
 * Eigenvalues, largest first, and the angle in [0, π) of the first eigenvector; the second is at a
 * right angle to it. `equal`: both eigenvalues agree, so every direction is an eigenvector.
 */
export function eigen([a, b, c]: Sym) {
	const mid = (a + c) / 2;
	const r = Math.hypot((a - c) / 2, b);
	const t = Math.atan2(b, (a - c) / 2) / 2;
	return {
		values: [mid + r, mid - r] as Vec,
		angle: t < 0 ? t + Math.PI : t,
		equal: r < 1e-9,
	};
}

export type Kind = "positive" | "semi" | "indefinite" | "negative" | "zero";

/** Which signs w·Aw can take. */
export function kind(m: Sym): Kind {
	const [hi, lo] = eigen(m).values;
	const e = 1e-9;
	if (lo > e) return "positive";
	if (hi < e && lo > -e) return "zero";
	if (lo > -e) return "semi";
	return hi > e ? "indefinite" : "negative";
}

/** Is w at this angle an eigenvector, up to `slack` radians? Returns its eigenvalue, or null. */
export function eigenvalueAt(m: Sym, angle: number, slack = 0.005) {
	const { values, angle: t, equal } = eigen(m);
	if (equal) return values[0];
	for (const k of [0, 1]) {
		const gap = Math.abs(Math.sin(angle - t - (k * Math.PI) / 2));
		if (gap < slack) return values[k];
	}
	return null;
}
