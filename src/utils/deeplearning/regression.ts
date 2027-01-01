// Linear regression with fixed basis functions, for the Ch. 4 post (`single-layer-regression`):
// basis functions, least squares through the SVD (so nearly collinear columns stay accurate),
// ridge regression and the LMS rule. No DOM access.

export type BasisKind = "polynomial" | "gaussian" | "sigmoid" | "fourier";

export const sigmoid = (a: number) => 1 / (1 + Math.exp(-a));

/**
 * M basis functions on [0, 1], φ₀ = 1 first. Gaussians and sigmoids have M − 1 evenly spread
 * centres and width s; the Fourier basis is sin 2πx, cos 2πx, sin 4πx, cos 4πx, ...
 */
export function makeBasis(
	kind: BasisKind,
	M: number,
	s = 0.15,
): ((x: number) => number)[] {
	const centre = (j: number) => (M === 2 ? 0.5 : (j - 1) / (M - 2));
	return Array.from({ length: M }, (_, j) => {
		if (j === 0) return () => 1;
		if (kind === "polynomial") return (x: number) => x ** j;
		if (kind === "gaussian")
			return (x: number) => Math.exp(-((x - centre(j)) ** 2) / (2 * s * s));
		if (kind === "sigmoid") return (x: number) => sigmoid((x - centre(j)) / s);
		const k = Math.ceil(j / 2);
		return j % 2
			? (x: number) => Math.sin(2 * Math.PI * k * x)
			: (x: number) => Math.cos(2 * Math.PI * k * x);
	});
}

const dot = (a: number[], b: number[]) =>
	a.reduce((t, v, i) => t + v * b[i], 0);

export interface Svd {
	/** Left singular vectors, one array of length N per singular value. */
	u: number[][];
	s: number[];
	/** Right singular vectors, one array of length M per singular value. */
	v: number[][];
}

/** Singular value decomposition of an N × M matrix (rows) by one-sided Jacobi rotations. */
export function svd(rows: number[][]): Svd {
	const M = rows[0].length;
	const a = Array.from({ length: M }, (_, j) => rows.map((r) => r[j]));
	const v = a.map((_, j) => a.map((_, i) => (i === j ? 1 : 0)));
	const rotate = (x: number[], y: number[], c: number, s: number) => {
		for (let i = 0; i < x.length; i++) {
			const t = c * x[i] - s * y[i];
			y[i] = s * x[i] + c * y[i];
			x[i] = t;
		}
	};
	for (let sweep = 0; sweep < 60; sweep++) {
		let off = 0;
		for (let p = 0; p < M; p++)
			for (let q = p + 1; q < M; q++) {
				const alpha = dot(a[p], a[p]);
				const beta = dot(a[q], a[q]);
				const gamma = dot(a[p], a[q]);
				if (Math.abs(gamma) <= 1e-15 * Math.sqrt(alpha * beta)) continue;
				off++;
				const zeta = (beta - alpha) / (2 * gamma);
				const t =
					(zeta < 0 ? -1 : 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
				const c = 1 / Math.sqrt(1 + t * t);
				rotate(a[p], a[q], c, c * t);
				rotate(v[p], v[q], c, c * t);
			}
		if (off === 0) break;
	}
	const s = a.map((col) => Math.sqrt(dot(col, col)));
	return { u: a.map((col, j) => col.map((x) => (s[j] ? x / s[j] : 0))), s, v };
}

export interface Fit {
	w: number[];
	predict: (x: number) => number;
	/** ½ Σ (tₙ − y(xₙ))². */
	error: number;
	/** Largest over smallest singular value of Φ. */
	condition: number;
}

/**
 * Minimise ½ Σ (tₙ − wᵀφ(xₙ))² + ½ λ wᵀw with w = Σⱼ vⱼ sⱼ / (sⱼ² + λ) uⱼᵀt. With λ = 0 this is
 * the pseudo-inverse, so directions whose singular value is numerically zero get no weight.
 */
export function fitBasis(
	basis: ((x: number) => number)[],
	xs: number[],
	ts: number[],
	lambda = 0,
): Fit {
	const phi = xs.map((x) => basis.map((f) => f(x)));
	const { u, s, v } = svd(phi);
	const top = Math.max(...s);
	const w = basis.map(() => 0);
	s.forEach((sj, j) => {
		if (sj <= 1e-13 * top) return;
		const c = (sj / (sj * sj + lambda)) * dot(u[j], ts);
		v[j].forEach((vi, i) => {
			w[i] += c * vi;
		});
	});
	const predict = (x: number) =>
		dot(
			w,
			basis.map((f) => f(x)),
		);
	const error = 0.5 * xs.reduce((e, x, n) => e + (ts[n] - predict(x)) ** 2, 0);
	return { w, predict, error, condition: top / Math.min(...s) };
}

/** Least-mean-squares path for a line w₀ + w₁x: the weights after every single-point update. */
export function lmsPath(
	xs: number[],
	ts: number[],
	rate: (step: number) => number,
	steps: number,
): [number, number][] {
	const w: [number, number] = [0, 0];
	const path: [number, number][] = [[0, 0]];
	for (let k = 0; k < steps; k++) {
		const n = k % xs.length;
		const e = ts[n] - w[0] - w[1] * xs[n];
		w[0] += rate(k) * e;
		w[1] += rate(k) * e * xs[n];
		path.push([w[0], w[1]]);
	}
	return path;
}

/** Mixture of one-dimensional Gaussians as [weight, mean, standard deviation]. */
export type Mixture = [number, number, number][];

export const mixturePdf = (m: Mixture, t: number) =>
	m.reduce(
		(p, [a, mu, s]) =>
			p +
			(a * Math.exp(-((t - mu) ** 2) / (2 * s * s))) /
				(s * Math.sqrt(2 * Math.PI)),
		0,
	);

/**
 * Three inputs x = 0, 1, 2 with targets t = (1, 3, 2): small enough to draw target space, whose
 * axes are t₁, t₂, t₃. The least-squares line is 1.5 + 0.5x.
 */
export const threeX = [0, 1, 2];
export const threeT = [1, 3, 2];

export interface Projection {
	y: number[];
	residual: number[];
	/** ½ |t − y|². */
	error: number;
	/** Residual · ϕ₀ and residual · ϕ₁; both are zero at the least-squares solution. */
	dots: [number, number];
}

export function projection(w0: number, w1: number): Projection {
	const y = threeX.map((x) => w0 + w1 * x);
	const residual = threeT.map((t, n) => t - y[n]);
	return {
		y,
		residual,
		error: 0.5 * dot(residual, residual),
		dots: [residual.reduce((a, b) => a + b, 0), dot(residual, threeX)],
	};
}
