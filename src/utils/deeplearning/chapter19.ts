// A linear autoencoder from two numbers to one and back: code z = v·x, reconstruction w z. Error,
// gradients and the best possible error (PCA) for centred points. Used by LinearAutoencoderLab.astro
// and the worked example of the Ch. 19 post; checked against NumPy and finite differences.

export type Vec = [number, number];

/** Four centred points with covariance eigenvalues 15 (along (2, 1)) and 2.5. */
export const fourPoints: Vec[] = [
	[6, 3],
	[-3, 1],
	[-1, -3],
	[-2, -1],
];

export const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1];

export const encode = (x: Vec, v: Vec) => dot(v, x);
export const decode = (z: number, w: Vec): Vec => [w[0] * z, w[1] * z];

/** Mean squared distance between the points and their reconstructions. */
export function error(points: Vec[], v: Vec, w: Vec) {
	let sum = 0;
	for (const x of points) {
		const r = decode(encode(x, v), w);
		sum += (x[0] - r[0]) ** 2 + (x[1] - r[1]) ** 2;
	}
	return sum / points.length;
}

/** Gradients of the error for the encoder v and the decoder w. */
export function gradients(points: Vec[], v: Vec, w: Vec) {
	const gv: Vec = [0, 0];
	const gw: Vec = [0, 0];
	for (const x of points) {
		const z = encode(x, v);
		const r = decode(z, w);
		const miss: Vec = [r[0] - x[0], r[1] - x[1]];
		const back = dot(w, miss);
		for (const i of [0, 1] as const) {
			gw[i] += (2 * z * miss[i]) / points.length;
			gv[i] += (2 * back * x[i]) / points.length;
		}
	}
	return { gv, gw };
}

/** One gradient step for both vectors. */
export function step(points: Vec[], v: Vec, w: Vec, rate = 0.02) {
	const { gv, gw } = gradients(points, v, w);
	return {
		v: [v[0] - rate * gv[0], v[1] - rate * gv[1]] as Vec,
		w: [w[0] - rate * gw[0], w[1] - rate * gw[1]] as Vec,
	};
}

/** Smallest possible error: the smaller eigenvalue of the covariance matrix of centred points. */
export function bestError(points: Vec[]) {
	const mean = (f: (x: Vec) => number) =>
		points.reduce((s, x) => s + f(x), 0) / points.length;
	const a = mean((x) => x[0] ** 2);
	const b = mean((x) => x[0] * x[1]);
	const c = mean((x) => x[1] ** 2);
	return (a + c) / 2 - Math.hypot((a - c) / 2, b);
}
