// Logic of the Ch. 15 figures (ClusterLab): two synthetic 2-D data sets, K-means and EM for a
// mixture of Gaussians with full covariances. Both return every half-step, so the figure can play
// them. Pure functions; results were checked against scikit-learn.
import { mulberry32 } from "../quantum/quantum";

export type Point = [number, number];
/** Symmetric 2 × 2 covariance as [Σ11, Σ12, Σ22]. */
export type Cov = [number, number, number];
export type DataName = "round" | "long";
export type Method = "kmeans" | "em";

export interface ClusterStep {
	/** start: first guess. assign / update are the two halves of an iteration (E and M for EM). */
	phase: "start" | "assign" | "update";
	iter: number;
	mu: Point[];
	/** Only for EM. */
	cov: Cov[] | null;
	pi: number[];
	/** resp[n][k]; null before the first assignment. */
	resp: number[][] | null;
	/** K-means: squared distances J (null before the first assignment). EM: log likelihood. */
	value: number | null;
}

function normals(seed: number): () => number {
	const u = mulberry32(seed);
	return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

/** n points around (mx, my), with standard deviations a, b along axes turned by `deg`. */
function blob(
	g: () => number,
	n: number,
	[mx, my]: Point,
	a: number,
	b: number,
	deg: number,
): Point[] {
	const c = Math.cos((deg * Math.PI) / 180);
	const s = Math.sin((deg * Math.PI) / 180);
	return Array.from({ length: n }, () => {
		const u = a * g();
		const v = b * g();
		return [mx + c * u - s * v, my + s * u + c * v];
	});
}

export function dataSet(name: DataName): Point[] {
	const g = normals(name === "round" ? 5 : 11);
	return name === "round"
		? [
				...blob(g, 40, [-2.2, 1.1], 0.55, 0.55, 0),
				...blob(g, 40, [2.1, 1.3], 0.55, 0.55, 0),
				...blob(g, 40, [0.1, -1.5], 0.55, 0.55, 0),
			]
		: [
				...blob(g, 60, [-0.4, 1.1], 1.5, 0.22, 20),
				...blob(g, 60, [0.4, -0.5], 1.5, 0.22, 20),
				...blob(g, 30, [3.1, -1.6], 0.3, 0.3, 0),
			];
}

/** K different data points, picked with a seed. */
export function startPoints(x: Point[], K: number, seed: number): Point[] {
	const u = mulberry32(seed * 7919 + K);
	const order = x.map((_, i) => i);
	for (let i = 0; i < K; i++) {
		const j = i + Math.floor(u() * (order.length - i));
		[order[i], order[j]] = [order[j], order[i]];
	}
	return order.slice(0, K).map((i) => x[i]);
}

const dist2 = (a: Point, b: Point) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

export function kMeans(x: Point[], start: Point[], maxIter = 50) {
	const K = start.length;
	let mu = start;
	let owner: number[] = [];
	const steps: ClusterStep[] = [];
	const push = (phase: ClusterStep["phase"], iter: number) => {
		const resp = owner.length
			? owner.map((k) => mu.map((_, j) => (j === k ? 1 : 0)))
			: null;
		steps.push({
			phase,
			iter,
			mu,
			cov: null,
			pi: mu.map((_, k) => owner.filter((o) => o === k).length / x.length),
			resp,
			value: owner.length
				? x.reduce((s, p, n) => s + dist2(p, mu[owner[n]]), 0)
				: null,
		});
	};
	push("start", 0);
	for (let it = 1; it <= maxIter; it++) {
		const next = x.map((p) => {
			const d = mu.map((m) => dist2(p, m));
			return d.indexOf(Math.min(...d));
		});
		if (owner.length && next.every((k, n) => k === owner[n])) break;
		owner = next;
		push("assign", it);
		mu = Array.from({ length: K }, (_, k) => {
			const mine = x.filter((_, n) => owner[n] === k);
			// a centre without points stays where it is
			if (!mine.length) return mu[k];
			return [
				mine.reduce((s, p) => s + p[0], 0) / mine.length,
				mine.reduce((s, p) => s + p[1], 0) / mine.length,
			] as Point;
		});
		push("update", it);
	}
	return steps;
}

export function logNormal2(p: Point, m: Point, [a, b, c]: Cov): number {
	const det = a * c - b * b;
	const u = p[0] - m[0];
	const v = p[1] - m[1];
	const q = (c * u * u - 2 * b * u * v + a * v * v) / det;
	return -Math.log(2 * Math.PI) - 0.5 * Math.log(det) - 0.5 * q;
}

/**
 * EM for a mixture of Gaussians. Starts with round components of equal weight and stops when an
 * iteration adds less than `tol` to the log likelihood, or when a component collapses.
 */
export function emGaussians(
	x: Point[],
	start: Point[],
	maxIter = 60,
	tol = 0.01,
) {
	const K = start.length;
	const N = x.length;
	const mean = [0, 1].map((d) => x.reduce((s, p) => s + p[d], 0) / N);
	const spread =
		x.reduce((s, p) => s + (p[0] - mean[0]) ** 2 + (p[1] - mean[1]) ** 2, 0) /
		(2 * N * K);
	let mu = start;
	let cov: Cov[] = start.map(() => [spread, 0, spread]);
	let pi: number[] = start.map(() => 1 / K);
	let resp: number[][] | null = null;
	const steps: ClusterStep[] = [];
	const evaluate = () => {
		let ll = 0;
		const r = x.map((p) => {
			const l = mu.map((m, k) => Math.log(pi[k]) + logNormal2(p, m, cov[k]));
			const top = Math.max(...l);
			const sum = l.reduce((s, v) => s + Math.exp(v - top), 0);
			ll += top + Math.log(sum);
			return l.map((v) => Math.exp(v - top) / sum);
		});
		return { ll, r };
	};
	let now = evaluate();
	const push = (phase: ClusterStep["phase"], iter: number) =>
		steps.push({ phase, iter, mu, cov, pi, resp, value: now.ll });
	push("start", 0);
	for (let it = 1; it <= maxIter; it++) {
		const g = now.r;
		resp = g;
		push("assign", it);
		const Nk = mu.map((_, k) => g.reduce((s, r) => s + r[k], 0));
		mu = Nk.map((n, k) => [
			x.reduce((s, p, i) => s + g[i][k] * p[0], 0) / n,
			x.reduce((s, p, i) => s + g[i][k] * p[1], 0) / n,
		]);
		cov = Nk.map((n, k) => {
			const S: Cov = [0, 0, 0];
			x.forEach((p, i) => {
				const u = p[0] - mu[k][0];
				const v = p[1] - mu[k][1];
				S[0] += (g[i][k] * u * u) / n;
				S[1] += (g[i][k] * u * v) / n;
				S[2] += (g[i][k] * v * v) / n;
			});
			return S;
		});
		pi = Nk.map((n) => n / N);
		if (cov.some(([a, b, c]) => a * c - b * b < 1e-7)) break;
		const before = now.ll;
		now = evaluate();
		push("update", it);
		if (now.ll - before < tol) break;
	}
	return steps;
}

export function clusterRun(
	name: DataName,
	method: Method,
	K: number,
	seed: number,
): ClusterStep[] {
	const x = dataSet(name);
	const start = startPoints(x, K, seed);
	return method === "kmeans" ? kMeans(x, start) : emGaussians(x, start);
}

/** Points of the ellipse at Mahalanobis distance r. */
export function ellipse(m: Point, [a, b, c]: Cov, r: number, n = 60): Point[] {
	// Cholesky factor of the covariance
	const l11 = Math.sqrt(a);
	const l21 = b / l11;
	const l22 = Math.sqrt(Math.max(0, c - l21 * l21));
	return Array.from({ length: n }, (_, i) => {
		const t = (2 * Math.PI * i) / n;
		const u = r * Math.cos(t);
		const v = r * Math.sin(t);
		return [m[0] + l11 * u, m[1] + l21 * u + l22 * v];
	});
}
