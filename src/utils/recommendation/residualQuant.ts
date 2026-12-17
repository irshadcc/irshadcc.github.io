// Residual k-means quantization (RQ-KMeans) of small 2-D point sets, for the generative-retrieval
// post. Level 1 clusters the points; every later level clusters what the earlier levels left
// over (the residuals). An item's Semantic ID is the tuple of cluster indices it lands in, and
// its reconstruction is the sum of the chosen centroids. Initialisation is deterministic
// (maximin / farthest point) so the build, the figure and the Python check in the post agree.

export type Vec = [number, number];

export interface RqResult {
	/** books[l][k] is centroid k of level l. */
	books: Vec[][];
	/** codes[i][l] is item i's code at level l. */
	codes: number[][];
	/** residuals[l][i] is item i's input to level l (residuals[0] are the points). */
	residuals: Vec[][];
}

const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1]];
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1]];
export const sq = (a: Vec, b: Vec = [0, 0]): number =>
	(a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

/** Index of the nearest centroid (lowest index wins ties). */
export function nearest(p: Vec, book: readonly Vec[]): number {
	let best = 0;
	for (let k = 1; k < book.length; k++)
		if (sq(p, book[k]) < sq(p, book[best])) best = k;
	return best;
}

/** Farthest-point initialisation: the point farthest from the mean, then repeatedly the point
 *  whose distance to the nearest chosen point is largest. */
export function maximinInit(points: readonly Vec[], k: number): Vec[] {
	const n = points.length;
	const mean: Vec = [
		points.reduce((s, p) => s + p[0], 0) / n,
		points.reduce((s, p) => s + p[1], 0) / n,
	];
	const chosen = [0];
	for (let i = 1; i < n; i++)
		if (sq(points[i], mean) > sq(points[chosen[0]], mean)) chosen[0] = i;
	while (chosen.length < k) {
		let best = -1;
		let bestD = -1;
		for (let i = 0; i < n; i++) {
			if (chosen.includes(i)) continue;
			const d = Math.min(...chosen.map((j) => sq(points[i], points[j])));
			if (d > bestD) {
				bestD = d;
				best = i;
			}
		}
		chosen.push(best);
	}
	return chosen.map((i) => [...points[i]] as Vec);
}

/** Lloyd's k-means from the maximin start. An empty cluster keeps its centroid. */
export function kmeans(points: readonly Vec[], k: number, iters = 50): Vec[] {
	let book = maximinInit(points, k);
	for (let t = 0; t < iters; t++) {
		const assign = points.map((p) => nearest(p, book));
		const next = book.map((c, j) => {
			const mine = points.filter((_, i) => assign[i] === j);
			if (mine.length === 0) return c;
			return [
				mine.reduce((s, p) => s + p[0], 0) / mine.length,
				mine.reduce((s, p) => s + p[1], 0) / mine.length,
			] as Vec;
		});
		const moved = next.some((c, j) => sq(c, book[j]) > 1e-18);
		book = next;
		if (!moved) break;
	}
	return book;
}

/** Residual k-means with sizes[l] centroids at level l. */
export function rqKmeans(
	points: readonly Vec[],
	sizes: readonly number[],
): RqResult {
	if (points.length === 0) throw new Error("rqKmeans: no points");
	const books: Vec[][] = [];
	const residuals: Vec[][] = [points.map((p) => [...p] as Vec)];
	const codes: number[][] = points.map(() => []);
	for (const k of sizes) {
		if (k < 1 || k > points.length)
			throw new Error(`rqKmeans: bad codebook size ${k}`);
		const r = residuals[residuals.length - 1];
		const book = kmeans(r, k);
		books.push(book);
		const next = r.map((p, i) => {
			const c = nearest(p, book);
			codes[i].push(c);
			return sub(p, book[c]);
		});
		residuals.push(next);
	}
	return { books, codes, residuals };
}

/** Sum of the chosen centroids over the first `levels` levels. */
export function reconstruct(
	books: readonly Vec[][],
	code: readonly number[],
	levels = code.length,
): Vec {
	let r: Vec = [0, 0];
	for (let l = 0; l < levels; l++) r = add(r, books[l][code[l]]);
	return r;
}

/** TIGER-style de-duplication: append a counter so items that share a code stay distinct. The
 *  first item with a given code gets 0, the next 1, and so on, in input order. */
export function dedupSuffix(codes: readonly number[][]): number[][] {
	const seen = new Map<string, number>();
	return codes.map((c) => {
		const key = c.join(",");
		const n = seen.get(key) ?? 0;
		seen.set(key, n + 1);
		return [...c, n];
	});
}

/** Per-level terms of the RQ loss for one item with identity encoder / decoder:
 *  ||r_l − e_l||² at each level, and the final reconstruction error ||x − x̂||². */
export function rqLossTerms(
	books: readonly Vec[][],
	x: Vec,
): { level: number[]; recon: number } {
	let r: Vec = [...x];
	const level: number[] = [];
	for (const book of books) {
		const e = book[nearest(r, book)];
		level.push(sq(r, e));
		r = sub(r, e);
	}
	return { level, recon: sq(r) };
}
