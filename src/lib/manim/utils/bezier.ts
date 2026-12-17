// Bezier helpers (after manimlib/utils/bezier.py). Paths in this port are made of cubic
// curves: every 4 consecutive points (anchor, handle, handle, anchor) form one curve.

import { type Vec3, lerp, lerpVec } from "./vec";

function binomial(n: number, k: number): number {
	let r = 1;
	for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
	return r;
}

/** Scalar Bezier curve with the given control values, as a function of t in [0, 1]. */
export function bezier(points: number[]): (t: number) => number {
	const n = points.length - 1;
	return (t) => {
		let s = 0;
		for (let k = 0; k <= n; k++)
			s += binomial(n, k) * (1 - t) ** (n - k) * t ** k * points[k];
		return s;
	};
}

/** Point at t on a cubic curve given by 4 control points. */
export function cubicPoint(c: Vec3[], t: number): Vec3 {
	const s = 1 - t;
	const a = s * s * s;
	const b = 3 * s * s * t;
	const d = 3 * s * t * t;
	const e = t * t * t;
	return [
		a * c[0][0] + b * c[1][0] + d * c[2][0] + e * c[3][0],
		a * c[0][1] + b * c[1][1] + d * c[2][1] + e * c[3][1],
		a * c[0][2] + b * c[1][2] + d * c[2][2] + e * c[3][2],
	];
}

/**
 * Control points of the part of a cubic curve between t = a and t = b, found by two
 * de Casteljau splits.
 */
export function partialBezierPoints(c: Vec3[], a: number, b: number): Vec3[] {
	if (a === 1) return [c[3], c[3], c[3], c[3]];
	const right = splitCubic(c, a)[1];
	if (b === 1) return right;
	const t = (b - a) / (1 - a);
	return splitCubic(right, t)[0];
}

/** De Casteljau split of a cubic curve at t into its left and right halves. */
export function splitCubic(c: Vec3[], t: number): [Vec3[], Vec3[]] {
	const p01 = lerpVec(c[0], c[1], t);
	const p12 = lerpVec(c[1], c[2], t);
	const p23 = lerpVec(c[2], c[3], t);
	const p012 = lerpVec(p01, p12, t);
	const p123 = lerpVec(p12, p23, t);
	const mid = lerpVec(p012, p123, t);
	return [
		[c[0], p01, p012, mid],
		[mid, p123, p23, c[3]],
	];
}

/**
 * For alpha in [0, 1], the index of the step it falls in among end - start steps and how far
 * along that step it is (manim's integer_interpolate).
 */
export function integerInterpolate(
	start: number,
	end: number,
	alpha: number,
): [number, number] {
	if (alpha >= 1) return [end - 1, 1];
	if (alpha <= 0) return [start, 0];
	const value = lerp(start, end, alpha);
	const index = Math.floor(value);
	return [index, value - index];
}

/**
 * Split the curves of `points` (4 points per curve) so that there are `n` more of them,
 * spreading the new cuts as evenly as possible (manim's insert_n_curves).
 */
export function insertNCurves(points: Vec3[], n: number): Vec3[] {
	const curr = points.length / 4;
	if (n <= 0) return points.slice();
	if (curr === 0) return [];
	const target = curr + n;
	const counts = new Array<number>(curr).fill(0);
	for (let i = 0; i < target; i++) counts[Math.floor((i * curr) / target)]++;
	const out: Vec3[] = [];
	for (let k = 0; k < curr; k++) {
		const c = points.slice(4 * k, 4 * k + 4);
		const sf = counts[k];
		for (let j = 0; j < sf; j++)
			out.push(...partialBezierPoints(c, j / sf, (j + 1) / sf));
	}
	return out;
}

/**
 * Handles that make a smooth curve through `anchors`, using Catmull-Rom tangents
 * (closed if the first and last anchors coincide).
 */
export function smoothHandles(anchors: Vec3[]): Vec3[] {
	const n = anchors.length;
	const out: Vec3[] = [];
	if (n < 2) return out;
	const closed = n > 2 && dist(anchors[0], anchors[n - 1]) < 1e-9;
	const tangent = (i: number): Vec3 => {
		let prev = anchors[i - 1];
		let next = anchors[i + 1];
		if (i === 0) prev = closed ? anchors[n - 2] : anchors[0];
		if (i === n - 1) next = closed ? anchors[1] : anchors[n - 1];
		const scale = i === 0 || i === n - 1 ? (closed ? 0.5 : 1) : 0.5;
		return [
			(next[0] - prev[0]) * scale,
			(next[1] - prev[1]) * scale,
			(next[2] - prev[2]) * scale,
		];
	};
	for (let i = 0; i < n - 1; i++) {
		const a = anchors[i];
		const b = anchors[i + 1];
		const ta = tangent(i);
		const tb = tangent(i + 1);
		out.push(
			a,
			[a[0] + ta[0] / 3, a[1] + ta[1] / 3, a[2] + ta[2] / 3],
			[b[0] - tb[0] / 3, b[1] - tb[1] / 3, b[2] - tb[2] / 3],
			b,
		);
	}
	return out;
}

function dist(a: Vec3, b: Vec3): number {
	return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
