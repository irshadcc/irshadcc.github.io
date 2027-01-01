// Graph neural networks of the Ch. 13 post: one message-passing layer, permutations of the node
// numbers, and how far averaging over neighbours reaches. Checked against NumPy.
import { type Matrix, matmul, transpose } from "../neuralnetwork/attention";

export type Edge = [number, number];

export function adjacency(n: number, edges: Edge[]): Matrix {
	const a = Array.from({ length: n }, () => Array<number>(n).fill(0));
	for (const [i, j] of edges) {
		a[i][j] = 1;
		a[j][i] = 1;
	}
	return a;
}

/** h_n' = ReLU(Wself h_n + Wneigh z_n + b) with z_n the sum over the neighbours of n. */
export function messageLayer(
	a: Matrix,
	h: Matrix,
	wSelf: Matrix,
	wNeigh: Matrix,
	b: number[],
) {
	const z = matmul(a, h);
	const own = matmul(h, transpose(wSelf));
	const sent = matmul(z, transpose(wNeigh));
	const pre = own.map((r, n) => r.map((v, k) => v + sent[n][k] + b[k]));
	return {
		z,
		own,
		sent,
		pre,
		out: pre.map((r) => r.map((v) => Math.max(0, v))),
	};
}

/** Row n of the result is row order[n] of m: the product P M. */
export const permuteRows = (m: Matrix, order: number[]): Matrix =>
	order.map((o) => m[o]);

/** P A Pᵀ: the same graph with its nodes numbered in another order. */
export const permuteBoth = (a: Matrix, order: number[]): Matrix =>
	order.map((r) => order.map((c) => a[r][c]));

/**
 * Average over each node and its neighbours, `layers` times. Entry m of the result is the share
 * that node m's input has in the output of node n.
 */
export function shares(a: Matrix, n: number, layers: number): number[] {
	const avg = a.map((r, i) => {
		const row = r.map((v, j) => (i === j ? 1 : v));
		const d = row.reduce((s, v) => s + v, 0);
		return row.map((v) => v / d);
	});
	let p = a.map((_, j) => (j === n ? 1 : 0));
	for (let l = 0; l < layers; l++) p = matmul([p], avg)[0];
	return p;
}

/** Softmax of each row over the entries where mask is 1; null elsewhere. */
export function maskedSoftmax(s: Matrix, mask: Matrix): (number | null)[][] {
	return s.map((row, n) => {
		const e = row.map((v, m) => (mask[n][m] ? Math.exp(v) : 0));
		const sum = e.reduce((x, v) => x + v, 0);
		return e.map((v, m) => (mask[n][m] ? v / sum : null));
	});
}

/** The worked example: a triangle 1–2–3 with a tail to 4, two features per node. */
export const SMALL = {
	edges: [
		[0, 1],
		[0, 2],
		[1, 2],
		[2, 3],
	] as Edge[],
	at: [
		[40, 45],
		[40, 165],
		[135, 105],
		[215, 105],
	] as [number, number][],
	x: [
		[1, 0],
		[0, 1],
		[1, 1],
		[2, 0],
	] as Matrix,
	wSelf: [
		[1, 0],
		[0, 1],
	] as Matrix,
	wNeigh: [
		[1, -1],
		[0, 1],
	] as Matrix,
	b: [0, -1],
};
export const smallA = adjacency(4, SMALL.edges);
