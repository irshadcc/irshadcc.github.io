// Step-through MinHash on four short documents, for AlgoSteps in the pre-training data post.
// Every number in a step is computed by the functions in minhash.ts, not typed by hand:
// the exact Jaccard index, the signature matrix (one row per hash function) and the bands.
// Usage in .mdx:
//   import { minhashFigure } from "../../utils/curation/minhashFigures";
//   <AlgoSteps figure={minhashFigure()} />

import type { AlgoFigure, AlgoStep, Cell, Tone } from "../algorithms/algoScene";
import {
	P,
	estimateJaccard,
	hashFamily,
	jaccard,
	shingles,
	shortKey,
	signature,
} from "./minhash";

/** Four short documents: A and B are near-duplicates, C shares a clause with A, D is unrelated. */
export const minhashDocs: Record<string, string> = {
	A: "the quick brown fox jumps over the lazy dog near the river bank",
	B: "the quick brown fox jumps over the lazy dog near the old mill",
	C: "a quick brown fox leaps over a sleepy dog by the river",
	D: "gradient descent updates the weights of the model each step",
};

const cell = (t: string | number, tone: Tone = ""): Cell => ({ t, tone });

/**
 * The step-through. `k` hash functions make the signature (one row each); `rowsPerBand` rows
 * make a band, so there are k / rowsPerBand bands.
 */
export function minhashFigure(k = 8, rowsPerBand = 2): AlgoFigure {
	const names = Object.keys(minhashDocs);
	const sh = Object.fromEntries(
		names.map((n) => [n, shingles(minhashDocs[n])]),
	);
	const family = hashFamily(k);
	const sig = Object.fromEntries(
		names.map((n) => [n, signature(sh[n], family)]),
	);
	const pairs: [string, string][] = [];
	for (let i = 0; i < names.length; i++)
		for (let j = i + 1; j < names.length; j++) pairs.push([names[i], names[j]]);
	const exact = (a: string, b: string) => jaccard(sh[a], sh[b]);
	const inter = (a: string, b: string) => {
		let c = 0;
		for (const x of sh[a]) if (sh[b].has(x)) c++;
		return c;
	};
	const union = (a: string, b: string) => sh[a].size + sh[b].size - inter(a, b);
	const fmt = (v: bigint) => (Number(v) / Number(P)).toFixed(4);
	const steps: AlgoStep[] = [];

	// 1. The documents as sets of shingles.
	steps.push({
		label: "Documents",
		note: `Each document becomes the set of its word 2-grams (shingles). A has ${sh.A.size}, B has ${sh.B.size}, C has ${sh.C.size} and D has ${sh.D.size}. Sets of different length can still be near-duplicates, so the comparison is between sets, not between lengths.`,
		panels: [
			{
				kind: "grid",
				title: "Documents",
				colHeads: ["words", "2-grams"],
				rowHeads: names,
				cells: names.map((n) => [
					minhashDocs[n].split(/\s+/).length,
					sh[n].size,
				]),
			},
		],
	});

	// 2. Exact Jaccard index of every pair.
	const [ab1, ab2] = ["A", "B"];
	steps.push({
		label: "Exact J",
		note: `The Jaccard index of two sets is |A ∩ B| / |A ∪ B|. For A and B: |A ∩ B| = ${inter(ab1, ab2)} and |A ∪ B| = ${union(ab1, ab2)}, so J(A, B) = ${inter(ab1, ab2)} / ${union(ab1, ab2)} = ${exact(ab1, ab2).toFixed(3)}. Computing this exactly needs the full sets, which is what MinHash avoids.`,
		panels: [
			{
				kind: "grid",
				title: "Exact Jaccard index J",
				colHeads: names,
				rowHeads: names,
				cells: names.map((r) =>
					names.map((c) => {
						if (r === c) return null;
						const v = exact(r, c);
						const isAB = (r === ab1 && c === ab2) || (r === ab2 && c === ab1);
						return cell(v.toFixed(3), isAB ? "good" : "");
					}),
				),
			},
		],
	});

	// 3. One step per hash function: each document keeps the minimum of h_i over its shingles.
	for (let i = 0; i < k; i++) {
		const cellsAt: Cell[][] = [];
		for (let r = 0; r < k; r++) {
			const row: Cell[] = [];
			for (const n of names) {
				if (r > i) {
					row.push(null);
					continue;
				}
				const v = sig[n][r];
				const matchesOther = names.some((o) => o !== n && sig[o][r] === v);
				row.push(cell(fmt(v), matchesOther ? "good" : r === i ? "hot" : ""));
			}
			cellsAt.push(row);
		}
		const agreeAB = sig.A[i] === sig.B[i];
		steps.push({
			label: `h${i + 1}`,
			note: `Hash function ${i + 1} maps each shingle x to (a x + b) mod p, and each document keeps the smallest value it gets. ${
				agreeAB
					? `A and B agree on this minimum (${fmt(sig.A[i])}): the shingle with the smallest hash in A ∪ B is in both sets. For one hash function this happens with probability J(A, B) = ${exact(ab1, ab2).toFixed(3)}.`
					: `The minimums of A and B differ on this row. Green cells equal another document's value on the same row.`
			}`,
			panels: [
				{
					kind: "grid",
					title: `Signature rows 1 to ${i + 1} (value / p)`,
					colHeads: names,
					rowHeads: Array.from({ length: k }, (_, j) => `h${j + 1}`),
					cells: cellsAt,
				},
			],
		});
	}

	// 4. The estimate: the fraction of equal rows.
	const est = pairs.map(([a, b]) => ({
		a,
		b,
		j: exact(a, b),
		m: estimateJaccard(sig[a], sig[b]) * k,
	}));
	const abEst = est.find((e) => e.a === ab1 && e.b === ab2);
	steps.push({
		label: "Estimate",
		note: `The fraction of signature rows where two documents agree estimates J. A and B agree on ${abEst?.m ?? 0} of ${k} rows, so the estimate is ${(abEst?.m ?? 0) / k} against the exact ${abEst?.j.toFixed(3)}. With ${k} rows the estimate moves in steps of 1/${k}; a real signature has hundreds of rows.`,
		panels: [
			{
				kind: "grid",
				title: "Exact J against the signature estimate",
				colHeads: ["exact J", `rows equal of ${k}`, "estimate"],
				rowHeads: est.map((e) => `${e.a}${e.b}`),
				cells: est.map((e) => [
					cell(e.j.toFixed(3), e.a === ab1 && e.b === ab2 ? "good" : ""),
					e.m,
					cell((e.m / k).toFixed(3), e.a === ab1 && e.b === ab2 ? "good" : ""),
				]),
			},
		],
	});

	// 5. Banding: rows are grouped into bands; a band's key is a short hash of its values.
	const bands = k / rowsPerBand;
	const keyAt = (n: string, band: number) =>
		shortKey(sig[n].slice(band * rowsPerBand, (band + 1) * rowsPerBand));
	const candidates: string[] = [];
	for (const [a, b] of pairs) {
		for (let bd = 0; bd < bands; bd++) {
			if (keyAt(a, bd) === keyAt(b, bd)) {
				candidates.push(`${a}${b}`);
				break;
			}
		}
	}
	steps.push({
		label: "Bands",
		note: `Split the ${k} rows into ${bands} bands of ${rowsPerBand} rows. Each document gets one key per band. Two documents are a candidate pair when they share a key in any band: ${candidates.length ? candidates.join(", ") : "none"}. Only candidates are compared exactly, which is how the cost of comparing all pairs is avoided.`,
		panels: [
			{
				kind: "grid",
				title: `Band keys (${bands} bands of ${rowsPerBand} rows)`,
				colHeads: Array.from({ length: bands }, (_, j) => `band ${j + 1}`),
				rowHeads: names,
				cells: names.map((n) =>
					Array.from({ length: bands }, (_, bd) => {
						const key = keyAt(n, bd);
						const shared = names.some((o) => o !== n && keyAt(o, bd) === key);
						return cell(key, shared ? "good" : "");
					}),
				),
			},
		],
	});

	return {
		title: "MinHash on four short documents",
		steps,
	};
}
