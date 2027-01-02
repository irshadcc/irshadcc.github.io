// Near-duplicate detection with MinHash and banding, and the effective value of repeated data.
// Pure functions, no DOM: minhashFigures.ts draws them and the N10 post quotes them.
//
// - shingles: the set of word n-grams of a document (the "sets" whose Jaccard index MinHash estimates).
// - signature: for k hash functions h_i(x) = (a_i x + b_i) mod p, the minimum over the set.
// - Pr[two sets share a minimum] = Jaccard index, so the fraction of equal entries estimates it.
// - bands: b rows per band, r bands; a pair is a candidate if one band matches exactly.
//   Pr = 1 − (1 − s^b)^r (Lee et al. 2022, eq. in appendix A).
// - effectiveTokens: Muennighoff et al. (2023), eq. 5, D' = U + U R* (1 − e^(−R_D / R*)).
//
// Checked against an independent Python script (same constants, same hash) in the N10 post's scratch work.
// Usage in .mdx:
//   import { jaccard, shingles, candidateProbability } from "../../utils/curation/minhash";
//   candidateProbability(0.75, 8, 14)  // FineWeb's 14 buckets of 8 hashes

/** The prime used by the hash family; all signature values lie in [0, P). */
export const P = 2147483647n; // 2^31 − 1

/** FNV-1a, 32 bits, over the UTF-8 bytes of s. Maps a shingle to an integer below 2^32. */
export function fnv1a32(s: string): number {
	let h = 0x811c9dc5;
	for (const byte of new TextEncoder().encode(s)) {
		h ^= byte;
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return h >>> 0;
}

/** The set of word n-grams of a text, as strings. Whitespace splits words. */
export function shingles(text: string, n = 2): Set<string> {
	const w = text.split(/\s+/).filter((t) => t.length > 0);
	const out = new Set<string>();
	for (let i = 0; i + n <= w.length; i++) out.add(w.slice(i, i + n).join(" "));
	return out;
}

/** Jaccard index |A ∩ B| / |A ∪ B| of two sets of strings. */
export function jaccard(a: Set<string>, b: Set<string>): number {
	let inter = 0;
	for (const x of a) if (b.has(x)) inter++;
	const union = a.size + b.size - inter;
	return union === 0 ? 1 : inter / union;
}

export interface HashFn {
	a: bigint;
	b: bigint;
}

/** k fixed hash functions. a and b are deterministic, so every run gives the same signatures. */
export function hashFamily(k: number): HashFn[] {
	const out: HashFn[] = [];
	for (let i = 0; i < k; i++) {
		out.push({
			a: (1000003n * BigInt(i + 1) + 7n) % P,
			b: (998244353n * BigInt(i + 3)) % P,
		});
	}
	return out;
}

/** h(x) = (a x + b) mod p, computed exactly with BigInt. */
export function hashValue(h: HashFn, x: number): bigint {
	return (h.a * BigInt(x) + h.b) % P;
}

/** The MinHash signature of a set of shingles: one minimum per hash function. */
export function signature(sh: Set<string>, family: HashFn[]): bigint[] {
	const ids = [...sh].map(fnv1a32);
	return family.map((h) => {
		let m = P;
		for (const x of ids) {
			const v = hashValue(h, x);
			if (v < m) m = v;
		}
		return m;
	});
}

/** Fraction of signature entries that agree: an unbiased estimate of the Jaccard index. */
export function estimateJaccard(sa: bigint[], sb: bigint[]): number {
	let same = 0;
	for (let i = 0; i < sa.length; i++) if (sa[i] === sb[i]) same++;
	return same / sa.length;
}

/** Pr[a pair with Jaccard s shares at least one band] with b rows per band and r bands. */
export function candidateProbability(s: number, b: number, r: number): number {
	return 1 - (1 - s ** b) ** r;
}

/** The similarity where the candidate curve is halfway up, about (1/r)^(1/b). */
export function bandThreshold(b: number, r: number): number {
	return (1 / r) ** (1 / b);
}

/** Effective unique-token count D' for U unique tokens repeated RD times (Muennighoff et al. 2023). */
export function effectiveTokens(U: number, RD: number, Rstar = 15.4): number {
	if (RD <= 0) return U;
	return U + U * Rstar * (1 - Math.exp(-RD / Rstar));
}

/** D'/U as a function of epochs E = RD + 1, for the plot. */
export function effectivePerUnique(epochs: number, Rstar = 15.4): number {
	return effectiveTokens(1, Math.max(0, epochs - 1), Rstar);
}

/** Hex string of a number's low 16 bits, used as a short band key. */
export function shortKey(values: bigint[]): string {
	let h = 0x811c9dc5;
	for (const v of values) {
		const s = v.toString();
		for (let i = 0; i < s.length; i++) {
			h ^= s.charCodeAt(i);
			h = Math.imul(h, 0x01000193) >>> 0;
		}
		h ^= 0x2c;
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return (h & 0xffff).toString(16).padStart(4, "0");
}
