// Pure number theory computations shared by the interactive figures in
// src/utils/numbertheory/ and the number-theory post.
// Every function is deterministic, browser-safe (no DOM), and verified against
// an independent Python implementation.

export interface EuclidStep {
	step: number;
	a: number;
	b: number;
	q: number;
	r: number;
	/** Bezout coefficients (s, t) satisfying origA * s + origB * t = r_next (or a at init). */
	s: number;
	t: number;
}

export interface EuclidTrace {
	origA: number;
	origB: number;
	gcd: number;
	bezoutS: number;
	bezoutT: number;
	/** Row i holds state (r_i, s_i, t_i) with origA * s_i + origB * t_i = r_i, and quotient q_i used to obtain row i. */
	rows: { r: number; q: number | null; s: number; t: number }[];
	/** Division steps a = q*b + r for tiling geometry. */
	divisions: { a: number; b: number; q: number; r: number }[];
}

export function gcd(a: number, b: number): number {
	let x = Math.abs(Math.trunc(a));
	let y = Math.abs(Math.trunc(b));
	while (y !== 0) {
		const t = x % y;
		x = y;
		y = t;
	}
	return x;
}

export function extendedGcdTrace(rawA: number, rawB: number): EuclidTrace {
	const origA = Math.max(1, Math.abs(Math.trunc(rawA)));
	const origB = Math.max(1, Math.abs(Math.trunc(rawB)));
	const rows: { r: number; q: number | null; s: number; t: number }[] = [
		{ r: origA, q: null, s: 1, t: 0 },
		{ r: origB, q: null, s: 0, t: 1 },
	];
	const divisions: { a: number; b: number; q: number; r: number }[] = [];

	while (rows[rows.length - 1].r !== 0) {
		const prev = rows[rows.length - 2];
		const curr = rows[rows.length - 1];
		const q = Math.floor(prev.r / curr.r);
		const r = prev.r - q * curr.r;
		const s = prev.s - q * curr.s;
		const t = prev.t - q * curr.t;
		divisions.push({ a: prev.r, b: curr.r, q, r });
		rows.push({ r, q, s, t });
	}

	const ans = rows[rows.length - 2];
	return {
		origA,
		origB,
		gcd: ans.r,
		bezoutS: ans.s,
		bezoutT: ans.t,
		rows,
		divisions,
	};
}

export function mod(a: number, m: number): number {
	return ((a % m) + m) % m;
}

export function modPow(base: number, exp: number, m: number): number {
	if (m === 1) return 0;
	let res = 1;
	let b = mod(base, m);
	let e = exp;
	while (e > 0) {
		if (e & 1) res = (res * b) % m;
		b = (b * b) % m;
		e = Math.floor(e / 2);
	}
	return res;
}

export function modInv(a: number, m: number): number | null {
	const tr = extendedGcdTrace(mod(a, m) || m, m);
	if (mod(a, m) === 0 || tr.gcd !== 1) return null;
	return mod(tr.bezoutS, m);
}

export function isPrime(n: number): boolean {
	if (n < 2) return false;
	if (n % 2 === 0) return n === 2;
	for (let d = 3; d * d <= n; d += 2) {
		if (n % d === 0) return false;
	}
	return true;
}

export function factorize(n: number): [number, number][] {
	const out: [number, number][] = [];
	let x = Math.abs(Math.trunc(n));
	if (x < 2) return out;
	let d = 2;
	while (d * d <= x) {
		if (x % d === 0) {
			let e = 0;
			while (x % d === 0) {
				x /= d;
				e++;
			}
			out.push([d, e]);
		}
		d += d === 2 ? 1 : 2;
	}
	if (x > 1) out.push([x, 1]);
	return out;
}

export function formatFactorization(n: number): string {
	if (n < 2) return String(n);
	const fs = factorize(n);
	return fs.map(([p, e]) => (e === 1 ? `${p}` : `${p}^${e}`)).join(" · ");
}

export function eulerPhi(n: number): number {
	let res = n;
	for (const [p] of factorize(n)) {
		res = (res / p) * (p - 1);
	}
	return res;
}

export function multiplicativeOrder(a: number, m: number): number | null {
	const a0 = mod(a, m);
	if (gcd(a0, m) !== 1) return null;
	let cur = a0;
	let k = 1;
	while (cur !== 1) {
		cur = (cur * a0) % m;
		k++;
		if (k > m) return null;
	}
	return k;
}

export function powerOrbit(a: number, m: number): number[] {
	const a0 = mod(a, m);
	const seen = new Set<number>();
	const seq: number[] = [];
	let cur = 1 % m;
	// Start at 1, then a, a^2, ... until a value repeats.
	while (!seen.has(cur)) {
		seen.add(cur);
		seq.push(cur);
		cur = (cur * a0) % m;
	}
	seq.push(cur); // Closing edge back into the cycle.
	return seq;
}

export function primitiveRoots(m: number): number[] {
	const phi = eulerPhi(m);
	const out: number[] = [];
	for (let a = 1; a < m; a++) {
		if (gcd(a, m) === 1 && multiplicativeOrder(a, m) === phi) {
			out.push(a);
		}
	}
	return out;
}

export interface SieveStep {
	/** Active prime whose multiples are crossed out (0 for initial state, -1 for finished). */
	prime: number;
	/** Multiples newly crossed out at this step (starting at p^2). */
	newlyCrossed: number[];
	/** Multiples < p^2 already crossed out by smaller primes. */
	alreadyCrossed: number[];
	/** Cumulative map: n -> smallest prime factor that crossed it out (0 if uncrossed). */
	crossedBy: number[];
	/** Primes confirmed so far. */
	confirmedCount: number;
}

export function sieveSteps(limit: number): SieveStep[] {
	const crossedBy = new Array<number>(limit + 1).fill(0);
	const steps: SieveStep[] = [
		{
			prime: 0,
			newlyCrossed: [],
			alreadyCrossed: [],
			crossedBy: [...crossedBy],
			confirmedCount: 0,
		},
	];

	const root = Math.floor(Math.sqrt(limit));
	for (let p = 2; p <= root; p++) {
		if (crossedBy[p] !== 0) continue;
		const newlyCrossed: number[] = [];
		const alreadyCrossed: number[] = [];
		for (let m = 2 * p; m <= limit; m += p) {
			if (m < p * p) {
				alreadyCrossed.push(m);
			} else if (crossedBy[m] === 0) {
				crossedBy[m] = p;
				newlyCrossed.push(m);
			} else {
				alreadyCrossed.push(m);
			}
		}
		let confirmed = 0;
		for (let i = 2; i <= p; i++) if (crossedBy[i] === 0) confirmed++;
		steps.push({
			prime: p,
			newlyCrossed,
			alreadyCrossed,
			crossedBy: [...crossedBy],
			confirmedCount: confirmed,
		});
	}

	let totalPrimes = 0;
	for (let i = 2; i <= limit; i++) if (crossedBy[i] === 0) totalPrimes++;
	steps.push({
		prime: -1,
		newlyCrossed: [],
		alreadyCrossed: [],
		crossedBy: [...crossedBy],
		confirmedCount: totalPrimes,
	});
	return steps;
}

export interface CrtCell {
	r1: number;
	r2: number;
	values: number[];
}

export interface CrtTable {
	m: number;
	n: number;
	coprime: boolean;
	/** Idempotent e1 == 1 (mod m), 0 (mod n); null if not coprime. */
	e1: number | null;
	/** Idempotent e2 == 0 (mod m), 1 (mod n); null if not coprime. */
	e2: number | null;
	cells: CrtCell[][];
}

export function buildCrtTable(m: number, n: number): CrtTable {
	const g = gcd(m, n);
	const coprime = g === 1;
	const mn = m * n;
	const cells: CrtCell[][] = Array.from({ length: m }, (_, r1) =>
		Array.from({ length: n }, (_, r2) => ({ r1, r2, values: [] })),
	);
	for (let x = 0; x < mn; x++) {
		cells[x % m][x % n].values.push(x);
	}
	let e1: number | null = null;
	let e2: number | null = null;
	if (coprime) {
		const invN = modInv(n, m);
		const invM = modInv(m, n);
		if (invN !== null && invM !== null) {
			e1 = mod(n * invN, mn);
			e2 = mod(m * invM, mn);
		}
	}
	return { m, n, coprime, e1, e2, cells };
}

export function legendreSymbol(a: number, p: number): -1 | 0 | 1 {
	const r = mod(a, p);
	if (r === 0) return 0;
	const v = modPow(r, (p - 1) / 2, p);
	return v === 1 ? 1 : -1;
}

export function quadraticResidues(p: number): {
	qr: number[];
	qnr: number[];
	squares: { x: number; sq: number }[];
} {
	const qrSet = new Set<number>();
	const squares: { x: number; sq: number }[] = [];
	for (let x = 1; x < p; x++) {
		const sq = (x * x) % p;
		squares.push({ x, sq });
		qrSet.add(sq);
	}
	const qr = [...qrSet].sort((a, b) => a - b);
	const qnr: number[] = [];
	for (let a = 1; a < p; a++) {
		if (!qrSet.has(a)) qnr.push(a);
	}
	return { qr, qnr, squares };
}

/**
 * Eisenstein's lattice-point count for two distinct odd primes p, q:
 * points (x, y) with 1 <= x <= (p-1)/2, 1 <= y <= (q-1)/2, split by the diagonal y = (q/p) x.
 */
export function eisensteinCounts(
	p: number,
	q: number,
): {
	below: number;
	above: number;
	total: number;
	points: { x: number; y: number; side: "below" | "above" }[];
} {
	const px = (p - 1) / 2;
	const qy = (q - 1) / 2;
	let below = 0;
	let above = 0;
	const points: { x: number; y: number; side: "below" | "above" }[] = [];
	for (let x = 1; x <= px; x++) {
		for (let y = 1; y <= qy; y++) {
			// y < (q/p) x  <=>  p*y < q*x (equality impossible since gcd(p,q)=1 and x < p)
			const side = p * y < q * x ? "below" : "above";
			if (side === "below") below++;
			else above++;
			points.push({ x, y, side });
		}
	}
	return { below, above, total: px * qy, points };
}

export type GaussianKind =
	| "zero"
	| "unit"
	| "ramified"
	| "split"
	| "inert"
	| "composite";

export interface GaussianPoint {
	a: number;
	b: number;
	norm: number;
	kind: GaussianKind;
}

export function classifyGaussian(a: number, b: number): GaussianPoint {
	const norm = a * a + b * b;
	if (norm === 0) return { a, b, norm, kind: "zero" };
	if (norm === 1) return { a, b, norm, kind: "unit" };
	if (a === 0 || b === 0) {
		const m = Math.abs(a + b);
		if (isPrime(m) && m % 4 === 3) return { a, b, norm, kind: "inert" };
		return { a, b, norm, kind: "composite" };
	}
	if (norm === 2) return { a, b, norm, kind: "ramified" };
	if (isPrime(norm)) return { a, b, norm, kind: "split" };
	return { a, b, norm, kind: "composite" };
}

export interface EcPoint {
	x: number;
	y: number;
}

export function ecPointsMod(a: number, b: number, p: number): EcPoint[] {
	const pts: EcPoint[] = [];
	for (let x = 0; x < p; x++) {
		const rhs = mod(x * x * x + a * x + b, p);
		for (let y = 0; y < p; y++) {
			if ((y * y) % p === rhs) pts.push({ x, y });
		}
	}
	return pts;
}

export function ecAddMod(
	P: EcPoint | null,
	Q: EcPoint | null,
	a: number,
	p: number,
): { sum: EcPoint | null; slope: number | null; negSum: EcPoint | null } {
	if (!P)
		return {
			sum: Q,
			slope: null,
			negSum: Q ? { x: Q.x, y: mod(-Q.y, p) } : null,
		};
	if (!Q) return { sum: P, slope: null, negSum: { x: P.x, y: mod(-P.y, p) } };
	if (P.x === Q.x && mod(P.y + Q.y, p) === 0) {
		return { sum: null, slope: null, negSum: null };
	}
	let slope: number;
	if (P.x === Q.x && P.y === Q.y) {
		const inv = modInv(mod(2 * P.y, p), p);
		if (inv === null) return { sum: null, slope: null, negSum: null };
		slope = mod((3 * P.x * P.x + a) * inv, p);
	} else {
		const inv = modInv(mod(Q.x - P.x, p), p);
		if (inv === null) return { sum: null, slope: null, negSum: null };
		slope = mod((Q.y - P.y) * inv, p);
	}
	const x3 = mod(slope * slope - P.x - Q.x, p);
	const y3 = mod(slope * (P.x - x3) - P.y, p);
	return {
		sum: { x: x3, y: y3 },
		slope,
		negSum: { x: x3, y: mod(-y3, p) },
	};
}

export function ecMultiplesMod(
	P: EcPoint,
	a: number,
	p: number,
	maxSteps = 40,
): (EcPoint | null)[] {
	const seq: (EcPoint | null)[] = [P];
	let cur: EcPoint | null = P;
	for (let k = 2; k <= maxSteps; k++) {
		cur = ecAddMod(cur, P, a, p).sum;
		seq.push(cur);
		if (cur === null) break;
	}
	return seq;
}

/** Real elliptic curve y^2 = x^3 + ax + b addition for finite points P, Q. */
export function ecAddReal(
	P: EcPoint,
	Q: EcPoint,
	a: number,
): { sum: EcPoint; negSum: EcPoint; slope: number } | null {
	const same = Math.abs(P.x - Q.x) < 1e-9 && Math.abs(P.y - Q.y) < 1e-9;
	if (!same && Math.abs(P.x - Q.x) < 1e-9) return null;
	if (same && Math.abs(P.y) < 1e-9) return null;
	const slope = same
		? (3 * P.x * P.x + a) / (2 * P.y)
		: (Q.y - P.y) / (Q.x - P.x);
	const x3 = slope * slope - P.x - Q.x;
	const yNeg = P.y + slope * (x3 - P.x);
	return {
		slope,
		negSum: { x: x3, y: yNeg },
		sum: { x: x3, y: -yNeg },
	};
}

/** Prime counting function pi(x) up to maxX via sieve. */
export function primeCountArray(maxX: number): number[] {
	const isP = new Uint8Array(maxX + 1).fill(1);
	isP[0] = 0;
	isP[1] = 0;
	for (let i = 2; i * i <= maxX; i++) {
		if (isP[i]) {
			for (let j = i * i; j <= maxX; j += i) isP[j] = 0;
		}
	}
	const pi = new Array<number>(maxX + 1).fill(0);
	let c = 0;
	for (let i = 0; i <= maxX; i++) {
		if (isP[i]) c++;
		pi[i] = c;
	}
	return pi;
}

/** Logarithmic integral li(x) = int_2^x dt/ln(t) = int_{ln 2}^{ln x} (e^u / u) du by Simpson's rule. */
export function logIntegral(x: number): number {
	if (x <= 2) return 0;
	const a = Math.log(2);
	const b = Math.log(x);
	const n = 400;
	const h = (b - a) / n;
	let s = Math.exp(a) / a + Math.exp(b) / b;
	for (let i = 1; i < n; i++) {
		const u = a + i * h;
		s += ((i % 2 === 1 ? 4 : 2) * Math.exp(u)) / u;
	}
	return (s * h) / 3;
}

/** Complex arithmetic helper for zeta(1/2 + it). */
function cMul(a: [number, number], b: [number, number]): [number, number] {
	return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
}

function cDiv(a: [number, number], b: [number, number]): [number, number] {
	const d = b[0] * b[0] + b[1] * b[1];
	return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
}

function cPowRealBase(base: number, exp: [number, number]): [number, number] {
	const lnb = Math.log(base);
	const mag = Math.exp(exp[0] * lnb);
	const ang = exp[1] * lnb;
	return [mag * Math.cos(ang), mag * Math.sin(ang)];
}

/** |zeta(1/2 + it)| via Euler-Maclaurin (N=32, up to B_12); accurate to <1e-7 for |t| <= 45. */
export function zetaCriticalMagnitude(t: number): number {
	const N = 32;
	let re = 0;
	let im = 0;
	for (let n = 1; n < N; n++) {
		const [tr, ti] = cPowRealBase(n, [-0.5, -t]);
		re += tr;
		im += ti;
	}
	// N^(1-s) / (s-1) + 0.5 * N^(-s)
	const n1s = cPowRealBase(N, [0.5, -t]);
	const q = cDiv(n1s, [-0.5, t]);
	const halfNs = cPowRealBase(N, [-0.5, -t]);
	re += q[0] + 0.5 * halfNs[0];
	im += q[1] + 0.5 * halfNs[1];

	const bernoulli: [number, number][] = [
		[2, 1 / 6],
		[4, -1 / 30],
		[6, 1 / 42],
		[8, -1 / 30],
		[10, 5 / 66],
		[12, -691 / 2730],
	];
	let fact = 1;
	let prevK = 1;
	for (const [k2, bval] of bernoulli) {
		for (let m = prevK + 1; m <= k2; m++) fact *= m;
		prevK = k2;
		let poch: [number, number] = [1, 0];
		for (let j = 0; j < k2 - 1; j++) {
			poch = cMul(poch, [0.5 + j, t]);
		}
		const np = cPowRealBase(N, [-(0.5 + k2 - 1), -t]);
		const prod = cMul(poch, np);
		const scale = bval / fact;
		re += scale * prod[0];
		im += scale * prod[1];
	}
	return Math.hypot(re, im);
}
