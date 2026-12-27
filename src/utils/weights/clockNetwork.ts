// Logic of ClockNetwork.astro: a small trained network that adds on a 59-hour clock, run in the
// page. Its three weight matrices were trained in PyTorch on 35% of the 3,481 sums and are stored
// in clockWeights.json with 8 bits per number. Two other sets of weights can take their place:
// one cosine per neuron, read out of the trained weights, and nine neurons written by hand.
//   score(c) = Σ_m (A[a, m] + B[b, m])² · W[c, m]

export const P = 59;

export interface Weights {
	/** Number of neurons. */
	m: number;
	/** 59 rows of m numbers each. */
	A: Float32Array;
	B: Float32Array;
	W: Float32Array;
}

/** What one neuron is reduced to: 1 frequency, 3 amplitudes and 2 phases. */
export interface Wave {
	/** Whole waves around the clock. */
	k: number;
	/** Amplitudes in A, B and W. */
	amp: [number, number, number];
	/** Phases in A and B, and the phase measured in W. */
	x: number;
	y: number;
	z: number;
}

interface Packed {
	scale: number;
	data: string;
}
export interface PackedWeights {
	A: Packed;
	B: Packed;
	W: Packed;
	/** One bit per sum a · 59 + b: was it a training example? */
	seen: string;
}

const bytes = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

export function unpack(p: PackedWeights): Weights {
	const read = (q: Packed) =>
		Float32Array.from(new Int8Array(bytes(q.data).buffer), (v) => v * q.scale);
	const A = read(p.A);
	return { m: A.length / P, A, B: read(p.B), W: read(p.W) };
}

export function seenSums(p: PackedWeights): (a: number, b: number) => boolean {
	const bits = bytes(p.seen);
	return (a, b) => {
		const i = a * P + b;
		return ((bits[i >> 3] >> (7 - (i % 8))) & 1) === 1;
	};
}

/** The network's score for each of the 59 possible answers to a + b. */
export function scores(w: Weights, a: number, b: number): Float64Array {
	const out = new Float64Array(P);
	for (let i = 0; i < w.m; i++) {
		const h = (w.A[a * w.m + i] + w.B[b * w.m + i]) ** 2;
		for (let c = 0; c < P; c++) out[c] += h * w.W[c * w.m + i];
	}
	return out;
}

export function best(s: ArrayLike<number>): number {
	let top = 0;
	for (let c = 1; c < s.length; c++) if (s[c] > s[top]) top = c;
	return top;
}

/** How many of the 3,481 sums the weights answer correctly. */
export function countCorrect(w: Weights): number {
	let ok = 0;
	for (let a = 0; a < P; a++)
		for (let b = 0; b < P; b++) if (best(scores(w, a, b)) === (a + b) % P) ok++;
	return ok;
}

/** The strongest single cosine in column i of a 59 × m matrix, from its discrete Fourier sum. */
function strongest(X: Float32Array, m: number, i: number) {
	let top = { k: 0, amp: 0, phase: 0 };
	for (let k = 1; k <= (P - 1) / 2; k++) {
		let re = 0;
		let im = 0;
		for (let t = 0; t < P; t++) {
			const u = (2 * Math.PI * k * t) / P;
			re += X[t * m + i] * Math.cos(u);
			im -= X[t * m + i] * Math.sin(u);
		}
		const amp = (2 * Math.hypot(re, im)) / P;
		if (amp > top.amp) top = { k, amp, phase: Math.atan2(im, re) };
	}
	return top;
}

/** Every neuron whose three weight vectors share one frequency, as a Wave. */
export function readWaves(w: Weights): Wave[] {
	const out: Wave[] = [];
	for (let i = 0; i < w.m; i++) {
		const [a, b, c] = [w.A, w.B, w.W].map((X) => strongest(X, w.m, i));
		if (a.k !== b.k || a.k !== c.k) continue;
		out.push({
			k: a.k,
			amp: [a.amp, b.amp, c.amp],
			x: a.phase,
			y: b.phase,
			z: c.phase,
		});
	}
	return out;
}

/** Weights made of pure cosines, with the output phase set by the rule z = x + y. */
export function fromWaves(waves: Wave[]): Weights {
	const m = waves.length;
	const make = (amp: (q: Wave) => number, phase: (q: Wave) => number) => {
		const X = new Float32Array(P * m);
		for (let t = 0; t < P; t++)
			waves.forEach((q, i) => {
				X[t * m + i] =
					amp(q) * Math.cos((2 * Math.PI * q.k * t) / P + phase(q));
			});
		return X;
	};
	return {
		m,
		A: make(
			(q) => q.amp[0],
			(q) => q.x,
		),
		B: make(
			(q) => q.amp[1],
			(q) => q.y,
		),
		W: make(
			(q) => q.amp[2],
			(q) => q.x + q.y,
		),
	};
}

/** No training: one frequency, input phases on a 3 × 3 grid, output phase x + y. */
export function handWritten(k = 1): Wave[] {
	const thirds = [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3];
	return thirds.flatMap((x) =>
		thirds.map((y) => ({ k, amp: [1, 1, 1] as Wave["amp"], x, y, z: x + y })),
	);
}
