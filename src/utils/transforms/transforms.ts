// Maths for the figures of the Fourier / Laplace / z-transform post (TransformProbe,
// PoleExplorer, PlaneMap). Every test signal is a sum of exponentials Σ c_k e^{p_k t} for t ≥ 0,
// so its running transform ∫₀ᵀ f(t) e^{−st} dt and its transform Σ c_k / (s − p_k) have closed
// forms. Checked against numerical quadrature by a script. No DOM access: runs at build time, in
// the browser and in node.

export interface Complex {
	re: number;
	im: number;
}

export const cx = (re: number, im = 0): Complex => ({ re, im });
export const add = (a: Complex, b: Complex) => cx(a.re + b.re, a.im + b.im);
export const sub = (a: Complex, b: Complex) => cx(a.re - b.re, a.im - b.im);
export const mul = (a: Complex, b: Complex) =>
	cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
export const div = (a: Complex, b: Complex) => {
	const d = b.re * b.re + b.im * b.im;
	return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};
export const abs = (a: Complex) => Math.hypot(a.re, a.im);
export const arg = (a: Complex) => Math.atan2(a.im, a.re);
export const cexp = (a: Complex) =>
	cx(Math.exp(a.re) * Math.cos(a.im), Math.exp(a.re) * Math.sin(a.im));

// ---------------------------------------------------------------------------------------------
// TransformProbe: one-sided transforms of sums of exponentials

export type ProbeSignalId = "decay" | "ring" | "cos" | "step" | "grow";

export interface ProbeSignal {
	id: ProbeSignalId;
	label: string;
	/** Terms c e^{pt}; complex ones come in conjugate pairs so the sum is real. */
	terms: { c: Complex; p: Complex }[];
	/** The transform as text. */
	formula: string;
}

const HALF = cx(0.5);
export const PROBE_SIGNALS: Record<ProbeSignalId, ProbeSignal> = {
	decay: {
		id: "decay",
		label: "e^(−t)",
		terms: [{ c: cx(1), p: cx(-1) }],
		formula: "1 / (s + 1)",
	},
	ring: {
		id: "ring",
		label: "e^(−t/2) cos 3t",
		terms: [
			{ c: HALF, p: cx(-0.5, 3) },
			{ c: HALF, p: cx(-0.5, -3) },
		],
		formula: "(s + ½) / ((s + ½)² + 9)",
	},
	cos: {
		id: "cos",
		label: "cos 3t",
		terms: [
			{ c: HALF, p: cx(0, 3) },
			{ c: HALF, p: cx(0, -3) },
		],
		formula: "s / (s² + 9)",
	},
	step: {
		id: "step",
		label: "1 (unit step)",
		terms: [{ c: cx(1), p: cx(0) }],
		formula: "1 / s",
	},
	grow: {
		id: "grow",
		label: "e^(t/2)",
		terms: [{ c: cx(1), p: cx(0.5) }],
		formula: "1 / (s − ½)",
	},
};

/** f(t) for t ≥ 0. */
export function signalAt(sig: ProbeSignal, t: number): number {
	return sig.terms.reduce(
		(acc, { c, p }) => acc + mul(c, cexp(cx(p.re * t, p.im * t))).re,
		0,
	);
}

/** Abscissa of convergence: the integral converges exactly when Re s exceeds it. */
export const abscissa = (sig: ProbeSignal) =>
	Math.max(...sig.terms.map((t) => t.p.re));

/** Running transform ∫₀ᵀ f(t) e^{−st} dt. */
export function runningTransform(
	sig: ProbeSignal,
	s: Complex,
	T: number,
): Complex {
	return sig.terms.reduce((acc, { c, p }) => {
		const q = sub(p, s);
		// ∫₀ᵀ e^{qt} dt = (e^{qT} − 1) / q, or T when q = 0.
		const part =
			abs(q) < 1e-9 ? cx(T) : div(sub(cexp(cx(q.re * T, q.im * T)), cx(1)), q);
		return add(acc, mul(c, part));
	}, cx(0));
}

/** F(s) = Σ c_k / (s − p_k), or undefined when s is outside the region of convergence. */
export function transformAt(sig: ProbeSignal, s: Complex): Complex | undefined {
	if (s.re <= abscissa(sig) + 1e-9) return undefined;
	return sig.terms.reduce(
		(acc, { c, p }) => add(acc, div(c, sub(s, p))),
		cx(0),
	);
}

// ---------------------------------------------------------------------------------------------
// PoleExplorer: h(t) = e^{at} cos bt with poles a ± ib, or h[n] = rⁿ cos θn with poles r e^{±iθ}

export type Domain = "s" | "z";

/** Laplace transform of e^{at} cos(bt) u(t): (s − a) / ((s − a)² + b²). */
export function cosTransformS(a: number, b: number, s: Complex): Complex {
	const u = sub(s, cx(a));
	if (Math.abs(b) < 1e-9) return div(cx(1), u);
	return div(u, add(mul(u, u), cx(b * b)));
}

/** z-transform of rⁿ cos(θn) u[n]: z(z − r cos θ) / (z² − 2r cos θ z + r²). */
export function cosTransformZ(r: number, theta: number, z: Complex): Complex {
	const c = r * Math.cos(theta);
	if (Math.abs(Math.sin(theta)) < 1e-9) return div(z, sub(z, cx(c)));
	const num = mul(z, sub(z, cx(c)));
	const den = add(sub(mul(z, z), mul(cx(2 * c), z)), cx(r * r));
	return div(num, den);
}

export type Verdict = "stable" | "marginal" | "unstable";

/** Stability of a pole: left half-plane for s, inside the unit circle for z. */
export function verdict(domain: Domain, p: Complex): Verdict {
	const margin = domain === "s" ? p.re : abs(p) - 1;
	return Math.abs(margin) < 1e-6
		? "marginal"
		: margin < 0
			? "stable"
			: "unstable";
}

// ---------------------------------------------------------------------------------------------
// PlaneMap: z = e^{sT}

/** z = e^{sT}. */
export const sToZ = (s: Complex, T: number) => cexp(cx(s.re * T, s.im * T));

/** The frequency in (−π/T, π/T] that samples taken every T cannot tell apart from w. */
export function principalFrequency(w: number, T: number): number {
	const period = (2 * Math.PI) / T;
	const r = w - period * Math.round(w / period);
	return r <= -period / 2 + 1e-12 ? r + period : r;
}

/** Heavy-ball iterates on ½λw²: w_{n+1} = w_n − k w_n + β(w_n − w_{n−1}), k = ηλ, w_{−1} = w_0 = 1. */
export function heavyBall(beta: number, k: number, n: number): number[] {
	const w = [1];
	let prev = 1;
	for (let i = 0; i < n; i++) {
		const cur = w[i];
		w.push(cur - k * cur + beta * (cur - prev));
		prev = cur;
	}
	return w;
}
