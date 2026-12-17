// Taylor polynomials for the Taylor-series post and its figure (TaylorExplorer): for a few
// functions with closed-form derivatives, the coefficients c_k = f⁽ᵏ⁾(a) / k! about any centre a,
// the radius of convergence of the series, Horner evaluation of T_n(x) and a readable formula.
// Plain numbers only, so it runs unchanged at build time, in the browser and in node tests.

export type TaylorFnId = "exp" | "sin" | "log1p" | "sqrt" | "lorentz";

export interface TaylorFn {
	id: TaylorFnId;
	/** Label for the function picker. */
	label: string;
	f: (x: number) => number;
	/** c_k = f⁽ᵏ⁾(a) / k!. */
	coeff: (k: number, a: number) => number;
	/** Radius of convergence of the series about a (Infinity if it converges everywhere). */
	radius: (a: number) => number;
	xRange: [number, number];
	yRange: [number, number];
	/** Allowed centres (inside the function's domain). */
	aRange: [number, number];
	defaultA: number;
	/** Why the radius is what it is, shown under the plot. */
	radiusNote: string;
}

/** k! as a float; exact up to 18!, which is past the largest degree the figure offers. */
export function factorial(k: number): number {
	let p = 1;
	for (let i = 2; i <= k; i++) p *= i;
	return p;
}

/** Generalised binomial coefficient C(r, k) = r (r − 1) … (r − k + 1) / k!. */
export function binom(r: number, k: number): number {
	let p = 1;
	for (let i = 0; i < k; i++) p *= (r - i) / (i + 1);
	return p;
}

export const TAYLOR_FNS: Record<TaylorFnId, TaylorFn> = {
	exp: {
		id: "exp",
		label: "eˣ",
		f: Math.exp,
		// Every derivative of eˣ is eˣ.
		coeff: (k, a) => Math.exp(a) / factorial(k),
		radius: () => Number.POSITIVE_INFINITY,
		xRange: [-4, 3],
		yRange: [-2, 20],
		aRange: [-3, 2],
		defaultA: 0,
		radiusNote: "eˣ has no singularities, so the series converges for every x.",
	},
	sin: {
		id: "sin",
		label: "sin x",
		f: Math.sin,
		// Derivatives cycle sin, cos, −sin, −cos: f⁽ᵏ⁾(a) = sin(a + kπ/2).
		coeff: (k, a) => Math.sin(a + (k * Math.PI) / 2) / factorial(k),
		radius: () => Number.POSITIVE_INFINITY,
		xRange: [-8, 8],
		yRange: [-2.5, 2.5],
		aRange: [-6, 6],
		defaultA: 0,
		radiusNote:
			"sin x has no singularities, so the series converges for every x.",
	},
	log1p: {
		id: "log1p",
		label: "ln(1 + x)",
		f: (x) => (x > -1 ? Math.log1p(x) : Number.NaN),
		// f'(x) = 1/(1 + x), f⁽ᵏ⁾(x) = (−1)^(k+1) (k − 1)! / (1 + x)^k for k ≥ 1.
		coeff: (k, a) =>
			k === 0 ? Math.log1p(a) : (k % 2 === 1 ? 1 : -1) / (k * (1 + a) ** k),
		radius: (a) => 1 + a,
		xRange: [-1, 4],
		yRange: [-3, 3],
		aRange: [-0.8, 2.5],
		defaultA: 0,
		radiusNote:
			"ln(1 + x) blows up at x = −1, so the series converges only within distance 1 + a of the centre.",
	},
	sqrt: {
		id: "sqrt",
		label: "√x",
		f: (x) => (x >= 0 ? Math.sqrt(x) : Number.NaN),
		// √x = √a · (1 + h/a)^(1/2) with h = x − a, so c_k = C(1/2, k) a^(1/2 − k).
		coeff: (k, a) => binom(0.5, k) * a ** (0.5 - k),
		radius: (a) => a,
		xRange: [0, 10],
		yRange: [-1, 4],
		aRange: [0.5, 8],
		defaultA: 4,
		radiusNote:
			"√x has a branch point at x = 0 where its derivatives blow up, so the series reaches only distance a.",
	},
	lorentz: {
		id: "lorentz",
		label: "1 / (1 + x²)",
		f: (x) => 1 / (1 + x * x),
		// 1/(1 + x²) = Im[1/(x − i)], and 1/(x − i) = Σ (−1)^k (x − a)^k / (a − i)^(k+1).
		// With a − i = r e^(−iθ), θ = atan2(1, a): c_k = (−1)^k r^(−(k+1)) sin((k + 1) θ).
		coeff: (k, a) => {
			const r = Math.hypot(a, 1);
			const th = Math.atan2(1, a);
			return ((k % 2 === 0 ? 1 : -1) * Math.sin((k + 1) * th)) / r ** (k + 1);
		},
		radius: (a) => Math.hypot(a, 1),
		xRange: [-3, 3],
		yRange: [-1, 2],
		aRange: [-2, 2],
		defaultA: 0,
		radiusNote:
			"1/(1 + x²) is smooth on the real line but blows up at the complex points ±i, at distance √(1 + a²).",
	},
};

/** Coefficients c_0 … c_n of the degree-n Taylor polynomial of `fn` about `a`. */
export function taylorCoefficients(
	fn: TaylorFn,
	a: number,
	n: number,
): number[] {
	return Array.from({ length: n + 1 }, (_, k) => fn.coeff(k, a));
}

/** T_n(x) = Σ c_k (x − a)^k, evaluated by Horner's rule. */
export function evalTaylor(c: readonly number[], a: number, x: number): number {
	const h = x - a;
	let s = 0;
	for (let k = c.length - 1; k >= 0; k--) s = s * h + c[k];
	return s;
}

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sup = (k: number) => [...String(k)].map((d) => SUP[Number(d)]).join("");

/** Short readable number: 4 significant digits, no trailing zeros. */
export function short(v: number): string {
	if (v === 0) return "0";
	const s = Number(v.toPrecision(4)).toString();
	return s.includes("e") ? v.toExponential(2) : s;
}

/**
 * The polynomial as text, e.g. "1 + x + 0.5x² + 0.1667x³ + …", showing at most `terms`
 * nonzero terms. Zero coefficients (like the even terms of sin x) are skipped.
 */
export function formatPolynomial(
	c: readonly number[],
	a: number,
	terms = 5,
): string {
	const base = a === 0 ? "x" : `(x ${a > 0 ? "−" : "+"} ${short(Math.abs(a))})`;
	const parts: string[] = [];
	let shown = 0;
	let more = false;
	for (let k = 0; k < c.length; k++) {
		if (Math.abs(c[k]) < 1e-12) continue;
		if (shown === terms) {
			more = true;
			break;
		}
		const mag = Math.abs(c[k]);
		const num = k > 0 && Math.abs(mag - 1) < 1e-12 ? "" : short(mag);
		const pow = k === 0 ? "" : k === 1 ? base : `${base}${sup(k)}`;
		const term = `${num}${pow}`;
		parts.push(
			shown === 0
				? `${c[k] < 0 ? "−" : ""}${term}`
				: `${c[k] < 0 ? "−" : "+"} ${term}`,
		);
		shown++;
	}
	if (parts.length === 0) return "0";
	return parts.join(" ") + (more ? " + …" : "");
}
