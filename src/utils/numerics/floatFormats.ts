// Binary floating-point formats used in deep learning, and exact round-to-nearest-even encoding
// of a JavaScript number (an IEEE double) into any of them. Used by FloatBits.astro.
//
// A format has e exponent bits and m mantissa (fraction) bits with bias 2^(e−1) − 1. "ieee"
// formats reserve the all-ones exponent for ±inf and NaN (FP32, TF32, FP16, BF16, FP8 E5M2).
// "fn" formats (FP8 E4M3 as in the OCP spec, `float8_e4m3fn` in ml_dtypes) have no infinity:
// the all-ones exponent holds normal numbers, except mantissa all ones, which is NaN; values
// that round past the largest finite number become NaN.
// All arithmetic below is exact in doubles, because it only scales by powers of two and rounds
// a double to an integer. The one caveat is that the input has already been rounded to a double,
// so a decimal exactly halfway between two FP32 numbers can round differently (double rounding).

export interface FloatFormat {
	name: string;
	e: number;
	m: number;
	kind: "ieee" | "fn";
}

export const FORMATS: FloatFormat[] = [
	{ name: "FP32", e: 8, m: 23, kind: "ieee" },
	{ name: "TF32", e: 8, m: 10, kind: "ieee" },
	{ name: "FP16", e: 5, m: 10, kind: "ieee" },
	{ name: "BF16", e: 8, m: 7, kind: "ieee" },
	{ name: "FP8 E4M3", e: 4, m: 3, kind: "fn" },
	{ name: "FP8 E5M2", e: 5, m: 2, kind: "ieee" },
];

export interface FormatLimits {
	bias: number;
	/** Largest finite value. */
	max: number;
	minNormal: number;
	minSubnormal: number;
	/** Gap between 1 and the next number, 2^−m. */
	eps: number;
}

export function limits(f: FloatFormat): FormatLimits {
	const bias = 2 ** (f.e - 1) - 1;
	const emax = f.kind === "ieee" ? 2 ** f.e - 2 - bias : 2 ** f.e - 1 - bias;
	// fn formats lose the top mantissa code of the top exponent to NaN.
	const topFrac = f.kind === "ieee" ? 2 - 2 ** -f.m : 2 - 2 * 2 ** -f.m;
	return {
		bias,
		max: topFrac * 2 ** emax,
		minNormal: 2 ** (1 - bias),
		minSubnormal: 2 ** (1 - bias - f.m),
		eps: 2 ** -f.m,
	};
}

/** Round half to even. */
function rne(v: number): number {
	const fl = Math.floor(v);
	const d = v - fl;
	if (d > 0.5) return fl + 1;
	if (d < 0.5) return fl;
	return fl % 2 === 0 ? fl : fl + 1;
}

export interface Encoded {
	sign: number;
	/** Biased exponent field. */
	exponent: number;
	/** Fraction field as an integer in [0, 2^m). */
	fraction: number;
	/** The value the bits stand for. */
	value: number;
	kind: "zero" | "subnormal" | "normal" | "inf" | "nan";
	/** Distance to the next representable magnitude above |value| (the ULP), for finite values. */
	ulp: number;
	/** Bit string: sign, exponent, fraction. */
	bits: string;
}

/** Encode x in format f with round-to-nearest-even. */
export function encode(x: number, f: FloatFormat): Encoded {
	const L = limits(f);
	const emin = 1 - L.bias;
	const expAll = 2 ** f.e - 1;
	const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
	const pack = (
		exponent: number,
		fraction: number,
		value: number,
		kind: Encoded["kind"],
		ulp: number,
	): Encoded => ({
		sign,
		exponent,
		fraction,
		value,
		kind,
		ulp,
		bits: `${sign}${exponent.toString(2).padStart(f.e, "0")}${fraction.toString(2).padStart(f.m, "0")}`,
	});
	const nan = () => pack(expAll, 2 ** f.m - 1, Number.NaN, "nan", Number.NaN);
	const inf = () =>
		pack(
			expAll,
			0,
			sign ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY,
			"inf",
			Number.NaN,
		);
	if (Number.isNaN(x)) return nan();
	const a = Math.abs(x);
	if (!Number.isFinite(a)) return f.kind === "ieee" ? inf() : nan();
	// Exponent of the binade, clamped at the subnormal range.
	let E = a === 0 ? emin : Math.max(emin, Math.floor(Math.log2(a)));
	if (a !== 0 && 2 ** E > a) E -= 1; // guard against log2 rounding up
	if (a !== 0 && 2 ** (E + 1) <= a) E += 1;
	E = Math.max(emin, E);
	const quantum = 2 ** (E - f.m);
	let q = rne(a / quantum) * quantum;
	if (q > L.max) return f.kind === "ieee" ? inf() : nan();
	const s = sign ? -1 : 1;
	if (q === 0) return pack(0, 0, s * 0, "zero", L.minSubnormal);
	if (q < L.minNormal) {
		return pack(0, q / L.minSubnormal, s * q, "subnormal", L.minSubnormal);
	}
	let Eq = E;
	if (q >= 2 ** (E + 1)) Eq = E + 1; // rounded up into the next binade
	q = Math.min(q, L.max);
	const fraction = Math.round((q / 2 ** Eq - 1) * 2 ** f.m);
	return pack(Eq + L.bias, fraction, s * q, "normal", 2 ** (Eq - f.m));
}

/** Value of a bit pattern (sign, biased exponent, fraction) in format f. */
export function decode(
	sign: number,
	exponent: number,
	fraction: number,
	f: FloatFormat,
): number {
	const L = limits(f);
	const expAll = 2 ** f.e - 1;
	const s = sign ? -1 : 1;
	if (exponent === expAll) {
		if (f.kind === "ieee")
			return fraction === 0 ? s * Number.POSITIVE_INFINITY : Number.NaN;
		if (fraction === 2 ** f.m - 1) return Number.NaN;
	}
	if (exponent === 0) return s * fraction * L.minSubnormal;
	return s * (1 + fraction / 2 ** f.m) * 2 ** (exponent - L.bias);
}
