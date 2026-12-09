// Small Fourier toolkit for the Fourier-analysis post and its figures (DftExplorer,
// AliasingExplorer): a direct DFT and a radix-2 FFT, circular convolution and autocorrelation,
// partial reconstruction from the lowest frequencies, the alias of a sampled frequency, and the
// test signals the figures offer. Everything is plain arrays of numbers so it runs unchanged at
// build time, in the browser and in node test scripts.

export interface Complex {
	re: number;
	im: number;
}

/** Direct DFT, X_k = Σ_n x_n e^{−2πi kn/N}. O(N²); fine for the N ≤ 256 used in the figures. */
export function dft(x: readonly number[]): Complex[] {
	const n = x.length;
	const out: Complex[] = [];
	for (let k = 0; k < n; k++) {
		let re = 0;
		let im = 0;
		for (let j = 0; j < n; j++) {
			const a = (-2 * Math.PI * k * j) / n;
			re += x[j] * Math.cos(a);
			im += x[j] * Math.sin(a);
		}
		out.push({
			re: Math.abs(re) < 1e-12 ? 0 : re,
			im: Math.abs(im) < 1e-12 ? 0 : im,
		});
	}
	return out;
}

/** Recursive radix-2 FFT of a complex sequence whose length is a power of two. */
export function fft(x: readonly Complex[], inverse = false): Complex[] {
	const n = x.length;
	if (n === 1) return [{ ...x[0] }];
	if (n & (n - 1)) throw new Error("fft: length must be a power of two");
	const even = fft(
		x.filter((_, i) => i % 2 === 0),
		inverse,
	);
	const odd = fft(
		x.filter((_, i) => i % 2 === 1),
		inverse,
	);
	const out: Complex[] = new Array(n);
	const sign = inverse ? 1 : -1;
	for (let k = 0; k < n / 2; k++) {
		const a = (sign * 2 * Math.PI * k) / n;
		const w = { re: Math.cos(a), im: Math.sin(a) };
		const t = {
			re: w.re * odd[k].re - w.im * odd[k].im,
			im: w.re * odd[k].im + w.im * odd[k].re,
		};
		out[k] = { re: even[k].re + t.re, im: even[k].im + t.im };
		out[k + n / 2] = { re: even[k].re - t.re, im: even[k].im - t.im };
	}
	return out;
}

const toComplex = (x: readonly number[]): Complex[] =>
	x.map((re) => ({ re, im: 0 }));

/** Inverse FFT, divided by n, returning the real parts. */
export function ifftReal(x: readonly Complex[]): number[] {
	return fft(x, true).map((c) => c.re / x.length);
}

/** Circular convolution (h ⊛ x)_n = Σ_m h_m x_{(n−m) mod N}, computed directly. */
export function circularConvolve(
	x: readonly number[],
	h: readonly number[],
): number[] {
	const n = x.length;
	return x.map((_, i) => {
		let s = 0;
		for (let m = 0; m < n; m++) s += (h[m] ?? 0) * x[(((i - m) % n) + n) % n];
		return s;
	});
}

/** The same convolution through the convolution theorem: IFFT(FFT(x) · FFT(h)). */
export function circularConvolveFft(
	x: readonly number[],
	h: readonly number[],
): number[] {
	const n = x.length;
	const hx = Array.from({ length: n }, (_, i) => h[i] ?? 0);
	const X = fft(toComplex(x));
	const H = fft(toComplex(hx));
	return ifftReal(
		X.map((a, k) => ({
			re: a.re * H[k].re - a.im * H[k].im,
			im: a.re * H[k].im + a.im * H[k].re,
		})),
	);
}

/** Circular autocorrelation R(τ) = Σ_t x_t x_{(t+τ) mod N} through Wiener–Khinchin: IFFT(|FFT(x)|²). */
export function autocorrelationFft(x: readonly number[]): number[] {
	const X = fft(toComplex(x));
	return ifftReal(X.map((a) => ({ re: a.re * a.re + a.im * a.im, im: 0 })));
}

/**
 * Keep frequencies k = 0..K and their mirrors N−K..N−1, zero the rest, and transform back: the best
 * approximation of x (in squared error) by sinusoids of frequency at most K cycles per window.
 */
export function lowpassReconstruct(
	X: readonly Complex[],
	keep: number,
): number[] {
	const n = X.length;
	const out: number[] = [];
	for (let j = 0; j < n; j++) {
		let s = 0;
		for (let k = 0; k < n; k++) {
			const freq = Math.min(k, n - k);
			if (freq > keep) continue;
			const a = (2 * Math.PI * k * j) / n;
			s += X[k].re * Math.cos(a) - X[k].im * Math.sin(a);
		}
		out.push(s / n);
	}
	return out;
}

/** Fraction of the energy Σ|X_k|² in frequencies at most `keep` (Parseval). */
export function energyKept(X: readonly Complex[], keep: number): number {
	const n = X.length;
	let all = 0;
	let kept = 0;
	X.forEach((c, k) => {
		const e = c.re * c.re + c.im * c.im;
		all += e;
		if (Math.min(k, n - k) <= keep) kept += e;
	});
	return all === 0 ? 1 : kept / all;
}

/** Frequency in [0, fs/2] that a sinusoid of frequency f appears as after sampling at rate fs. */
export function aliasFrequency(f: number, fs: number): number {
	const r = f - fs * Math.round(f / fs);
	return Math.abs(r);
}

export type SignalKind = "square" | "sawtooth" | "two-tone" | "pulse" | "chirp";

export const SIGNALS: { kind: SignalKind; label: string }[] = [
	{ kind: "square", label: "square wave" },
	{ kind: "sawtooth", label: "sawtooth" },
	{ kind: "two-tone", label: "two tones (3 and 10 cycles)" },
	{ kind: "pulse", label: "narrow pulse" },
	{ kind: "chirp", label: "chirp (rising frequency)" },
];

/** N samples over one window of a test signal. */
export function makeSignal(kind: SignalKind, n: number): number[] {
	return Array.from({ length: n }, (_, j) => {
		const t = j / n;
		switch (kind) {
			case "square":
				return t < 0.5 ? 1 : -1;
			case "sawtooth":
				return 2 * t - 1;
			case "two-tone":
				return (
					Math.sin(2 * Math.PI * 3 * t) + 0.5 * Math.cos(2 * Math.PI * 10 * t)
				);
			case "pulse":
				return Math.abs(t - 0.5) < 2.5 / n ? 1 : 0;
			case "chirp":
				return Math.sin(2 * Math.PI * (2 * t + 6 * t * t));
		}
	});
}
