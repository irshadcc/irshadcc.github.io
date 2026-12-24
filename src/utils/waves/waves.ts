// Physics and signal logic behind the figures in src/utils/waves (Wi-Fi and lidar post).
// Everything here is plain computation so it can be tested without a browser:
//   node --experimental-strip-types <script importing this file>

export const E_CHARGE = 1.602176634e-19;
export const H_PLANCK = 6.62607015e-34;
export const C_LIGHT = 299792458;

/** Seeded uniform generator on [0, 1), so figures replay the same noise. */
export function rng(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

export function normal(u: () => number): number {
	return Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

/** Poisson draw: Knuth's product for small means, rounded normal above 60. */
export function poisson(mean: number, u: () => number): number {
	if (mean <= 0) return 0;
	if (mean > 60)
		return Math.max(0, Math.round(mean + Math.sqrt(mean) * normal(u)));
	const limit = Math.exp(-mean);
	let k = 0;
	for (let p = u(); p > limit; p *= u()) k++;
	return k;
}

// ---------- Radiating charge (units with c = 1) ----------

export interface Motion {
	/** Position on the axis and velocity (fraction of c) at time t. */
	at: (t: number) => { z: number; beta: number };
}

/** At rest until t = 0, then speeds up smoothly for `ramp` and coasts at `beta`. */
export function kickMotion(beta: number, ramp = 1): Motion {
	return {
		at: (t) => {
			if (t <= 0) return { z: 0, beta: 0 };
			if (t >= ramp) return { z: beta * (ramp / 2 + t - ramp), beta };
			const s = t / ramp;
			return {
				z: beta * ramp * (s ** 3 - s ** 4 / 2),
				beta: beta * s * s * (3 - 2 * s),
			};
		},
	};
}

/** Sinusoidal motion with peak speed `beta` that radiates at wavelength `lambda`. */
export function shakeMotion(beta: number, lambda: number): Motion {
	const w = (2 * Math.PI) / lambda;
	return {
		at: (t) => ({
			z: (beta / w) * Math.sin(w * t),
			beta: beta * Math.cos(w * t),
		}),
	};
}

/**
 * One electric field line of a charge moving along z, seen at time t. The point emitted at the
 * earlier time s has travelled t - s since. A line keeps a fixed direction angle `theta0` in the
 * charge's own rest frame, which aberration turns into cos θ = (cos θ0 + β) / (1 + β cos θ0).
 * Returns [x, z] points from the charge outwards.
 */
export function fieldLine(
	m: Motion,
	t: number,
	theta0: number,
	reach: number,
	n = 240,
): [number, number][] {
	const pts: [number, number][] = [];
	for (let i = 0; i <= n; i++) {
		const r = (reach * i) / n;
		const { z, beta } = m.at(t - r);
		const c0 = Math.cos(theta0);
		const cos = (c0 + beta) / (1 + beta * c0);
		const sin =
			(Math.sin(theta0) * Math.sqrt(1 - beta * beta)) / (1 + beta * c0);
		pts.push([r * sin, z + r * cos]);
	}
	return pts;
}

// ---------- Half-wave antenna ----------

export interface AntennaState {
	/** Current as a fraction of the feed peak, positive upwards. */
	current: number;
	/** Charge per length as a fraction of its peak at the tips. */
	charge: number;
	/** Electron displacement as a fraction of the feed peak, positive upwards. */
	shift: number;
}

/** Half-wave dipole at height z in quarter waves (-1 to 1) and phase in radians. */
export function antennaAt(z: number, phase: number): AntennaState {
	const kz = (z * Math.PI) / 2;
	return {
		current: Math.cos(kz) * Math.cos(phase),
		charge: Math.sin(kz) * Math.sin(phase),
		shift: -Math.cos(kz) * Math.sin(phase),
	};
}

/** Feed current, electron speed and displacement in a copper half-wave dipole. */
export function antennaElectrons(
	powerW: number,
	freqHz: number,
	wireMm: number,
) {
	const w = 2 * Math.PI * freqHz;
	const rho = 1.68e-8;
	const n = 8.49e28;
	const skin = Math.sqrt((2 * rho) / (w * 4e-7 * Math.PI));
	const area = Math.PI * wireMm * 1e-3 * skin;
	const current = Math.sqrt((2 * powerW) / 73.1);
	const speed = current / (n * area * E_CHARGE);
	return { current, skin, area, speed, shift: speed / w };
}

// ---------- Two-level superposition in a box ----------

/** ⟨1|x|2⟩ of a box of width 1: -16 / (9π²). */
export const X12 = -16 / (9 * Math.PI * Math.PI);

/** Probability density at x in [0, 1] with weight w2 on the upper level. */
export function boxDensity(x: number, w2: number, phase: number): number {
	const a = Math.SQRT2 * Math.sin(Math.PI * x);
	const b = Math.SQRT2 * Math.sin(2 * Math.PI * x);
	return (
		(1 - w2) * a * a +
		w2 * b * b +
		2 * Math.sqrt(w2 * (1 - w2)) * a * b * Math.cos(phase)
	);
}

export function boxMean(w2: number, phase: number): number {
	return 0.5 + 2 * Math.sqrt(w2 * (1 - w2)) * X12 * Math.cos(phase);
}

// ---------- Laser rate equations ----------

/** Illustrative small single-mode laser diode; not the high-power part used in lidars. */
export const LASER = {
	volume: 1e-16, // m^3
	nTransparent: 1e24, // m^-3
	g0: 2.08e-12, // m^3/s, group velocity times differential gain
	tauN: 1e-9, // s
	tauP: 2e-12, // s
	confinement: 0.3,
	compression: 1e-23, // m^3
	beta: 1e-5,
	wavelength: 905e-9,
};

export const laserThresholdDensity =
	LASER.nTransparent + 1 / (LASER.confinement * LASER.g0 * LASER.tauP);
export const laserThresholdCurrent =
	(E_CHARGE * LASER.volume * laserThresholdDensity) / LASER.tauN;

export interface LaserTrace {
	t: number[];
	/** Carrier density over threshold density. */
	n: number[];
	/** Light power in watts. */
	p: number[];
}

/** Integrate the rate equations (RK4) for a current pulse of `drive` × threshold. */
export function laserPulse(
	drive: number,
	pulseNs: number,
	totalNs: number,
	keep = 600,
): LaserTrace {
	const L = LASER;
	const dt = 2.5e-13;
	const steps = Math.round((totalNs * 1e-9) / dt);
	const every = Math.max(1, Math.floor(steps / keep));
	const toPower =
		((H_PLANCK * C_LIGHT) / L.wavelength) *
		(L.volume / (L.confinement * L.tauP));
	const on = 0.5e-9;
	const f = (time: number, n: number, s: number): [number, number] => {
		const i =
			time >= on && time < on + pulseNs * 1e-9
				? drive * laserThresholdCurrent
				: 0;
		const g = (L.g0 * (n - L.nTransparent)) / (1 + L.compression * s);
		return [
			i / (E_CHARGE * L.volume) - n / L.tauN - g * s,
			L.confinement * g * s -
				s / L.tauP +
				(L.confinement * L.beta * n) / L.tauN,
		];
	};
	let n = 0;
	let s = 0;
	const out: LaserTrace = { t: [], n: [], p: [] };
	for (let k = 0; k <= steps; k++) {
		const time = k * dt;
		if (k % every === 0) {
			out.t.push(time * 1e9);
			out.n.push(n / laserThresholdDensity);
			out.p.push(s * toPower);
		}
		const [a1, b1] = f(time, n, s);
		const [a2, b2] = f(time + dt / 2, n + (dt / 2) * a1, s + (dt / 2) * b1);
		const [a3, b3] = f(time + dt / 2, n + (dt / 2) * a2, s + (dt / 2) * b2);
		const [a4, b4] = f(time + dt, n + dt * a3, s + dt * b3);
		n += (dt / 6) * (a1 + 2 * a2 + 2 * a3 + a4);
		s = Math.max(0, s + (dt / 6) * (b1 + 2 * b2 + 2 * b3 + b4));
	}
	return out;
}

/** Ideal steady light power above threshold: one photon per extra electron. */
export function laserSteadyPower(drive: number): number {
	const photonVolts = (H_PLANCK * C_LIGHT) / LASER.wavelength / E_CHARGE;
	return photonVolts * laserThresholdCurrent * Math.max(0, drive - 1);
}

// ---------- QAM ----------

export interface QamPoint {
	i: number;
	q: number;
	bits: string;
}

/** Square M-QAM with Gray-coded axes, scaled to average power 1. First half of the bits is I. */
export function qam(M: number): QamPoint[] {
	const side = Math.round(Math.sqrt(M));
	const half = Math.log2(side);
	if (side * side !== M || !Number.isInteger(half))
		throw new Error(`qam: ${M} is not a square power of two`);
	const scale = Math.sqrt((2 * (M - 1)) / 3);
	const gray = (k: number) => (k ^ (k >> 1)).toString(2).padStart(half, "0");
	const pts: QamPoint[] = [];
	for (let a = 0; a < side; a++)
		for (let b = 0; b < side; b++)
			pts.push({
				i: (2 * a - side + 1) / scale,
				q: (2 * b - side + 1) / scale,
				bits: gray(a) + gray(b),
			});
	return pts;
}

export function nearest(pts: readonly QamPoint[], i: number, q: number) {
	let best = 0;
	let d = Number.POSITIVE_INFINITY;
	pts.forEach((p, k) => {
		const e = (p.i - i) ** 2 + (p.q - q) ** 2;
		if (e < d) {
			d = e;
			best = k;
		}
	});
	return best;
}

/** Complementary error function (Numerical Recipes, relative error below 1.2e-7). */
export function erfc(x: number): number {
	const z = Math.abs(x);
	const t = 1 / (1 + 0.5 * z);
	const c = [
		-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807,
		-1.13520398, 1.48851587, -0.82215223, 0.17087277,
	];
	const poly = c.reduceRight((acc, v) => acc * t + v, 0);
	const r = t * Math.exp(-z * z + poly);
	return x >= 0 ? r : 2 - r;
}

/** Symbol error rate of square M-QAM in Gaussian noise at average SNR (a ratio, not dB). */
export function qamErrorRate(M: number, snr: number): number {
	const q = 0.5 * erfc(Math.sqrt((3 * snr) / (M - 1)) / Math.SQRT2);
	const p = 2 * (1 - 1 / Math.sqrt(M)) * q;
	return 1 - (1 - p) ** 2;
}

/** Send `count` random symbols through noise; returns received points and the error count. */
export function qamSend(M: number, snrDb: number, count: number, seed: number) {
	const pts = qam(M);
	const u = rng(seed);
	const sd = Math.sqrt(1 / (2 * 10 ** (snrDb / 10)));
	const rx: { i: number; q: number; ok: boolean }[] = [];
	for (let k = 0; k < count; k++) {
		const s = Math.floor(u() * M);
		const i = pts[s].i + sd * normal(u);
		const q = pts[s].q + sd * normal(u);
		rx.push({ i, q, ok: nearest(pts, i, q) === s });
	}
	return { rx, errors: rx.filter((r) => !r.ok).length };
}

// ---------- OFDM ----------

export interface Complex {
	re: number;
	im: number;
}

export const QPSK: { bits: string; re: number; im: number }[] = [
	{ bits: "00", re: Math.SQRT1_2, im: Math.SQRT1_2 },
	{ bits: "01", re: Math.SQRT1_2, im: -Math.SQRT1_2 },
	{ bits: "11", re: -Math.SQRT1_2, im: -Math.SQRT1_2 },
	{ bits: "10", re: -Math.SQRT1_2, im: Math.SQRT1_2 },
];

/** Sum over subcarriers k (tone k + 1) of X_k e^{2πi (k + 1) t}, t in symbol lengths. */
export function ofdmAt(X: readonly Complex[], t: number): Complex {
	let re = 0;
	let im = 0;
	X.forEach((x, k) => {
		const a = 2 * Math.PI * (k + 1) * t;
		re += x.re * Math.cos(a) - x.im * Math.sin(a);
		im += x.re * Math.sin(a) + x.im * Math.cos(a);
	});
	return { re, im };
}

/** What the receiver's DFT returns per tone when its oscillator is off by `eps` spacings. */
export function ofdmReceive(X: readonly Complex[], eps = 0, N = 256) {
	return X.map((_, k) => {
		let re = 0;
		let im = 0;
		for (let n = 0; n < N; n++) {
			const s = ofdmAt(X, n / N);
			const a = (-2 * Math.PI * (k + 1 - eps) * n) / N;
			re += s.re * Math.cos(a) - s.im * Math.sin(a);
			im += s.re * Math.sin(a) + s.im * Math.cos(a);
		}
		return { re: re / N, im: im / N };
	});
}

// ---------- Pulsed lidar ----------

export const PULSE = {
	photons: 1.7085e12, // 375 nJ at 905 nm
	lensRadius: 0.0125,
	optics: 0.5,
	quantum: 0.6,
};

/** Photons counted from one echo of a matte target that fills the beam. */
export function echoCounts(rangeM: number, reflectivity: number): number {
	const lens = Math.PI * PULSE.lensRadius ** 2;
	return (
		(PULSE.photons * PULSE.optics * PULSE.quantum * reflectivity * lens) /
		(Math.PI * rangeM ** 2)
	);
}

export const rangeToNs = (r: number) => (2 * r * 1e9) / C_LIGHT;
export const nsToRange = (ns: number) => (ns * 1e-9 * C_LIGHT) / 2;

/** Poisson counts per bin of an echo (Gaussian pulse, FWHM `width` ns) on a flat background. */
export function echoTrace(
	centreNs: number,
	signal: number,
	width: number,
	background: number,
	t0: number,
	bins: number,
	dt: number,
	u: () => number,
): number[] {
	const sd = width / 2.3548;
	return Array.from({ length: bins }, (_, k) => {
		const t = t0 + (k + 0.5) * dt;
		const g =
			(Math.exp(-0.5 * ((t - centreNs) / sd) ** 2) * dt) /
			(sd * Math.sqrt(2 * Math.PI));
		return poisson(signal * g + background * dt, u);
	});
}

/** Arrival time from the peak of the correlation with the known pulse shape. */
export function matchedFilter(
	y: readonly number[],
	width: number,
	t0: number,
	dt: number,
): number {
	const sd = width / 2.3548;
	const half = Math.ceil((3.5 * sd) / dt);
	const kernel = Array.from({ length: 2 * half + 1 }, (_, j) =>
		Math.exp(-0.5 * (((j - half) * dt) / sd) ** 2),
	);
	const corr = (k: number) =>
		kernel.reduce((s, g, j) => s + g * (y[k + j - half] ?? 0), 0);
	let best = half;
	let top = Number.NEGATIVE_INFINITY;
	for (let k = half; k < y.length - half; k++) {
		const c = corr(k);
		if (c > top) {
			top = c;
			best = k;
		}
	}
	// Parabola through the peak and its neighbours gives a position between bins.
	const a = corr(best - 1);
	const b = corr(best + 1);
	const den = a - 2 * top + b;
	const frac = den ? Math.max(-0.5, Math.min(0.5, (a - b) / (2 * den))) : 0;
	return t0 + (best + 0.5 + frac) * dt;
}

// ---------- FMCW lidar ----------

export interface Fmcw {
	bandwidth: number;
	ramp: number;
	wavelength: number;
}

/** Beat frequencies (Hz) on the up and down ramps; `v` > 0 means the target approaches. */
export function fmcwBeats(p: Fmcw, range: number, v: number) {
	const fr = ((p.bandwidth / p.ramp) * 2 * range) / C_LIGHT;
	const fd = (2 * v) / p.wavelength;
	return { fr, fd, up: fr - fd, down: fr + fd };
}

export function fmcwSolve(p: Fmcw, up: number, down: number) {
	return {
		range: (((up + down) / 2) * C_LIGHT * p.ramp) / (2 * p.bandwidth),
		v: (((down - up) / 2) * p.wavelength) / 2,
	};
}
