// Seeded test surfaces. lossLandscape() makes something that looks like the loss-landscape
// pictures of Li et al. (2018): a wide basin with a sharp minimum, ridges and sub-basins,
// and fractal noise for the rough texture. It is illustrative, not a real network's loss.

import type { SurfaceFn } from "./heightfield";

/** Small seeded PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/** Smooth 2D value noise with a seeded lattice, in about [-1, 1]. */
export function valueNoise(seed: number): (x: number, y: number) => number {
	const hash = (i: number, j: number) => {
		let h =
			(Math.imul(i, 374761393) +
				Math.imul(j, 668265263) +
				Math.imul(seed, 982451653)) |
			0;
		h = Math.imul(h ^ (h >>> 13), 1274126177);
		h ^= h >>> 16;
		return ((h >>> 0) / 4294967296) * 2 - 1;
	};
	const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
	return (x, y) => {
		const i = Math.floor(x);
		const j = Math.floor(y);
		const u = fade(x - i);
		const v = fade(y - j);
		const a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * u;
		const b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * u;
		return a + (b - a) * v;
	};
}

/** Fractal Brownian motion: `octaves` layers of value noise, each at twice the frequency. */
export function fbm(
	seed: number,
	octaves = 5,
): (x: number, y: number) => number {
	const layers = Array.from({ length: octaves }, (_, k) =>
		valueNoise(seed + k * 101),
	);
	return (x, y) => {
		let s = 0;
		let amp = 0.5;
		let f = 1;
		for (const n of layers) {
			s += amp * n(x * f, y * f);
			amp *= 0.5;
			f *= 2;
		}
		return s;
	};
}

export interface LossLandscapeOptions {
	seed?: number;
	/** Number of random bumps and dips. */
	features?: number;
	/** Weight of the fractal noise. */
	roughness?: number;
}

/** A loss-landscape-like f(x, y) on [-1, 1]², lowest near the middle. */
export function lossLandscape(opts: LossLandscapeOptions = {}): SurfaceFn {
	const { seed = 7, features = 12, roughness = 0.16 } = opts;
	const rand = mulberry32(seed);
	const bumps = Array.from({ length: features }, () => ({
		cx: rand() * 1.8 - 0.9,
		cy: rand() * 1.8 - 0.9,
		s: 0.12 + rand() * 0.25,
		a: (rand() < 0.7 ? 1 : -0.6) * (0.25 + rand() * 0.45),
	}));
	const ridgeAngle = rand() * Math.PI;
	const rc = Math.cos(ridgeAngle);
	const rs = Math.sin(ridgeAngle);
	const noise = fbm(seed * 13 + 1, 6);
	const warp = fbm(seed * 31 + 5, 3);
	return (x, y) => {
		// Domain warp makes the ridges wander instead of looking like round bumps.
		const wx = x + 0.15 * warp(x * 2 + 3.1, y * 2);
		const wy = y + 0.15 * warp(x * 2, y * 2 - 1.7);
		const r2 = wx * wx + wy * wy;
		// Wide basin that flattens out (log-like), with a sharp well at the centre.
		let z = 0.9 * Math.log1p(2.5 * r2) - 0.35 * Math.exp(-r2 / 0.03);
		for (const b of bumps) {
			const dx = wx - b.cx;
			const dy = wy - b.cy;
			z += b.a * Math.exp(-(dx * dx + dy * dy) / (2 * b.s * b.s));
		}
		// One long ridge across the basin.
		const d = wx * rs - wy * rc - 0.45;
		z += 0.35 * Math.exp(-(d * d) / 0.01) * Math.min(1, r2 * 4);
		return z + roughness * noise(x * 4, y * 4) * (0.5 + r2);
	};
}
