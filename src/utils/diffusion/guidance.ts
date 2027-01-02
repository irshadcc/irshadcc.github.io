// Guided sampling on exactly solvable 2-D data with two classes. The wanted class has two blobs:
// one on its own, one that overlaps the other class. The sampler is DDIM with the guided score
// lambda * grad log q(x_t | c) + (1 - lambda) * grad log q(x_t) (Bishop & Bishop, eq. 20.60), with
// both scores in closed form. Used by GuidanceLab.astro.
import {
	type Denoised,
	type Mixture,
	denoise,
	mulberry32,
	normalGenerator,
	reverseStep,
	schedules,
	timesteps,
} from "./diffusion";

export const wanted: Mixture = [
	{ w: 0.5, mu: [1.1, 0.8], s: 0.28 },
	{ w: 0.5, mu: [-0.5, -0.2], s: 0.28 },
];
export const other: Mixture = [
	{ w: 0.5, mu: [-1.0, -0.6], s: 0.35 },
	{ w: 0.5, mu: [-0.9, 0.7], s: 0.35 },
];
/** All data: both classes equally likely. */
export const everything: Mixture = [...wanted, ...other].map((c) => ({
	...c,
	w: c.w / 2,
}));

/** p(c | x_t) of the exact classifier for noisy points. */
export function classProb(ab: number, x: number[]): number {
	const { resp } = denoise(everything, ab, x);
	return resp[0] + resp[1];
}

/** lambda * conditional + (1 - lambda) * unconditional, for the score and everything linear in it. */
export function guided(ab: number, x: number[], lambda: number): Denoised {
	const c = denoise(wanted, ab, x);
	const u = denoise(everything, ab, x);
	const mix = (a: number[], b: number[]) =>
		a.map((v, i) => lambda * v + (1 - lambda) * b[i]);
	return {
		x0: mix(c.x0, u.x0),
		eps: mix(c.eps, u.eps),
		score: mix(c.score, u.score),
		resp: c.resp,
	};
}

/** n deterministic DDIM samples; the same seed gives the same starting noise for every lambda. */
export function guidedSamples(
	lambda: number,
	n: number,
	steps = 100,
	seed = 5,
): number[][] {
	const sched = schedules.linear;
	const randn = normalGenerator(mulberry32(seed));
	const ts = timesteps(sched.T, steps);
	return Array.from({ length: n }, () => {
		let x = [randn(), randn()];
		for (let i = 0; i + 1 < ts.length; i++) {
			const ab = sched.alphaBar[ts[i]];
			x = reverseStep(
				x,
				guided(ab, x, lambda),
				ab,
				sched.alphaBar[ts[i + 1]],
				0,
				randn,
			);
		}
		return x;
	});
}

export interface GuidanceStats {
	/** Mean of p(c | x) over the samples. */
	match: number;
	/** Share of samples nearer to the overlapping blob than to the other one. */
	overlap: number;
	/** Root mean square distance of the samples from their mean. */
	spread: number;
}

export function guidanceStats(pts: number[][]): GuidanceStats {
	const n = pts.length;
	const mean = [0, 1].map((i) => pts.reduce((a, p) => a + p[i], 0) / n);
	const d = (p: number[], m: number[]) => Math.hypot(p[0] - m[0], p[1] - m[1]);
	return {
		match: pts.reduce((a, p) => a + classProb(1, p), 0) / n,
		overlap:
			pts.filter((p) => d(p, wanted[1].mu) < d(p, wanted[0].mu)).length / n,
		spread: Math.sqrt(pts.reduce((a, p) => a + d(p, mean) ** 2, 0) / n),
	};
}
