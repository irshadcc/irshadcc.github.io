// Two slot machines with fixed payouts and a policy with one number θ: machine A is chosen with
// probability p = σ(θ). One play gives the REINFORCE estimate (R − b) d/dθ ln π(choice) of the slope
// dJ/dθ of the average payout J. Used by PolicyGradientLab and the worked example of the deep
// reinforcement learning post.
import { rng } from "./gridWorld";

export const sigmoid = (t: number) => 1 / (1 + Math.exp(-t));
export const logit = (p: number) => Math.log(p / (1 - p));

/** Payouts of A and B. */
export type Payouts = [number, number];

/** Average payout J = p R_A + (1 − p) R_B. */
export const averagePayout = (p: number, pay: Payouts) =>
	p * pay[0] + (1 - p) * pay[1];

/** True slope dJ/dθ = p (1 − p) (R_A − R_B). */
export const trueSlope = (p: number, pay: Payouts) =>
	p * (1 - p) * (pay[0] - pay[1]);

/** Estimate after choosing A (d/dθ ln p = 1 − p) or B (d/dθ ln(1 − p) = −p). */
export const estimate = (p: number, pay: Payouts, b: number, a: 0 | 1) =>
	(pay[a] - b) * (a === 0 ? 1 - p : -p);

/** Mean and standard deviation of the estimate over the random choice. */
export function estimateStats(p: number, pay: Payouts, b: number) {
	const a = estimate(p, pay, b, 0);
	const c = estimate(p, pay, b, 1);
	return {
		mean: p * a + (1 - p) * c,
		sd: Math.sqrt(p * (1 - p)) * Math.abs(a - c),
	};
}

/** The baseline with the smallest variance: the average payout with the probabilities swapped. */
export const bestBaseline = (p: number, pay: Payouts) =>
	(1 - p) * pay[0] + p * pay[1];

export interface LearnerOptions {
	p: number;
	pay: Payouts;
	b: number;
	rate: number;
	steps: number;
	count: number;
	seed: number;
}

/** P(A) after 0, 1, ..., steps updates for independent learners, one play per update. */
export function learners(o: LearnerOptions): number[][] {
	const rand = rng(o.seed);
	return Array.from({ length: o.count }, () => {
		let t = logit(o.p);
		const track = [o.p];
		for (let i = 0; i < o.steps; i++) {
			const p = sigmoid(t);
			t += o.rate * estimate(p, o.pay, o.b, rand() < p ? 0 : 1);
			track.push(sigmoid(t));
		}
		return track;
	});
}
