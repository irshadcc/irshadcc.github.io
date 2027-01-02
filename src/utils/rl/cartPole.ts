// The cart-pole task (Barto, Sutton and Anderson, 1983) with the constants of Gymnasium's CartPole,
// and episodes played by a small recorded policy network, with its critic's forecast at each step.
import type { NetWeights, Stage } from "./deepRlData";
import { rng } from "./gridWorld";

/** Cart position (m), its speed, pole angle (rad, positive to the right), its angular speed. */
export type State = [number, number, number, number];

export const LIMIT = 200;
export const X_MAX = 2.4;
export const ANGLE_MAX = (12 * Math.PI) / 180;
const DT = 0.02;
const GRAVITY = 9.8;
const POLE_MASS = 0.1;
const TOTAL_MASS = 1.1;
const HALF_LENGTH = 0.5;
const FORCE = 10;

/** One Euler step of 0.02 s with the cart pushed right (true) or left. */
export function stepCart([x, v, a, w]: State, right: boolean): State {
	const c = Math.cos(a);
	const s = Math.sin(a);
	const t =
		((right ? FORCE : -FORCE) + POLE_MASS * HALF_LENGTH * w * w * s) /
		TOTAL_MASS;
	const wa =
		(GRAVITY * s - c * t) /
		(HALF_LENGTH * (4 / 3 - (POLE_MASS * c * c) / TOTAL_MASS));
	const va = t - (POLE_MASS * HALF_LENGTH * wa * c) / TOTAL_MASS;
	return [x + DT * v, v + DT * va, a + DT * w, w + DT * wa];
}

export const fallen = (s: State) =>
	Math.abs(s[0]) > X_MAX || Math.abs(s[2]) > ANGLE_MAX;

/** Output of a 4-32-1 tanh network; the angle is fed in five times larger, as in training. */
export function netOut([w1, b1, w2, b2]: NetWeights, s: State): number {
	const input = [s[0], s[1], 5 * s[2], s[3]];
	let out = b2[0];
	for (let j = 0; j < b1.length; j++) {
		let h = b1[j];
		for (let i = 0; i < 4; i++) h += input[i] * w1[i * b1.length + j];
		out += Math.tanh(h) * w2[j];
	}
	return out;
}

/** Probability of pushing right. */
export const pushRight = (st: Stage, s: State) =>
	1 / (1 + Math.exp(-netOut(st.policy, s)));

/** The critic's forecast of the steps still to come (the network predicts tenths). */
export const forecast = (st: Stage, s: State) => 10 * netOut(st.critic, s);

export interface Moment {
	s: State;
	/** P(push right) here. */
	p: number;
	right: boolean;
	/** The critic's forecast. */
	v: number;
}

export interface Episode {
	moments: Moment[];
	/** State after the last push. */
	end: State;
	/** True if the pole fell or the cart left the track before the limit. */
	fell: boolean;
}

/**
 * Play one episode. `knocks` maps a step to an extra angular speed (rad/s) given to the pole just
 * before that step. The same seed gives the same start and the same luck, so a knock changes
 * nothing before it.
 */
export function playEpisode(
	st: Stage,
	seed: number,
	knocks: Map<number, number> = new Map(),
): Episode {
	const rand = rng(seed);
	let s = [0, 0, 0, 0].map(() => (rand() - 0.5) * 0.1) as State;
	const moments: Moment[] = [];
	while (moments.length < LIMIT) {
		const knock = knocks.get(moments.length);
		if (knock) s = [s[0], s[1], s[2], s[3] + knock];
		const p = pushRight(st, s);
		const right = rand() < p;
		moments.push({ s, p, right, v: forecast(st, s) });
		s = stepCart(s, right);
		if (fallen(s)) return { moments, end: s, fell: true };
	}
	return { moments, end: s, fell: false };
}
