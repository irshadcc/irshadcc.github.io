// Per-token policy objectives of PPO-style LLM training as functions of the probability ratio
// r = π_θ / π_old, for one token with advantage A. Mirrors verl's compute_policy_loss_vanilla
// (asymmetric clip ε_low / ε_high, dual-clip bound c for A < 0) and compute_policy_loss_cispo
// (clipped ratio as a stop-gradient weight on log π). Gradients are with respect to log π of the
// token, i.e. the coefficient in front of ∇θ log π_θ.

export interface ClipParams {
	epsLow: number;
	epsHigh: number;
	/** Dual-clip bound c > 1, applied when A < 0; null to disable. */
	dualC: number | null;
}

const clamp = (x: number, lo: number, hi: number) =>
	Math.max(lo, Math.min(hi, x));

/** PPO objective (to maximise) for one token: min(rA, clip(r)A), with dual clip for A < 0. */
export function ppoObjective(r: number, A: number, p: ClipParams): number {
	const unclipped = r * A;
	const clipped = clamp(r, 1 - p.epsLow, 1 + p.epsHigh) * A;
	let j = Math.min(unclipped, clipped);
	if (A < 0 && p.dualC !== null) j = Math.max(j, p.dualC * A);
	return j;
}

export type ClipState =
	| "active"
	| "clipped-high"
	| "clipped-low"
	| "dual-clipped";

/** Which branch of the PPO objective is active (verl's pg_clipfrac / pg_clipfrac_lower). */
export function ppoState(r: number, A: number, p: ClipParams): ClipState {
	if (A < 0 && p.dualC !== null && r > p.dualC) return "dual-clipped";
	if (A > 0 && r > 1 + p.epsHigh) return "clipped-high";
	if (A < 0 && r < 1 - p.epsLow) return "clipped-low";
	return "active";
}

/** d objective / d log π: r·A on the active branch, 0 where a clip is active. */
export function ppoGrad(r: number, A: number, p: ClipParams): number {
	return ppoState(r, A, p) === "active" ? r * A : 0;
}

/** CISPO never zeroes a token: the weight is sg(clip(r, 1 − ε_low, 1 + ε_high)) · A. */
export function cispoGrad(r: number, A: number, p: ClipParams): number {
	return clamp(r, 1 - p.epsLow, 1 + p.epsHigh) * A;
}

/** Plain importance-weighted policy gradient: objective rA, gradient rA. */
export function isGrad(r: number, A: number): number {
	return r * A;
}

export function stateText(s: ClipState): string {
	switch (s) {
		case "active":
			return "inside the trust region: the token gets the full gradient r·A";
		case "clipped-high":
			return "A > 0 and r above 1 + ε_high: already made more likely enough, gradient 0";
		case "clipped-low":
			return "A < 0 and r below 1 − ε_low: already made less likely enough, gradient 0";
		case "dual-clipped":
			return "A < 0 but r above c: the loss is capped at −c·A and the gradient is 0";
	}
}
