// Logic of TrmMask.astro: which tokens and sequences of a batch take part in the gradient under
// token masking and under Trust Region Masking (TRM, Li et al., arXiv 2512.23075).
//
// Inputs are per-token log importance ratios log ρ_t = log π_θ(y_t | c_t) − log π_roll(y_t | c_t).
// Per-token divergence estimators (all ≥ 0, all 0 at ρ = 1):
//   k2(ρ) = ½ (log ρ)²        symmetric in log ρ: flags ρ ≫ 1 and ρ ≪ 1 alike (max criterion)
//   k3(ρ) = ρ − 1 − log ρ     unbiased for KL(π_roll ‖ π_θ) under π_roll (average criterion)
// Modes:
//   token     drop single tokens with k2 > δ_max, keep the rest of the sequence
//   max       drop the whole sequence if max_t k2 > δ_max          (TRM-Max)
//   avg       drop the whole sequence if mean_t k3 > δ_avg         (TRM-Avg)
//   both      drop the whole sequence if either test fails         (TRM combined)
// The gradient is divided by the batch size N in every mode, so a dropped sequence contributes 0
// rather than raising the weight of the accepted ones.

export type MaskMode = "token" | "max" | "avg" | "both";

export const k2 = (logRho: number): number => 0.5 * logRho * logRho;
export const k3 = (logRho: number): number => Math.exp(logRho) - 1 - logRho;

export interface SeqVerdict {
	maxK2: number;
	avgK3: number;
	passMax: boolean;
	passAvg: boolean;
	/** Whole sequence kept (always true in token mode). */
	accepted: boolean;
	/** Per token: does it enter the gradient? */
	keep: boolean[];
}

export function judge(
	logRho: number[],
	mode: MaskMode,
	dMax: number,
	dAvg: number,
): SeqVerdict {
	const k2s = logRho.map(k2);
	const maxK2 = Math.max(...k2s);
	const avgK3 = logRho.reduce((s, x) => s + k3(x), 0) / logRho.length;
	const passMax = maxK2 <= dMax;
	const passAvg = avgK3 <= dAvg;
	const accepted =
		mode === "token"
			? true
			: mode === "max"
				? passMax
				: mode === "avg"
					? passAvg
					: passMax && passAvg;
	const keep = k2s.map((v) => (mode === "token" ? v <= dMax : accepted));
	return { maxK2, avgK3, passMax, passAvg, accepted, keep };
}

export interface BatchSummary {
	verdicts: SeqVerdict[];
	acceptedSeqs: number;
	keptTokens: number;
	totalTokens: number;
	/** Largest per-token divergence (k2) among sequences that still contribute any token. */
	worstKeptSeqMaxK2: number;
}

export function summarise(
	batch: number[][],
	mode: MaskMode,
	dMax: number,
	dAvg: number,
): BatchSummary {
	const verdicts = batch.map((s) => judge(s, mode, dMax, dAvg));
	let keptTokens = 0;
	let worst = 0;
	for (const v of verdicts) {
		const kept = v.keep.filter(Boolean).length;
		keptTokens += kept;
		// The trust-region bound needs the divergence at every context of a contributing sequence,
		// including the tokens a token mask removed.
		if (kept > 0) worst = Math.max(worst, v.maxK2);
	}
	return {
		verdicts,
		acceptedSeqs: verdicts.filter((v) => v.accepted && v.keep.some(Boolean))
			.length,
		keptTokens,
		totalTokens: batch.reduce((s, x) => s + x.length, 0),
		worstKeptSeqMaxK2: worst,
	};
}
