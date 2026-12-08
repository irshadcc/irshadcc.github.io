// Expected scores of a probability forecast for a binary event, for ProperScoring.astro.
// The event happens with true probability p and the forecaster reports q. A scoring rule S(q, y)
// rewards the report once the outcome y ∈ {0, 1} is seen; its expected value under the truth is
//   E_p[S(q, Y)] = p S(q, 1) + (1 − p) S(q, 0).
// A rule is proper when this is maximised at q = p (honesty pays). Higher is better for all
// three rules here:
//   log:    S(q, 1) = ln q,          S(q, 0) = ln(1 − q)           (strictly proper)
//   brier:  S(q, 1) = −(1 − q)²,     S(q, 0) = −q²                 (strictly proper)
//   linear: S(q, 1) = q,             S(q, 0) = 1 − q               (improper)

export type Rule = "log" | "brier" | "linear";

export const RULES: Rule[] = ["log", "brier", "linear"];

export const RULE_NAMES: Record<Rule, string> = {
	log: "log score",
	brier: "Brier score (negated)",
	linear: "linear score",
};

/** Expected score of reporting q when the truth is p. */
export function expectedScore(rule: Rule, p: number, q: number): number {
	switch (rule) {
		case "log": {
			const a = p > 0 ? p * Math.log(q) : 0;
			const b = p < 1 ? (1 - p) * Math.log(1 - q) : 0;
			return a + b;
		}
		case "brier":
			return -(p * (1 - q) ** 2 + (1 - p) * q * q);
		case "linear":
			return p * q + (1 - p) * (1 - q);
	}
}

/** The report that maximises the expected score (ties broken towards p). */
export function bestReport(rule: Rule, p: number): number {
	if (rule === "linear") {
		if (p > 0.5) return 1;
		if (p < 0.5) return 0;
		return 0.5;
	}
	return p;
}

/**
 * How much expected score a report q loses against the best report:
 * KL(p ‖ q) for the log score, (p − q)² for the Brier score.
 */
export function regret(rule: Rule, p: number, q: number): number {
	return (
		expectedScore(rule, p, bestReport(rule, p)) - expectedScore(rule, p, q)
	);
}
