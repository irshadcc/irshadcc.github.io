// Logic of the Ch. 12 figures (transformers): attention of one query over a few keys, sinusoidal
// positional encodings, and the sampling rules of a language model. No DOM, so it can be tested.

/** Softmax of a list of scores. */
export function softmax(scores: number[]): number[] {
	const top = Math.max(...scores);
	const e = scores.map((s) => Math.exp(s - top));
	const sum = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / sum);
}

/** Scaled dot-product attention of one query: the weights and the weighted average of the values. */
export function attend(q: number[], keys: number[][], values: number[][]) {
	const scores = keys.map(
		(k) => k.reduce((s, v, i) => s + v * q[i], 0) / Math.sqrt(q.length),
	);
	const weights = softmax(scores);
	const out = values[0].map((_, j) =>
		values.reduce((s, v, i) => s + weights[i] * v[j], 0),
	);
	return { scores, weights, out };
}

/** Sinusoidal encoding: one row per position; sin and cos of each frequency side by side. */
export function positions(n: number, d: number, base = 10000): number[][] {
	return Array.from({ length: n }, (_, p) =>
		Array.from({ length: d }, (_, j) => {
			const angle = p * base ** (-(j - (j % 2)) / d);
			return j % 2 ? Math.cos(angle) : Math.sin(angle);
		}),
	);
}

export interface SamplingRule {
	temperature: number;
	/** Keep the k most likely symbols. */
	topK: number;
	/** Of those, keep the smallest set whose probability reaches topP. */
	topP: number;
}

/** Probabilities after temperature, top-k and top-p, in the order of the logits; 0 if dropped. */
export function samplingRule(logits: number[], rule: SamplingRule): number[] {
	const p = softmax(logits.map((l) => l / rule.temperature));
	const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
	const top = order.slice(0, Math.max(1, rule.topK));
	const mass = top.reduce((s, i) => s + p[i], 0);
	const kept = new Set<number>();
	let sum = 0;
	for (const i of top) {
		kept.add(i);
		sum += p[i] / mass;
		if (sum >= rule.topP - 1e-12) break;
	}
	const total = [...kept].reduce((s, i) => s + p[i], 0);
	return p.map((v, i) => (kept.has(i) ? v / total : 0));
}

/** Entropy in bits. */
export const entropy = (p: number[]) =>
	p.reduce((s, v) => (v > 0 ? s - v * Math.log2(v) : s), 0);
