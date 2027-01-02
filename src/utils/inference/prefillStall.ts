// What one long prompt does to the requests already decoding, for PrefillStall.astro: a best-case
// (roofline) model of a serving engine with a token budget per step.
//
// Every step runs all the decoding requests (one token each) plus as much of the new prompt as the
// budget leaves room for. A step takes max(FLOPs / C, bytes / beta). FLOPs: 2 per weight per
// token, plus 4 * width * layers per token and attended token for attention. The output head runs
// only for tokens that are sampled from. Bytes: all weights once, plus every cached key and value
// that is attended to. Kernel efficiency, activations and host overhead are left out, so real
// steps are longer.

/** Llama 3 8B in bf16 on one H100 SXM, with the constants of the transformer-roofline post. */
export const LLAMA3_8B_H100 = {
	width: 4096,
	layers: 32,
	/** Weights in the matrices, without the embedding table. */
	weights:
		32 * (2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 14336) + 4096 * 128256,
	head: 4096 * 128256,
	bytesPerWeight: 2,
	/** KV-cache bytes per token over all layers. */
	kappa: 131072,
	flops: 989e12,
	bandwidth: 3.35e12,
};

export interface StallConfig {
	/** Requests already decoding, and the tokens each has cached when the prompt arrives. */
	decoding: number;
	context: number;
	prompt: number;
	/** Tokens per step, decodes included; Infinity runs the prompt in one go. */
	budget: number;
	/** Simulated time in ms after the prompt's arrival. */
	until: number;
}

export interface StallStep {
	start: number;
	end: number;
	/** Prompt tokens in this step. */
	chunk: number;
	bound: "compute" | "memory";
}

export interface StallResult {
	steps: StallStep[];
	/** Number of steps the prompt took. */
	prefillSteps: number;
	/** Arrival to the end of the step that computes the last prompt token, in ms. */
	ttft: number;
	/** Longest gap between two tokens of a running request while the prompt is computed, in ms. */
	worstGap: number;
}

/** Duration in ms of one step, with `done` prompt tokens cached before its chunk. */
export function stepTime(
	decoding: number,
	context: number,
	done: number,
	chunk: number,
	samplesPrompt: boolean,
	m = LLAMA3_8B_H100,
): { ms: number; compute: number; memory: number } {
	const attend = 4 * m.width * m.layers;
	const heads = decoding + (samplesPrompt ? 1 : 0);
	// Prompt token i of the chunk attends to done + i tokens (i = 1 ... chunk).
	const pairs = decoding * context + chunk * done + (chunk * (chunk + 1)) / 2;
	const flops =
		2 * (m.weights - m.head) * (decoding + chunk) +
		2 * m.head * heads +
		attend * pairs;
	const bytes =
		m.weights * m.bytesPerWeight + m.kappa * (decoding * context + done);
	const compute = (1e3 * flops) / m.flops;
	const memory = (1e3 * bytes) / m.bandwidth;
	return { ms: Math.max(compute, memory), compute, memory };
}

export function simulateStall(cfg: StallConfig): StallResult {
	const { decoding, prompt, budget, until } = cfg;
	if (budget <= decoding)
		throw new Error("budget must leave room for a prompt token");
	const steps: StallStep[] = [];
	let t = 0;
	let done = 0;
	let ttft = 0;
	let prefillSteps = 0;
	for (let i = 0; t < until || done < prompt; i++) {
		const chunk = Math.min(prompt - done, budget - decoding);
		const s = stepTime(
			decoding,
			cfg.context + i,
			done,
			chunk,
			chunk > 0 && done + chunk === prompt,
		);
		steps.push({
			start: t,
			end: t + s.ms,
			chunk,
			bound: s.compute > s.memory ? "compute" : "memory",
		});
		t += s.ms;
		if (chunk > 0) {
			done += chunk;
			prefillSteps++;
			if (done === prompt) ttft = t;
		}
	}
	return {
		steps,
		prefillSteps,
		ttft,
		worstGap: Math.max(
			...steps.slice(0, prefillSteps).map((s) => s.end - s.start),
		),
	};
}
