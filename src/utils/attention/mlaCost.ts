// What one attention layer reads and computes per cached token when multi-head latent attention
// (MLA) decodes in three ways: with full keys and values stored, with keys and values rebuilt from
// the latent at every step, and with the up-projections absorbed into the query and output sides.
// Used by the figures of the GQA / MLA post; the counts were checked with PyTorch's FLOP counter.
// One multiply and one add are two FLOPs. The softmax is left out.

export interface MlaShape {
	layers: number;
	heads: number;
	dHead: number;
	dLatent: number;
	dRope: number;
}

/** DeepSeek-V3 (arXiv 2412.19437, section 4.2). */
export const V3: MlaShape = {
	layers: 61,
	heads: 128,
	dHead: 128,
	dLatent: 512,
	dRope: 64,
};

/** H100 SXM: peak bf16 FLOP/s and HBM bytes/s, as in the roofline post. */
export const H100 = { flops: 989e12, bandwidth: 3.35e12 };

export type Scheme = "stored" | "rebuilt" | "absorbed";

/** Numbers per token and layer with `kvHeads` full key/value heads. */
export const headNumbers = (s: MlaShape, kvHeads: number) =>
	2 * kvHeads * s.dHead;
export const latentNumbers = (s: MlaShape) => s.dLatent + s.dRope;

/** Cache size in bytes of one sequence, over all layers. */
export const cacheBytes = (
	s: MlaShape,
	numbers: number,
	tokens: number,
	bytesPerNumber = 2,
) => s.layers * numbers * tokens * bytesPerNumber;

/** FLOPs of one layer per cached token, for a step with `queries` new tokens. */
export function flopsPerCachedToken(
	s: MlaShape,
	scheme: Scheme,
	queries = 1,
): number {
	const wide = 2 * s.heads * (2 * s.dHead + s.dRope);
	const narrow = 2 * s.heads * (2 * s.dLatent + s.dRope);
	const rebuild = 4 * s.heads * s.dHead * s.dLatent;
	if (scheme === "absorbed") return queries * narrow;
	return queries * wide + (scheme === "rebuilt" ? rebuild : 0);
}

/** Bytes one layer reads from the cache per cached token. */
export const bytesPerCachedToken = (s: MlaShape, scheme: Scheme) =>
	2 *
	(scheme === "stored" ? headNumbers(s, s.heads) + s.dRope : latentNumbers(s));

/** Best-case seconds over all layers for one new token against `tokens` cached ones. */
export function stepSeconds(s: MlaShape, scheme: Scheme, tokens: number) {
	const all = s.layers * tokens;
	return {
		memory: (all * bytesPerCachedToken(s, scheme)) / H100.bandwidth,
		compute: (all * flopsPerCachedToken(s, scheme)) / H100.flops,
	};
}

/** New tokens per step at which rebuilding costs as many FLOPs as absorbing. */
export const breakEven = (s: MlaShape) =>
	(s.dHead * s.dLatent) / (s.dLatent - s.dHead);
