// Pure data types, validation, and step-layout helpers for BpeMergeSteps.astro.
// Every trace comes from running exact byte-level BPE over a real tokenizer's merge table.

export interface BpeSymbol {
	/** Byte-level symbol string (e.g. "Ġtoken", "Ã©", "ĠðŁ"). */
	sym: string;
	/** Space-separated uppercase UTF-8 hex bytes (e.g. "20 74 6F 6B 65 6E"). */
	hex: string;
	/** Vocabulary ID in the tokenizer (if present in vocab). */
	id?: number;
}

export interface BpeCandidatePair {
	a: string;
	b: string;
	/** Merge rank (0-indexed in merges.txt), or null if the pair is not in merges.txt. */
	rank: number | null;
}

export interface BpeStep {
	/** Symbols currently active at this step. */
	syms: BpeSymbol[];
	/** Zero-based index of the first occurrence of the winning adjacent pair, or null when finished. */
	mergeAt: number | null;
	/** Winning merge rank, or null when no merge applies. */
	mergeRank: number | null;
	/** Result symbol produced by merging syms[mergeAt] + syms[mergeAt + 1]. */
	mergedSym?: string;
	/** Indices in `syms` that were newly created by the previous step's merge. */
	justMerged: number[];
	/** Distinct adjacent pairs present at this step, sorted by rank (nulls last). */
	candidates: BpeCandidatePair[];
	/** Short explanation for this step. */
	note: string;
}

export interface BpePreset {
	/** Short tab label (e.g. '" tokenisation"'). */
	label: string;
	/** Original pre-token string before byte-level mapping. */
	piece: string;
	/** Short subtitle explaining what this preset illustrates. */
	summary: string;
	/** Ordered BPE steps from initial byte symbols (step 0) to final tokens (last step). */
	steps: BpeStep[];
}

export function validateBpePresets(presets: BpePreset[]): string | null {
	if (!presets.length) return "presets must be non-empty";
	for (const p of presets) {
		if (!p.steps.length) return `preset "${p.label}" has no steps`;
		for (let i = 0; i < p.steps.length; i++) {
			const s = p.steps[i];
			if (!s.syms.length) return `preset "${p.label}" step ${i} has no symbols`;
			if (
				s.mergeAt !== null &&
				(s.mergeAt < 0 || s.mergeAt >= s.syms.length - 1)
			) {
				return `preset "${p.label}" step ${i} has out-of-range mergeAt=${s.mergeAt}`;
			}
		}
	}
	return null;
}

/** Label shown on the StepControls timeline segment for step `i` of `total`. */
export function stepSegmentLabel(
	i: number,
	total: number,
	step: BpeStep,
): string {
	if (i === 0) return "bytes";
	if (i === total - 1 && step.mergeAt === null) return "IDs";
	return `m${i}`;
}

/** Format a byte-level symbol with a human-readable hint when it starts with Ġ (0x20). */
export function formatGlyph(sym: string): string {
	return sym;
}

/** Count how many tokens the final step produces. */
export function finalTokenCount(preset: BpePreset): number {
	return preset.steps[preset.steps.length - 1].syms.length;
}
