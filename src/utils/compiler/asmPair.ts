// One function's assembly on two targets, drawn by AsmPair.astro.
export interface AsmLine {
	/** Mnemonic and operands separated by a tab, or a label. */
	text: string;
	/** Encoded size; 0 for a label. */
	bytes: number;
}

export interface AsmPairData {
	source: string;
	x86: AsmLine[];
	arm: AsmLine[];
}
