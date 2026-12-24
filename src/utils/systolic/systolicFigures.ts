// Example data for the systolic-array post. The synthesis numbers come from Yosys 0.72 + ABC
// mapping the post's Verilog to the Nangate 45 nm typical library; see the post for caveats.
import type { Matrix, PeInput, PeRegs } from "./systolic";

/** Four input vectors of three features. */
export const INPUTS: Matrix = [
	[1, 2, 0],
	[3, 1, 2],
	[0, 4, 1],
	[2, 1, 3],
];
export const WEIGHTS: Matrix = [
	[2, 1, -1],
	[1, 3, 0],
	[-2, 1, 4],
];
/** The first three input vectors, so that the output-stationary array is also 3 x 3. */
export const INPUTS_SQUARE: Matrix = INPUTS.slice(0, 3);

export const PE_START: PeRegs = { a: 0, p: 0, w: 0, w0: 5, w1: 0 };
export const PE_INPUTS: PeInput[] = [
	{ a: 3, p: 10, w: 7, sel: 0, ld: 1 },
	{ a: -2, p: 4, w: -6, sel: 0, ld: 1 },
	{ a: 6, p: 0, w: 0, sel: 0, ld: 0 },
	{ a: 4, p: 1, w: 9, sel: 1, ld: 1 },
	{ a: 1, p: -8, w: 2, sel: 1, ld: 1 },
	{ a: 5, p: 3, w: 0, sel: 0, ld: 0 },
];
