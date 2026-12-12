// A model of V8's Ignition interpreter running one function, for the BytecodeSteps figure.
// BYTECODE is the listing `node --print-bytecode --print-bytecode-filter=total` printed for the
// post's `total` function (Node 26.11.1, V8 14.6.202). run() executes it on the two-item cart and
// records, per bytecode: the accumulator, the register file and the feedback slots, which go
// from uninitialized to monomorphic the first time each operation runs (what V8 does once the
// function has a feedback vector). The model only knows the opcodes in this listing.

export const TOTAL_SOURCE = `function total(items) {
  let sum = 0;
  for (let i = 0; i < items.length; i++) {
    sum += items[i].price;
  }
  return sum;
}`;

export interface Bytecode {
	offset: number;
	bytes: string;
	op: string;
	args: string;
	/** Source line (1-based) of TOTAL_SOURCE this bytecode belongs to. */
	line: number;
}

export const BYTECODE: Bytecode[] = [
	{ offset: 0, bytes: "0c", op: "LdaZero", args: "", line: 2 },
	{ offset: 1, bytes: "d2", op: "Star0", args: "", line: 2 },
	{ offset: 2, bytes: "0c", op: "LdaZero", args: "", line: 3 },
	{ offset: 3, bytes: "d1", op: "Star1", args: "", line: 3 },
	{
		offset: 4,
		bytes: "33 03 00 00",
		op: "GetNamedProperty",
		args: 'a0, [0:"length"], FBV[0]',
		line: 3,
	},
	{
		offset: 8,
		bytes: "77 f8 00 00",
		op: "TestLessThan",
		args: "r1, EmbeddedFeedback[0x0]",
		line: 3,
	},
	{
		offset: 12,
		bytes: "a6 1c",
		op: "JumpIfFalse",
		args: "[28] (→ @40)",
		line: 3,
	},
	{ offset: 14, bytes: "0b f8", op: "Ldar", args: "r1", line: 4 },
	{
		offset: 16,
		bytes: "35 03 03",
		op: "GetKeyedProperty",
		args: "a0, FBV[3]",
		line: 4,
	},
	{ offset: 19, bytes: "cf", op: "Star3", args: "", line: 4 },
	{
		offset: 20,
		bytes: "33 f6 01 05",
		op: "GetNamedProperty",
		args: 'r3, [1:"price"], FBV[5]',
		line: 4,
	},
	{ offset: 24, bytes: "40 f9 02", op: "Add", args: "r0, FBV[2]", line: 4 },
	{ offset: 27, bytes: "1b f9 f7", op: "Mov", args: "r0, r2", line: 4 },
	{ offset: 30, bytes: "d2", op: "Star0", args: "", line: 4 },
	{ offset: 31, bytes: "0b f8", op: "Ldar", args: "r1", line: 3 },
	{ offset: 33, bytes: "59 07", op: "Inc", args: "FBV[7]", line: 3 },
	{ offset: 35, bytes: "d1", op: "Star1", args: "", line: 3 },
	{
		offset: 36,
		bytes: "95 20 00 08",
		op: "JumpLoop",
		args: "[32], [0], FBV[8] (→ @4)",
		line: 3,
	},
	{ offset: 40, bytes: "0b f9", op: "Ldar", args: "r0", line: 6 },
	{ offset: 42, bytes: "b7", op: "Return", args: "", line: 6 },
];

export interface FeedbackSlot {
	slot: string;
	kind: string;
	state: string;
}

export interface ExecStep {
	pc: number;
	acc: string;
	regs: Record<string, string>;
	feedback: FeedbackSlot[];
	/** Slot whose feedback changed in this step. */
	changedSlot?: string;
	note: string;
}

const INITIAL_FEEDBACK: FeedbackSlot[] = [
	{ slot: "FBV[0]", kind: "load .length", state: "uninitialized" },
	{ slot: "Embedded", kind: "compare <", state: "none" },
	{ slot: "FBV[3]", kind: "keyed load [i]", state: "uninitialized" },
	{ slot: "FBV[5]", kind: "load .price", state: "uninitialized" },
	{ slot: "FBV[2]", kind: "binary op +", state: "none" },
	{ slot: "FBV[7]", kind: "unary op ++", state: "none" },
	{ slot: "FBV[8]", kind: "JumpLoop (OSR)", state: "no OSR code" },
];

type Val = number | boolean | { label: string; items?: Val[]; price?: number };

const show = (v: Val | undefined): string => {
	if (v === undefined) return "undefined";
	if (typeof v === "object") return v.label;
	return String(v);
};

export function run(): ExecStep[] {
	const pen = { label: "{pen, 3}", price: 3 };
	const ink = { label: "{ink, 4}", price: 4 };
	const cart: Val = { label: "cart (Array, 2)", items: [pen, ink] };
	const regs: Record<string, Val | undefined> = {
		a0: cart,
		r0: undefined,
		r1: undefined,
		r2: undefined,
		r3: undefined,
	};
	let acc: Val | undefined;
	const fb = INITIAL_FEEDBACK.map((f) => ({ ...f }));
	const steps: ExecStep[] = [];
	const setFb = (slot: string, state: string): string | undefined => {
		const f = fb.find((x) => x.slot === slot) as FeedbackSlot;
		if (f.state === state) return undefined;
		f.state = state;
		return slot;
	};
	const byOffset = new Map(BYTECODE.map((b, i) => [b.offset, i]));
	let pc = 0;
	for (let guard = 0; guard < 200; guard++) {
		const b = BYTECODE[pc];
		let next = pc + 1;
		let note = "";
		let changed: string | undefined;
		const reg = (r: string) => regs[r];
		switch (b.op) {
			case "LdaZero":
				acc = 0;
				note = "Load the Smi 0 into the accumulator.";
				break;
			case "Star0":
			case "Star1":
			case "Star3": {
				const r = `r${b.op.slice(4)}`;
				regs[r] = acc;
				note = `Store the accumulator into register ${r}${r === "r0" ? " (sum)" : r === "r1" ? " (i)" : " (the current item)"}.`;
				break;
			}
			case "GetNamedProperty": {
				const [obj, name] = b.offset === 4 ? ["a0", "length"] : ["r3", "price"];
				const o = reg(obj) as { label: string; items?: Val[]; price?: number };
				acc =
					name === "length" ? (o.items as Val[]).length : (o.price as number);
				changed =
					name === "length"
						? setFb("FBV[0]", "monomorphic: Array map, length field")
						: setFb(
								"FBV[5]",
								"monomorphic: map {name, price}, in-object field 1",
							);
				note = `Load ${obj}.${name} = ${show(acc)}. The load IC ${changed ? `records the receiver's map in ${changed}` : `finds the same map already in ${name === "length" ? "FBV[0]" : "FBV[5]"}: a hit`}.`;
				break;
			}
			case "TestLessThan": {
				const i = reg("r1") as number;
				acc = i < (acc as number);
				changed = setFb("Embedded", "SignedSmall");
				note = `Compare r1 (i = ${i}) < accumulator: ${acc}.${changed ? " Both operands were small integers, so the feedback becomes SignedSmall." : ""}`;
				break;
			}
			case "JumpIfFalse":
				if (acc === false) next = byOffset.get(40) as number;
				note =
					acc === false
						? "Accumulator is false: jump to @40, out of the loop."
						: "Accumulator is true: fall through into the loop body.";
				break;
			case "Ldar": {
				const r = b.args;
				acc = reg(r);
				note = `Load register ${r} (${show(acc)}) into the accumulator.`;
				break;
			}
			case "GetKeyedProperty": {
				const o = reg("a0") as { items: Val[] };
				acc = o.items[acc as number];
				changed = setFb("FBV[3]", "monomorphic: PACKED_ELEMENTS load");
				note = `Load a0[accumulator] = ${show(acc)}.${changed ? " The keyed-load IC records the array's map and elements kind." : " Same map: IC hit."}`;
				break;
			}
			case "Add": {
				const s = reg("r0") as number;
				acc = s + (acc as number);
				changed = setFb("FBV[2]", "SignedSmall");
				note = `Accumulator = r0 (${s}) + accumulator = ${acc}.${changed ? " Both were small integers: binary-op feedback SignedSmall." : ""}`;
				break;
			}
			case "Mov":
				regs.r2 = reg("r0");
				note =
					"Copy r0 into r2 (a temporary the generator allocated for the compound assignment).";
				break;
			case "Inc":
				acc = (acc as number) + 1;
				changed = setFb("FBV[7]", "SignedSmall");
				note = `Increment the accumulator: ${acc}.`;
				break;
			case "JumpLoop":
				next = byOffset.get(4) as number;
				note =
					"Jump back to @4. A back edge also decrements the interrupt budget and checks for on-stack replacement.";
				break;
			case "Return":
				note = `Return the accumulator (${show(acc)}) to the caller. Return also charges the interrupt budget.`;
				break;
		}
		steps.push({
			pc,
			acc: show(acc),
			regs: Object.fromEntries(
				Object.entries(regs).map(([k, v]) => [k, show(v)]),
			),
			feedback: fb.map((f) => ({ ...f })),
			changedSlot: changed,
			note,
		});
		if (b.op === "Return") break;
		pc = next;
	}
	return steps;
}
