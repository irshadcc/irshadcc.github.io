// One DRAM cell on one bitline pair, simulated through a read or a write, for CellSteps.astro.
// The cell capacitor and the bitline exchange charge through the access transistor (charge is
// conserved exactly); the sense amplifier, equaliser and write driver are behavioural: they pull
// the bitlines towards their targets with fixed time constants. The capacitances and supply are
// those assumed by Lee et al. (arXiv 1610.09604); the command times are gem5's HBM3 values. The
// time constants are chosen so that the waveforms meet those times, so the shapes are
// illustrative and the charge-sharing step is exact.

export const VDD = 1.2;
export const CS = 24; // fF, storage capacitor
export const CB = 144; // fF, bitline
export const VHALF = VDD / 2;

export type CellMode = "read1" | "read0" | "write0" | "write1";
export const CELL_MODES: readonly { key: CellMode; label: string }[] = [
	{ key: "read1", label: "Read a 1" },
	{ key: "read0", label: "Read a 0" },
	{ key: "write0", label: "Write 0 over 1" },
	{ key: "write1", label: "Write 1 over 0" },
];

/** Bitline voltage after ideal charge sharing with a cell at vCell. */
export const sharedVoltage = (vCell: number) =>
	(CS * vCell + CB * VHALF) / (CS + CB);

export interface CellSample {
	t: number;
	cell: number;
	bl: number;
	ref: number;
}

export interface CellStep {
	label: string;
	/** Time (ns after ACT) shown when the step is selected. */
	t: number;
	/** Parts of the circuit that are switched on. */
	on: ("wl" | "eq" | "sa" | "csl" | "drv")[];
	note: string;
}

export interface CellRun {
	samples: CellSample[];
	steps: CellStep[];
	/** Times of the control edges, ns after ACT. */
	edges: { sa: number; col: number; colEnd: number; pre: number };
	t0: number;
	t1: number;
}

const T_RCD = 14;
const T_RAS = 29;
const T_RP = 14;
const T_WR = 14;
const DT = 0.01;

export function simulateCell(mode: CellMode): CellRun {
	const write = mode.startsWith("write");
	const stored = mode === "read1" || mode === "write0" ? 1 : 0;
	const target = mode === "write0" ? 0 : mode === "write1" ? 1 : stored;
	const edges = {
		sa: 4,
		col: write ? 16 : T_RCD,
		colEnd: write ? 17.25 : T_RCD + 2,
		pre: write ? 17.25 + T_WR : T_RAS,
	};
	const t0 = -4;
	const t1 = edges.pre + T_RP;
	let cell = stored * VDD;
	let bl = VHALF;
	let ref = VHALF;
	const samples: CellSample[] = [];
	const n = Math.round((t1 - t0) / DT);
	for (let k = 0; k <= n; k++) {
		const t = t0 + k * DT;
		if (k % 10 === 0) samples.push({ t, cell, bl, ref });
		const wl = t >= 0 && t < edges.pre;
		const eq = t < -0.5 || t >= edges.pre + 0.5;
		const sa = t >= edges.sa && t < edges.pre + 0.5;
		const drv = write && t >= edges.col && t < edges.colEnd;
		let dCell = 0;
		let dBl = 0;
		let dRef = 0;
		if (wl) {
			// current through the access transistor, fF·V/ns
			const i = (bl - cell) * (CS / 1.9);
			dCell += i / CS;
			if (!sa) dBl -= i / CB;
		}
		if (eq) {
			dBl += (VHALF - bl) / 1.8;
			dRef += (VHALF - ref) / 1.8;
		}
		if (sa && !drv) {
			// regenerative: the difference grows exponentially until it nears the rails
			const d = bl - ref;
			const grow = (d / 2.4) * (1 - (d / VDD) ** 2);
			const common = (VHALF - (bl + ref) / 2) / 2.4;
			dBl += grow / 2 + common;
			dRef += -grow / 2 + common;
		}
		if (drv) {
			dBl += (target * VDD - bl) / 0.25;
			dRef += ((1 - target) * VDD - ref) / 0.25;
		}
		cell += dCell * DT;
		bl += dBl * DT;
		ref += dRef * DT;
	}
	const mv = (v: number) => `${Math.round(v * 1000)} mV`;
	const dv = sharedVoltage(stored * VDD) - VHALF;
	const sign = dv > 0 ? "rises" : "falls";
	const steps: CellStep[] = [
		{
			label: "Precharged",
			t: -1,
			on: ["eq"],
			note: `The bank is idle. The equaliser ties both bitlines together at VDD/2 = ${mv(VHALF)}. The wordline is low, so the cell (a stored ${stored}) is cut off.`,
		},
		{
			label: "Charge sharing",
			t: 3.9,
			on: ["wl"],
			note: `<b>ACT.</b> The equaliser lets go and the wordline rises. The cell and the bitline share charge: the bitline ${sign} by about ${mv(Math.abs(dv))}, and the cell is pulled most of the way to VDD/2. The stored value is now gone from the cell.`,
		},
		{
			label: "Sensing",
			t: T_RCD,
			on: ["wl", "sa"],
			note: `The sense amplifier is switched on. It compares the bitline with the reference and drives them apart, towards ${stored ? "VDD and 0" : "0 and VDD"}. After tRCD = 14 ns the value is safe to use.`,
		},
	];
	if (write)
		steps.push(
			{
				label: "Write driver",
				t: edges.colEnd,
				on: ["wl", "sa", "csl", "drv"],
				note: `<b>WR.</b> The column switch closes and the write driver, much stronger than the sense amplifier, forces the bitline to ${target ? "VDD" : "0"}. The sense amplifier flips to the new value. The cell is still catching up.`,
			},
			{
				label: "Write recovery",
				t: edges.pre - 0.1,
				on: ["wl", "sa"],
				note: "The sense amplifier holds the new value while the cell charges or discharges through its access transistor. The controller must wait tWR = 14 ns after the last data beat before it may close the row.",
			},
		);
	else
		steps.push(
			{
				label: "Column read",
				t: edges.colEnd,
				on: ["wl", "sa", "csl"],
				note: `<b>RD.</b> The column switch connects this bitline pair to the I/O lines and the bit (a ${stored}) leaves the array. The sense amplifier keeps holding it, so more columns of the same row can follow.`,
			},
			{
				label: "Restore done",
				t: T_RAS - 0.1,
				on: ["wl", "sa"],
				note: `All this time the open wordline has let the sense amplifier refill the cell. By tRAS = 29 ns it is back at ${stored ? "almost VDD" : "almost 0"}, and only now may the row be closed.`,
			},
		);
	steps.push({
		label: "Precharge",
		t: t1,
		on: ["eq"],
		note: "<b>PRE.</b> The wordline falls first, which traps the charge in the cell. Then the sense amplifier turns off and the equaliser brings both bitlines back to VDD/2. After tRP = 14 ns the bank can open another row.",
	});
	return { samples, steps, edges, t0, t1 };
}

export const sampleAt = (run: CellRun, t: number): CellSample =>
	run.samples.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
