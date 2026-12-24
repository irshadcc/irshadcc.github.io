// Command scheduler for one HBM pseudo-channel (32 data pins, burst length 8, 16 banks in 4 bank
// groups), for BankTimeline.astro. Requests are served in the order given; each command is issued
// at the earliest time its constraints allow, and activates may run ahead of earlier column
// commands because HBM has separate row and column command buses. Row timings are those of gem5's
// HBM_6400_8H_1x64 (JESD238B parts); the burst is computed from the pin rate for 32 pins (gem5
// models the pseudo-channel as 64 pins wide with half as many bursts, which gives the same
// bandwidth). Refresh and row-bus slot conflicts are left out.

export const T = {
	rcd: 14,
	rcdWr: 8,
	rp: 14,
	ras: 29,
	cl: 18,
	cwl: 8,
	ccdL: 2.5,
	rrdS: 3,
	rrdL: 4,
	faw: 12,
	rtp: 7.5,
	wr: 14,
	wtrS: 4,
	wtrL: 9,
	/** Idle gap on the data bus when it turns from read to write (assumed). */
	turn: 1.25,
	rfc: 350,
	refi: 3900,
} as const;

export const BURST_BYTES = 32;
export const PINS = 32;
export const BL = 8;
/** Time for one 32-byte burst, ns, at a pin rate in Gb/s. */
export const burstNs = (gbps: number) => BL / gbps;

export interface Req {
	bank: number; // 0..15; bank group = bank % 4
	row: number;
	write?: boolean;
}
export const groupOf = (bank: number) => bank % 4;

export interface Served extends Req {
	/** Set when this request had to open its row. */
	act?: number;
	pre?: number;
	col: number;
	data: number;
	dataEnd: number;
}

export function schedule(reqs: readonly Req[], gbps = 6.4): Served[] {
	const tb = burstNs(gbps);
	const open = new Map<number, number>();
	const bankReady = new Map<number, number>(); // earliest ACT
	const lastAct = new Map<number, number>();
	const preOk = new Map<number, number>(); // earliest PRE because of columns
	const acts: { t: number; bank: number }[] = [];
	const cols: { t: number; bank: number; write: boolean }[] = [];
	const out: Served[] = [];
	for (const r of reqs) {
		const s: Served = { ...r, col: 0, data: 0, dataEnd: 0 };
		if (open.get(r.bank) !== r.row) {
			let ready = bankReady.get(r.bank) ?? 0;
			if (open.has(r.bank)) {
				s.pre = Math.max(
					(lastAct.get(r.bank) ?? 0) + T.ras,
					preOk.get(r.bank) ?? 0,
				);
				ready = s.pre + T.rp;
			}
			for (const a of acts)
				ready = Math.max(
					ready,
					a.t + (groupOf(a.bank) === groupOf(r.bank) ? T.rrdL : T.rrdS),
				);
			if (acts.length >= 4)
				ready = Math.max(ready, acts[acts.length - 4].t + T.faw);
			s.act = ready;
			acts.push({ t: ready, bank: r.bank });
			lastAct.set(r.bank, ready);
			open.set(r.bank, r.row);
			preOk.set(r.bank, 0);
		}
		const w = !!r.write;
		let col = (lastAct.get(r.bank) ?? 0) + (w ? T.rcdWr : T.rcd);
		for (const c of cols) {
			const same = groupOf(c.bank) === groupOf(r.bank);
			col = Math.max(col, c.t + (same ? Math.max(T.ccdL, tb) : tb));
			if (c.write && !w)
				col = Math.max(col, c.t + T.cwl + tb + (same ? T.wtrL : T.wtrS));
			if (!c.write && w) col = Math.max(col, c.t + T.cl + tb + T.turn - T.cwl);
		}
		cols.push({ t: col, bank: r.bank, write: w });
		s.col = col;
		s.data = col + (w ? T.cwl : T.cl);
		s.dataEnd = s.data + tb;
		preOk.set(
			r.bank,
			Math.max(preOk.get(r.bank) ?? 0, w ? s.dataEnd + T.wr : col + T.rtp),
		);
		out.push(s);
	}
	return out;
}

/** Fraction of the data bus used between the first and the last request's data start. */
export function utilisation(s: readonly Served[], gbps = 6.4): number {
	const span = s[s.length - 1].data - s[0].data;
	return span > 0 ? ((s.length - 1) * burstNs(gbps)) / span : 1;
}

/** Best possible utilisation with b bursts taken from every activated row (random rows spread
 * over all 16 banks): one row's worth of data per max(data, tRRD_S, tFAW/4, bank cycle/16). */
export function rowUtilisation(b: number, gbps = 6.4): number {
	const data = b * burstNs(gbps);
	const busy =
		Math.max(T.ras, T.rcd + (b - 1) * Math.max(T.ccdL, burstNs(gbps)) + T.rtp) +
		T.rp;
	return data / Math.max(data, T.rrdS, T.faw / 4, busy / 16);
}

/** b bursts per row, rows spread over banks four groups at a time. */
export function rowStream(b: number, rows: number): Req[] {
	const out: Req[] = [];
	for (let q = 0; q < rows; q += 4)
		for (let k = 0; k < b; k++)
			for (let g = 0; g < 4; g++)
				out.push({ bank: (q + g) % 16, row: Math.floor((q + g) / 16) });
	return out;
}

export interface Pattern {
	key: string;
	label: string;
	reqs: Req[];
	note: string;
}

export const PATTERNS: readonly Pattern[] = [
	{
		key: "conflict",
		label: "Same bank, new row each time",
		reqs: [0, 1, 2, 3].map((row) => ({ bank: 0, row })),
		note: "Every read closes the row the previous one opened. The bank must finish restoring (tRAS) and precharge (tRP) before the next activate, so one 32-byte burst moves every tRC = 43 ns.",
	},
	{
		key: "hits",
		label: "One open row",
		reqs: Array.from({ length: 16 }, () => ({ bank: 0, row: 0 })),
		note: "One activate, then sixteen reads of the open row. All of them use the same bank group, whose data path needs tCCD_L = 2.5 ns between bursts.",
	},
	{
		key: "groups",
		label: "Four rows, four bank groups",
		reqs: Array.from({ length: 24 }, (_, i) => ({ bank: i % 4, row: 0 })),
		note: "Consecutive bursts come from different bank groups, so they may follow each other back to back.",
	},
	{
		key: "random",
		label: "Random rows, 16 banks",
		reqs: Array.from({ length: 24 }, (_, i) => ({
			bank: i % 16,
			row: Math.floor(i / 16),
		})),
		note: "Every burst needs its own activate. The banks overlap nicely, but activates may start only every tRRD_S = 3 ns (and at most four per tFAW = 12 ns).",
	},
	{
		key: "mixed",
		label: "Reads and writes mixed",
		reqs: Array.from({ length: 16 }, (_, i) => ({
			bank: i % 4,
			row: 0,
			write: Math.floor(i / 4) % 2 === 1,
		})),
		note: "Groups of four reads and four writes to open rows. Each write-to-read switch waits for the written data to get through the arrays (tWTR), so the data bus sits idle.",
	},
];
