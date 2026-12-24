// Data for the HBM post: device widths and pin rates (BandwidthBars) and the route of a read and
// a write through the package (StackSteps).
import type { StackPart } from "./hbmDraw";

/** GB/s from a width in bits and a pin rate in Gb/s. */
export const bandwidth = (width: number, rate: number) => (width * rate) / 8;

export const DEVICES: readonly { name: string; width: number; rate: number }[] =
	[
		{ name: "DDR5-6400 DIMM", width: 64, rate: 6.4 },
		{ name: "GDDR7 chip", width: 32, rate: 32 },
		{ name: "HBM (2013)", width: 1024, rate: 1 },
		{ name: "HBM2", width: 1024, rate: 2 },
		{ name: "HBM2E", width: 1024, rate: 3.6 },
		{ name: "HBM3", width: 1024, rate: 6.4 },
		{ name: "HBM3E", width: 1024, rate: 9.6 },
		{ name: "HBM4 (JEDEC)", width: 2048, rate: 8 },
		{ name: "HBM4 (as shipped)", width: 2048, rate: 11.7 },
		{ name: "HBM4E (samples)", width: 2048, rate: 16 },
	];

type RouteStep = { label: string; on: StackPart[]; note: string };

export const READ_ROUTE: RouteStep[] = [
	{
		label: "Schedule",
		on: ["ctl"],
		note: "The <b>memory controller</b> on the GPU splits the address into pseudo-channel, bank, row and column. If the row is closed it queues an ACT (and a PRE first if another row is open), then a RD.",
	},
	{
		label: "Cross",
		on: ["phy", "ipo"],
		note: "The <b>PHY</b> (physical-layer circuits) sends the commands over a few millimetres of fine wiring in the <b>interposer</b> to the PHY in the stack's base die. Row and column commands have separate wires.",
	},
	{
		label: "Climb",
		on: ["base", "tsvUp"],
		note: "The <b>base die</b> passes the command to the TSVs of its channel. Only the die that owns this bank reacts.",
	},
	{
		label: "Activate",
		on: ["bank"],
		note: "In that bank a wordline opens and 8,192 sense amplifiers latch the whole 1 KiB row. This takes tRCD = 14 ns.",
	},
	{
		label: "Column",
		on: ["bank", "col"],
		note: "The RD command closes the column switches of 256 of those 8,192 bitline pairs. 256 bits (32 bytes) leave the bank in parallel and travel across the die to its TSVs.",
	},
	{
		label: "Descend",
		on: ["tsvDown", "base"],
		note: "The bits go down the data TSVs into the base die. The arrays are slow, so they deliver many bits at once at a low rate.",
	},
	{
		label: "Serialise",
		on: ["base", "phy", "ipo"],
		note: "The 256 bits are serialised onto 32 data pins, 8 bits per pin: a burst of length 8, which takes 1.25 ns at 6.4 Gb/s. A strobe signal travels alongside so that the GPU knows when to sample.",
	},
	{
		label: "Deliver",
		on: ["phy", "ctl"],
		note: "The GPU's PHY samples the bits, the controller checks the error-correcting code and returns 32 bytes to the L2 cache. The first data arrives tRCD + tCL = 32 ns after the ACT, plus queueing and on-chip travel.",
	},
];
