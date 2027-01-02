// How one kernel launch fills the SMs of an H100, for SmFill.astro. Blocks are dealt out evenly,
// one per SM at a time, until the grid runs out or every SM holds as many blocks as fit
// (occupancy.ts). This is the state right after the launch; the even dealing is an assumption,
// the block limits are those of NVIDIA's occupancy calculator.
// The functions are pure so they can be tested with `node --experimental-strip-types`.
import { CC90, type Limiter, occupancy, waves } from "./occupancy.ts";

export const SMS = 132;

export interface Launch {
	/** Blocks in the grid. */
	grid: number;
	blockThreads: number;
	regsPerThread: number;
	/** Shared memory per block, bytes. */
	smem: number;
}

export interface Fill {
	/** Resident warps on every SM. */
	warps: number[];
	/** Warps per SM that fit if the grid is large enough, in percent of 64. */
	theoretical: number;
	blocksPerSm: number;
	limiter: Limiter;
	/** SMs with at least one block. */
	busySms: number;
	waves: number;
	/** Share of all warp slots of the GPU that hold a warp. */
	filled: number;
}

export function fill(l: Launch): Fill {
	const o = occupancy(CC90, l.blockThreads, l.regsPerThread, l.smem);
	const perBlock = Math.ceil(l.blockThreads / 32);
	const resident = Math.min(l.grid, SMS * o.blocksPerSm);
	const warps = Array.from(
		{ length: SMS },
		(_, i) =>
			perBlock * (Math.floor(resident / SMS) + (i < resident % SMS ? 1 : 0)),
	);
	return {
		warps,
		theoretical: o.pct / 100,
		blocksPerSm: o.blocksPerSm,
		limiter: o.limiter,
		busySms: Math.min(SMS, resident),
		waves: o.blocksPerSm ? waves(l.grid, SMS, o.blocksPerSm) : 0,
		filled: (resident * perBlock) / (SMS * CC90.maxWarps),
	};
}

export interface Preset {
	name: string;
	launch: Launch;
}

export const PRESETS: Record<string, Preset> = {
	full: {
		name: "Well filled",
		launch: { grid: 4096, blockThreads: 256, regsPerThread: 32, smem: 0 },
	},
	small: {
		name: "Too little work",
		launch: { grid: 64, blockThreads: 256, regsPerThread: 32, smem: 0 },
	},
	fat: {
		name: "Oversized blocks",
		launch: {
			grid: 4096,
			blockThreads: 256,
			regsPerThread: 128,
			smem: 96 * 1024,
		},
	},
};

const LIMITS: Record<Limiter, string> = {
	warps: "warp slots",
	blocks: "block slots",
	registers: "registers",
	shared_mem: "shared memory",
};

/** Every SM as a cell that fills up from below with its resident warps. */
export function drawFill(
	f: Fill,
	width: number,
): { svg: string; height: number } {
	const cols = width < 480 ? 12 : 22;
	const gap = 3;
	const w = (width - 16 - gap * (cols - 1)) / cols;
	const h = Math.min(26, w * 1.15);
	const rows = Math.ceil(SMS / cols);
	const r = (v: number) => String(Math.round(v * 10) / 10);
	const rect = (cls: string, x: number, y: number, w: number, h: number) =>
		`<rect class="${cls}" x="${r(x)}" y="${r(y)}" width="${r(w)}" height="${r(h)}"/>`;
	const svg = f.warps
		.map((n, i) => {
			const x = 8 + (i % cols) * (w + gap);
			const y = 8 + Math.floor(i / cols) * (h + gap);
			const fh = (h * n) / CC90.maxWarps;
			return (
				`<g><title>SM ${i}: ${n} of ${CC90.maxWarps} warps</title>${rect("sf-sm", x, y, w, h)}` +
				`${n ? rect("sf-warps", x, y + h - fh, w, fh) : ""}</g>`
			);
		})
		.join("");
	return { svg, height: Math.round(16 + rows * h + (rows - 1) * gap) };
}

export function readout(f: Fill): Record<string, string> {
	const pct = (v: number) =>
		`${(100 * v).toFixed(v > 0 && v < 0.095 ? 1 : 0)}%`;
	return {
		theoretical: pct(f.theoretical),
		limiter: f.blocksPerSm
			? `${f.blocksPerSm} per SM, by ${LIMITS[f.limiter]}`
			: "does not fit",
		busy: `${f.busySms} of ${SMS}`,
		waves: String(Number(f.waves.toPrecision(2))),
		filled: pct(f.filled),
	};
}
