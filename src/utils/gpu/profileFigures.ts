// Data for the roofline of three profiled kernels in the nsight-compute-guide post. FLOPs and
// bytes are counted from the shapes with the formulas of rooflineModel.ts; the durations are
// made up to stand in for a profiler's readings. Peaks are the H100's from the same file.
import type { PlotSpec } from "../charts/dataPlot";
import { H100 } from "../roofline/rooflineModel";

export interface Profiled {
	name: string;
	flops: number;
	bytes: number;
	/** Seconds, invented. */
	time: number;
}

const matmul = (n: number, d: number, f: number) => ({
	flops: 2 * n * d * f,
	bytes: 2 * (n * d + d * f + n * f),
});

export const profiled: Profiled[] = [
	{ name: "A: MLP multiply", ...matmul(8192, 4096, 14336), time: 1.15e-3 },
	{
		name: "B: residual add",
		flops: 8192 * 4096,
		bytes: 3 * 2 * 8192 * 4096,
		time: 72e-6,
	},
	{ name: "C: decode multiply", ...matmul(1, 4096, 4096), time: 36e-6 },
];

const knee = H100.tensor / H100.hbm;
const T = 1e12;

export const profiledRoofline: PlotSpec = {
	x: {
		min: 0.05,
		max: 20000,
		log: true,
		ticks: [0.1, 1, 10, 100, 1000, 10000],
		label: "FLOPs per byte",
	},
	y: {
		min: 0.1,
		max: 2000,
		log: true,
		ticks: [0.1, 1, 10, 100, 1000],
		label: "TFLOP/s",
	},
	series: [
		{
			name: "roof",
			points: [
				[0.05, (0.05 * H100.hbm) / T],
				[knee, H100.tensor / T],
				[20000, H100.tensor / T],
			],
			tone: "muted",
			quiet: true,
		},
		...profiled.map((k, i) => {
			const x = k.flops / k.bytes;
			const y = k.flops / k.time / T;
			return {
				name: k.name,
				points: [[x, y]] as [number, number][],
				tone: (i + 1) as 1 | 2 | 3,
				line: false,
				dots: true,
				// A sits near the right edge, so its name goes to the left and below the roof.
				label: i
					? { x: x * 1.3, y: y * 0.85, text: k.name }
					: { x: x * 1.6, y: y * 0.4, text: k.name, anchor: "end" as const },
			};
		}),
	],
	refs: [{ x: knee, text: "knee: 295" }],
	height: 300,
};
