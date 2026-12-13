// Logic for PipelineTimeline.astro: a model of the HBM ↔ VMEM pipeline Pallas emits around a
// kernel body. N grid steps each copy one input block in (time tIn), run the body (tC) and copy
// one output block out (tOut). With B buffers per operand, the loop is the one in the Pallas
// "Software Pipelining" guide, generalised from B = 2:
//
//   prologue: start in(0 .. B-2)
//   for i in range(N):
//     start in(i + B - 1)            # its buffer was freed by compute(i - 1)
//     wait  in(i)
//     compute(i)                     # also needs out(i - B) finished: same output buffer
//     start out(i)
//     wait  out(i - B + 1)           # before the next iteration reuses that buffer
//
// All copies share one DMA channel at HBM bandwidth and run in the order they were started.
// It is a model of the schedule, not a measurement of any chip.

export interface Interval {
	start: number;
	end: number;
}

export interface PipelineRun {
	copyIn: Interval[];
	compute: Interval[];
	copyOut: Interval[];
	total: number;
	/** Time the compute unit sits idle between the first compute start and the last compute end. */
	computeIdle: number;
}

export function simulatePipeline(
	n: number,
	tIn: number,
	tC: number,
	tOut: number,
	buffers: number,
): PipelineRun {
	const B = Math.max(1, Math.floor(buffers));
	let chan = 0; // DMA channel free from this time
	const copyIn: Interval[] = [];
	const compute: Interval[] = [];
	const copyOut: Interval[] = [];
	const dma = (issue: number, dur: number): Interval => {
		const start = Math.max(issue, chan);
		chan = start + dur;
		return { start, end: chan };
	};
	// Prologue: B - 1 copies ahead (none when B = 1).
	for (let i = 0; i < Math.min(B - 1, n); i++) copyIn[i] = dma(0, tIn);
	let t = 0; // program time: start of the current iteration
	for (let i = 0; i < n; i++) {
		const ahead = i + B - 1;
		if (ahead < n) copyIn[ahead] = dma(t, tIn);
		const outFree = i - B >= 0 ? copyOut[i - B].end : 0;
		const prev = i > 0 ? compute[i - 1].end : 0;
		const start = Math.max(t, copyIn[i].end, outFree, prev);
		compute[i] = { start, end: start + tC };
		copyOut[i] = dma(compute[i].end, tOut);
		const waitIdx = i - B + 1;
		t = Math.max(compute[i].end, waitIdx >= 0 ? copyOut[waitIdx].end : 0);
	}
	const total = n ? Math.max(...copyOut.map((x) => x.end)) : 0;
	const busy = n * tC;
	const computeIdle = n ? compute[n - 1].end - compute[0].start - busy : 0;
	return { copyIn, compute, copyOut, total, computeIdle };
}

/** Steady-state time per step: the slower of the compute unit and the DMA channel. */
export function steadyStep(tIn: number, tC: number, tOut: number): number {
	return Math.max(tC, tIn + tOut);
}
