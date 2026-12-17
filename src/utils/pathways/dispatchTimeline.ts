// Logic for DispatchTimeline.astro: a model of Figure 4 of the Pathways paper (Barham et al.,
// MLSys 2022). A chain of N compiled functions runs one after another, function i on its own
// host and accelerator (a pipeline across hosts). Before function i can run, its host spends
// tHost on scheduling, allocating input buffers, exchanging buffer addresses with the producer
// and preparing the launch; the accelerator then computes for tCompute.
//
// Sequential dispatch: host i starts its work only when it receives the future for function
// i - 1's outputs, i.e. when host i - 1 has finished its own work.
//   hostStart(0) = 0,  hostStart(i) = hostEnd(i - 1)
// Parallel asynchronous dispatch: the shapes of every input are known up front (compiled
// functions are regular), so all hosts do their work at the same time.
//   hostStart(i) = 0
// In both cases an accelerator starts when its host is ready and its input has been produced:
//   start(i) = max(hostEnd(i), end(i - 1)),  end(i) = start(i) + tCompute
// Data transfer over ICI and the single message to the scheduler are left out. It is a model of
// the schedule, not a measurement.

export interface Interval {
	start: number;
	end: number;
}

export interface DispatchRun {
	host: Interval[];
	device: Interval[];
	total: number;
}

export type DispatchMode = "sequential" | "parallel";

export function simulateDispatch(
	n: number,
	tHost: number,
	tCompute: number,
	mode: DispatchMode,
): DispatchRun {
	const host: Interval[] = [];
	const device: Interval[] = [];
	let prevEnd = 0;
	for (let i = 0; i < n; i++) {
		const hs = mode === "parallel" || i === 0 ? 0 : host[i - 1].end;
		host.push({ start: hs, end: hs + tHost });
		const start = Math.max(host[i].end, prevEnd);
		device.push({ start, end: start + tCompute });
		prevEnd = start + tCompute;
	}
	return { host, device, total: prevEnd };
}

/** Closed forms of the two schedules (derived in the post). */
export function dispatchTotal(
	n: number,
	tHost: number,
	tCompute: number,
	mode: DispatchMode,
): number {
	if (n <= 0) return 0;
	const parallel = tHost + n * tCompute;
	return mode === "parallel"
		? parallel
		: Math.max(n * tHost + tCompute, parallel);
}
