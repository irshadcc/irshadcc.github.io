// Goodput of a training cluster: time between failures from the failure rate of one node, the share
// of a job's time that ends up in a checkpoint (runtime goodput), and the product
// scheduling x runtime x program goodput of Wongpanich et al. (arXiv 2502.06982).
// Times are in minutes, failure rates in failures per 1,000 node-days.

export interface GoodputInput {
	nodes: number;
	/** Failures that stop the job, per 1,000 node-days. */
	rate: number;
	/** Training time between two checkpoints. */
	interval: number;
	/** Time the job pauses for one checkpoint. */
	pause: number;
	/** Time from a failure until training runs again. */
	recovery: number;
	/** Share of the cluster's GPU time given to jobs with all their nodes. */
	scheduling: number;
	/** Ideal time of the model's FLOPs over the actual time of a step (MFU). */
	program: number;
}

export interface RuntimeSplit {
	/** Training time that reached a checkpoint: the runtime goodput. */
	saved: number;
	writing: number;
	/** Training (and unfinished writes) thrown away by failures. */
	lost: number;
	recovering: number;
}

const DAY = 24 * 60;

/** Mean minutes between failures of a job on `nodes` nodes: 1 / (nodes x rate). */
export function timeBetweenFailures(nodes: number, rate: number): number {
	return DAY / ((nodes * rate) / 1000);
}

/**
 * Where the job's time goes when failures are a Poisson process with mean gap tau and can also hit
 * the recovery. One saved interval takes T = e^(R/tau) (e^((D + d)/tau) - 1) tau on average.
 */
export function runtimeSplit(
	tau: number,
	interval: number,
	pause: number,
	recovery: number,
): RuntimeSplit {
	const total =
		tau * Math.exp(recovery / tau) * Math.expm1((interval + pause) / tau);
	const saved = interval / total;
	const writing = pause / total;
	const recovering = -Math.expm1(-recovery / tau);
	return { saved, writing, recovering, lost: 1 - saved - writing - recovering };
}

/** First-order runtime goodput: (1 - (R + D/2) / tau) / (1 + d / D). */
export function runtimeFirstOrder(
	tau: number,
	interval: number,
	pause: number,
	recovery: number,
): number {
	return (1 - (recovery + interval / 2) / tau) / (1 + pause / interval);
}

/** Interval with the largest runtime goodput, by golden-section search. */
export function bestInterval(tau: number, pause: number): number {
	const f = (x: number) => runtimeSplit(tau, x, pause, 0).saved;
	let lo = 0;
	let hi = 4 * Math.sqrt(2 * pause * tau) + pause;
	const phi = (Math.sqrt(5) - 1) / 2;
	for (let i = 0; i < 80; i++) {
		const a = hi - phi * (hi - lo);
		const b = lo + phi * (hi - lo);
		if (f(a) < f(b)) lo = a;
		else hi = b;
	}
	return (lo + hi) / 2;
}

/** The product and its factors. */
export function goodput(g: GoodputInput) {
	const tau = timeBetweenFailures(g.nodes, g.rate);
	const split = runtimeSplit(tau, g.interval, g.pause, g.recovery);
	return {
		tau,
		split,
		runtime: split.saved,
		total: g.scheduling * split.saved * g.program,
	};
}

export interface Step {
	label: string;
	/** Share of all GPU time left after this stage, and the losses taken by it. */
	left: number;
	losses: { name: string; share: number; tone: 1 | 2 | 3 }[];
}

/** The four bars of the figure, each a share of all the GPU time of the cluster. */
export function cascade(g: GoodputInput): Step[] {
	const { split, total } = goodput(g);
	const s = g.scheduling;
	return [
		{ label: "All GPU time", left: 1, losses: [] },
		{
			label: "Given to jobs",
			left: s,
			losses: [{ name: "idle or waiting", share: 1 - s, tone: 1 }],
		},
		{
			label: "Training that was saved",
			left: s * split.saved,
			losses: [
				{ name: "writing checkpoints", share: s * split.writing, tone: 1 },
				{ name: "work lost to failures", share: s * split.lost, tone: 2 },
				{ name: "recovering", share: s * split.recovering, tone: 3 },
			],
		},
		{
			label: "At the chip's peak",
			left: total,
			losses: [
				{ name: "below peak FLOP/s", share: s * split.saved - total, tone: 1 },
			],
		},
	];
}

/** Two significant units for a time in minutes. */
export function duration(min: number): string {
	if (min < 1) return `${Math.round(min * 60)} s`;
	if (min < 90) return `${min < 10 ? min.toFixed(1) : Math.round(min)} min`;
	if (min < 2 * DAY) return `${(min / 60).toFixed(1)} h`;
	return `${(min / DAY).toFixed(min < 20 * DAY ? 1 : 0)} days`;
}
