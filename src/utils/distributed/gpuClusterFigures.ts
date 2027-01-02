// Figure data for the post on running a GPU cluster: the map of a cluster (BoxDiagram), one failure
// as four log streams see it (SequenceSteps) and what DCGM's counters read in each phase of a step
// (HeatTable). The failure and the counter values are illustrative; the whole-step row is computed.
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Message, Participant } from "../payments/sequence";

export const clusterNodes: BoxNode[] = [
	{
		id: "users",
		label: "Users",
		sub: "submit jobs",
		col: 0,
		row: 0,
		group: 0,
		note: "Researchers hand in a script that asks for a number of nodes. They never pick machines themselves.",
	},
	{
		id: "sched",
		label: "Scheduler",
		sub: "Slurm, Kubernetes",
		col: 1,
		row: 0,
		group: 1,
		note: "Decides which job gets which nodes and when. A training job needs all of its nodes at the same moment, which is called <strong>gang scheduling</strong>.",
	},
	{
		id: "storage",
		label: "Storage",
		sub: "shared file system",
		col: 0,
		row: 1,
		group: 2,
		note: "Holds the training data and the checkpoints. Every node sees the same files, so a job can restart on different nodes.",
	},
	{
		id: "nodes",
		label: "GPU nodes",
		sub: "8 GPUs, NVLink inside",
		col: 1,
		row: 1,
		group: 1,
		note: "Identical and replaceable. Inside a node the GPUs talk over NVLink, the <strong>scale-up</strong> network.",
	},
	{
		id: "watch",
		label: "Telemetry",
		sub: "metrics and logs",
		col: 2,
		row: 1,
		group: 3,
		note: "Counters from every GPU and logs from every node, stamped with the job they belong to. Health checks use them to take a bad node out of the scheduler's pool.",
	},
	{
		id: "fabric",
		label: "Training network",
		sub: "InfiniBand or RoCE",
		col: 1,
		row: 2,
		group: 4,
		note: "The <strong>scale-out</strong> network between nodes. Network cards read and write GPU memory directly (RDMA), without passing through the CPU.",
	},
];

export const clusterEdges: BoxEdge[] = [
	{ from: "users", to: "sched" },
	{ from: "sched", to: "nodes", label: "start job" },
	{ from: "nodes", to: "storage", both: true },
	{ from: "nodes", to: "watch" },
	{ from: "watch", to: "sched", dashed: true },
	{ from: "nodes", to: "fabric", label: "collectives", both: true },
];

export const failureParticipants: Participant[] = [
	{ id: "gpu", label: "node412", sub: "the broken GPU" },
	{ id: "ranks", label: "Other ranks", sub: "511 healthy GPUs" },
	{ id: "sched", label: "Scheduler", sub: "job records" },
	{ id: "rules", label: "Classifier", sub: "reads all logs" },
];

export const failureMessages: Message[] = [
	{
		from: "gpu",
		to: "rules",
		label: "kernel log: Xid 79",
		step: "Xid",
		tone: 2,
		phase: "12:00:00",
		note: "A GPU on node412 drops off the PCIe bus. The driver writes an <strong>Xid</strong>, its numbered error code, to the kernel log of that node. The user sees nothing yet.",
	},
	{
		from: "gpu",
		to: "ranks",
		label: "all-reduce data",
		step: "Silence",
		lost: true,
		phase: "12:00:01",
		note: "The next all-reduce needs data from that GPU, and it never comes. The other 511 GPUs wait inside the collective, and their utilisation still reads 100%.",
	},
	{
		from: "ranks",
		to: "rules",
		label: "job log: NCCL timeout",
		step: "Timeout",
		tone: 2,
		phase: "minutes later",
		note: "The collective times out on the healthy ranks. Their messages fill the job log. They name the collective that got stuck, not the GPU that caused it.",
	},
	{
		from: "ranks",
		to: "sched",
		label: "exit code 1",
		step: "Exit",
		note: "The ranks exit, and the scheduler records a failed job. This one line is all the user gets: the job failed.",
	},
	{
		from: "sched",
		to: "rules",
		label: "job record: FAILED, 64 nodes",
		step: "Record",
		note: "The job record says which nodes the job held and when. With it, the classifier can pull the kernel log of exactly those 64 nodes for exactly that time.",
	},
	{
		from: "rules",
		to: "sched",
		label: "hardware: remove node412",
		step: "Verdict",
		tone: 1,
		phase: "attribution",
		note: "Sorted by time, the Xid comes first and explains the rest. The failure counts as <strong>infrastructure hardware</strong>, node412 leaves the pool, and the job restarts from its last checkpoint on other nodes.",
	},
];

/** Illustrative counter readings for the phases of one training step, with their share of time. */
const PHASES = [
	{
		name: "Matrix multiplies",
		share: 0.55,
		gpu: 1,
		sm: 0.95,
		tensor: 0.75,
		dram: 0.45,
	},
	{
		name: "Elementwise kernels",
		share: 0.15,
		gpu: 1,
		sm: 0.9,
		tensor: 0.02,
		dram: 0.85,
	},
	{
		name: "All-reduce running",
		share: 0.2,
		gpu: 1,
		sm: 0.2,
		tensor: 0,
		dram: 0.1,
	},
	{
		name: "Waiting for a slow rank",
		share: 0.1,
		gpu: 1,
		sm: 0.15,
		tensor: 0,
		dram: 0.02,
	},
];

const mean = (pick: (p: (typeof PHASES)[number]) => number) =>
	PHASES.reduce((sum, p) => sum + p.share * pick(p), 0);

export const stepAverage = {
	gpu: mean((p) => p.gpu),
	sm: mean((p) => p.sm),
	tensor: mean((p) => p.tensor),
	dram: mean((p) => p.dram),
};

const cells = (p: { gpu: number; sm: number; tensor: number; dram: number }) =>
	[p.gpu, p.sm, p.tensor, p.dram].map((v) => ({ v }));

export const counterRows = [
	...PHASES.map((p) => ({
		name: p.name,
		note: `${Math.round(p.share * 100)}% of the step`,
		cells: cells(p),
	})),
	{ name: "Whole step", note: "weighted average", cells: cells(stepAverage) },
];
