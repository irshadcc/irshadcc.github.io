// Figure data for the Pathways post (src/content/posts/google-pathways.mdx): box diagrams of
// multi- vs single-controller execution, the Pathways architecture from the paper and the
// Pathways on Cloud deployment on GKE, and step-through sequence diagrams of the gang-scheduling
// deadlock and of elastic training. Paper facts are from Barham et al., "Pathways: Asynchronous
// Distributed Dataflow for ML" (MLSys 2022, arXiv:2203.12533). Cloud facts are from the Pathways
// on Cloud docs (read December 2026). pathwaysutils names were read from
// AI-Hypercomputer/pathways-utils at commit acb26c1 (16 December 2026); notes link to it.
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Message, Participant } from "../payments/sequence";

export const PWU_COMMIT = "acb26c192c04cd9850777e7ccdf438df5e730e09";
const BASE = `https://github.com/AI-Hypercomputer/pathways-utils/blob/${PWU_COMMIT}/`;

/** A link to a line of pathways-utils at the pinned commit, with the text in code font. */
export const pwu = (path: string, line: number, text: string) =>
	`<a href="${BASE}${path}#L${line}"><code>${text}</code></a>`;

const MGR = "pathwaysutils/elastic/manager.py";
const ELA = "pathwaysutils/elastic/elastic.py";

// ---------------------------------------------------------------------------------------------
// Multi-controller vs single-controller
// ---------------------------------------------------------------------------------------------

export const multiNodes: BoxNode[] = [0, 1, 2, 3].flatMap((i) => [
	{
		id: `p${i}`,
		label: "Python + JAX",
		sub: `host ${i}, same script`,
		col: i,
		row: 0,
		group: 1,
		note:
			i === 0
				? "In multi-controller JAX every host runs its own copy of the training script. Each copy sees only its local chips, <code>jax.process_index()</code> returns this host's number, and all copies must issue the same sequence of compiled programs in lockstep (SPMD)."
				: `Host ${i} runs the same script as host 0. It enqueues work on its own chips over PCIe, which is fast, but it can only take part in programs that every other host also issues.`,
	},
	{
		id: `t${i}`,
		label: "TPU chips",
		sub: `of host ${i}`,
		col: i,
		row: 1,
		group: 2,
		note: "The chips attached to one host. Collectives inside the program (all-reduce, all-gather) go chip to chip over ICI, the TPU interconnect, without involving any host.",
	},
]);

export const multiEdges: BoxEdge[] = [
	...[0, 1, 2, 3].map((i) => ({
		from: `p${i}`,
		to: `t${i}`,
		label: i === 0 ? "PCIe" : undefined,
	})),
	{ from: "t0", to: "t1", label: "ICI", both: true },
	{ from: "t1", to: "t2", both: true },
	{ from: "t2", to: "t3", both: true },
];

export const singleNodes: BoxNode[] = [
	{
		id: "client",
		label: "One Python client",
		sub: "jax.process_index() == 0",
		col: 1,
		row: 0,
		w: 2,
		group: 1,
		note: "A single program sees every chip of every slice as one set of devices. It can place different computations on different subsets of devices (MPMD), run a pipeline or share chips with other programs, because one place decides what runs where. The price is that every launch crosses the data-centre network.",
	},
	...[0, 1, 2, 3].flatMap((i) => [
		{
			id: `h${i}`,
			label: "Executor",
			sub: `host ${i}`,
			col: i,
			row: 1,
			group: 2,
			note: "A host runs no user Python. Its executor receives work from the client over DCN, allocates buffers in HBM, launches compiled functions on its chips and moves data to other hosts.",
		},
		{
			id: `u${i}`,
			label: "TPU chips",
			sub: `of host ${i}`,
			col: i,
			row: 2,
			group: 3,
			note: "The same chips and the same ICI links as before. Collectives inside a compiled function still run over ICI.",
		},
	]),
];

export const singleEdges: BoxEdge[] = [
	...[0, 1, 2, 3].map((i) => ({
		from: "client",
		to: `h${i}`,
		label: i === 0 ? "DCN" : undefined,
	})),
	...[0, 1, 2, 3].map((i) => ({
		from: `h${i}`,
		to: `u${i}`,
		label: i === 0 ? "PCIe" : undefined,
	})),
	{ from: "u0", to: "u1", label: "ICI", both: true },
	{ from: "u1", to: "u2", both: true },
	{ from: "u2", to: "u3", both: true },
];

// ---------------------------------------------------------------------------------------------
// The architecture in the paper
// ---------------------------------------------------------------------------------------------

const island = (k: "A" | "B", c: number): BoxNode[] => [
	{
		id: `isl${k}`,
		label: `Island ${k}`,
		col: c,
		row: 1,
		w: 2,
		h: 3,
		group: -1,
	},
	{
		id: `sch${k}`,
		label: "Gang scheduler",
		sub: "one per island",
		col: c,
		row: 1,
		w: 2,
		group: 4,
		note: "A centralized scheduler per island decides the order in which computations run on its devices, across all programs and clients. Every device of a gang-scheduled computation sees the same order, which avoids the deadlock shown later in the post. The paper's implementation is FIFO and works at millisecond time scales.",
	},
	...[0, 1].map((j) => ({
		id: `host${k}${j}`,
		label: "Host executor",
		sub: "+ sharded object store",
		col: c + j,
		row: 2,
		group: 2,
		note: "Each host enqueues the compiled functions it is given, with <em>futures</em> of their input buffers as arguments, and keeps an object store that tracks the buffers in its accelerators' HBM. Objects are referred to by opaque handles and tagged with the program that owns them, so they can be moved and garbage-collected if a client fails. A computation that cannot get HBM is held back (back-pressure).",
	})),
	{
		id: `tpu${k}`,
		label: "Accelerators",
		sub: "linked by ICI",
		col: c,
		row: 3,
		w: 2,
		group: 3,
		note: "An <strong>island</strong> is a set of accelerators joined by a fast interconnect (ICI for TPUs). On TPU an island can hold thousands of chips attached to hundreds of hosts. Islands are linked to each other only through hosts and the data-centre network.",
	},
];

export const archNodes: BoxNode[] = [
	{
		id: "pclient",
		label: "Client",
		sub: "JAX program + Pathways client",
		col: 1,
		row: 0,
		w: 2,
		group: 1,
		note: "The user's Python process. It asks for virtual devices, registers compiled functions and traces the program into Pathways' intermediate representation (a custom MLIR dialect) with no physical device locations in it. It then lowers that program to physical devices and caches the result until the device mapping changes. A <em>sharded buffer</em> abstraction lets it track one logical buffer spread over many devices with one reference count instead of one per shard.",
	},
	{
		id: "rm",
		label: "Resource manager",
		sub: "virtual → physical",
		col: 3,
		row: 0,
		group: 5,
		note: "One central resource manager owns every device of every island. A client asks it for a <em>virtual slice</em> of a given shape (a 2D or 3D mesh, optionally constrained by device type, location or interconnect topology), and it maps that slice to physical devices. The first implementation maps one virtual device to one physical device and balances load with a simple heuristic; devices can be added and removed while it runs.",
	},
	...island("A", 0),
	...island("B", 2),
];

export const archEdges: BoxEdge[] = [
	{ from: "pclient", to: "rm", label: "slices", both: true },
	{ from: "pclient", to: "schA", label: "program" },
	{ from: "pclient", to: "schB" },
	{ from: "schA", to: "hostA0", label: "order" },
	{ from: "schA", to: "hostA1" },
	{ from: "schB", to: "hostB0" },
	{ from: "schB", to: "hostB1" },
	{ from: "hostA0", to: "tpuA" },
	{ from: "hostA1", to: "tpuA" },
	{ from: "hostB0", to: "tpuB" },
	{ from: "hostB1", to: "tpuB" },
	{ from: "hostA1", to: "hostB0", label: "DCN", both: true, dashed: true },
];

// ---------------------------------------------------------------------------------------------
// Gang scheduling and the deadlock it prevents
// ---------------------------------------------------------------------------------------------

export const gangParticipants: Participant[] = [
	{ id: "P", label: "Program P", sub: "client 1" },
	{ id: "T0", label: "TPU 0" },
	{ id: "S", label: "Island scheduler" },
	{ id: "T1", label: "TPU 1" },
	{ id: "Q", label: "Program Q", sub: "client 2" },
];

export const gangMessages: Message[] = [
	{
		from: "P",
		to: "T0",
		label: "P: shard 0 of all-reduce",
		step: "P on TPU 0",
		phase: "No shared order",
		note: "Programs P and Q are each one compiled function that runs on TPU 0 and TPU 1 together and contains an all-reduce. P's shard reaches TPU 0 first. TPU 0 starts it and waits inside the all-reduce for TPU 1's half. A TPU runs one kernel at a time and cannot preempt it.",
	},
	{
		from: "Q",
		to: "T1",
		label: "Q: shard 1 of all-reduce",
		step: "Q on TPU 1",
		note: "On TPU 1, Q's shard happens to arrive first. TPU 1 starts Q and waits for TPU 0's half of Q.",
	},
	{
		from: "Q",
		to: "T0",
		label: "Q: shard 0 (queued behind P)",
		step: "Q queued",
		tone: 2,
		note: "Q's shard for TPU 0 queues behind P, which cannot finish until TPU 1 joins P.",
	},
	{
		from: "P",
		to: "T1",
		label: "P: shard 1 (queued behind Q)",
		step: "deadlock",
		tone: 2,
		note: "P's shard for TPU 1 queues behind Q. Each TPU now waits for a computation that is stuck behind the other: <strong>deadlock</strong>. TensorFlow v1 could order work inside one program with control edges, but with no central scheduler it had no way to order work across programs.",
	},
	{
		from: "P",
		to: "S",
		label: "run P on {0, 1}",
		step: "P asks",
		phase: "One scheduler per island",
		note: "In Pathways, the work of every program that runs on an island goes through that island's scheduler.",
	},
	{
		from: "Q",
		to: "S",
		label: "run Q on {0, 1}",
		step: "Q asks",
		note: "Q asks too. The arrival order at the scheduler does not matter; what matters is that one place picks an order.",
	},
	{
		from: "S",
		to: "T0",
		label: "P, then Q",
		step: "order TPU 0",
		tone: 1,
		note: "The scheduler gives TPU 0 the order P, then Q.",
	},
	{
		from: "S",
		to: "T1",
		label: "P, then Q",
		step: "order TPU 1",
		tone: 1,
		note: "TPU 1 gets the same order. Both TPUs run P's all-reduce together, then Q's. Because the order is consistent, the scheduler can also interleave programs from many clients on the same chips (time-multiplexing) without risk of deadlock.",
	},
];

// ---------------------------------------------------------------------------------------------
// Pathways on Cloud on GKE
// ---------------------------------------------------------------------------------------------

export const gkeNodes: BoxNode[] = [
	{
		id: "user",
		label: "Your JAX program",
		sub: "JAX_PLATFORMS=proxy",
		col: 0,
		row: 0,
		group: 1,
		note: "The single controller. In batch mode it is a container in the <code>pathways-head</code> pod; in interactive mode it is a notebook, a terminal or a separate VM that reaches the proxy through <code>kubectl port-forward</code>, Cloud DNS or an internal load balancer. <code>pathwaysutils.initialize()</code> registers JAX's IFRT proxy client as the <code>proxy</code> backend, so <code>jax.devices()</code> lists every chip of every slice.",
	},
	{
		id: "head",
		label: "pathways-head pod (CPU node pool)",
		col: 1,
		row: 0,
		w: 2,
		group: -1,
	},
	{
		id: "proxy",
		label: "pathways-proxy",
		sub: "IFRT proxy, port 29000",
		col: 1,
		row: 0,
		group: 4,
		note: "A gRPC server on port 29000 that receives the client's IFRT requests and forwards them to the Pathways client embedded in it. XLA flags for your program are set on this container. The docs recommend a large CPU machine for the head, at least <code>n2-standard-64</code>.",
	},
	{
		id: "prm",
		label: "pathways-rm",
		sub: "resource manager, 29001",
		col: 2,
		row: 0,
		group: 5,
		note: "The resource manager: it tracks the TPU slices and the health of their workers, schedules work and runs the compilation service. <code>--gcs_scratch_location</code> gives it a Cloud Storage path for temporary files and the persistent compilation cache.",
	},
	{
		id: "gcs",
		label: "Cloud Storage",
		sub: "scratch + compile cache",
		col: 3,
		row: 0,
		group: 0,
		note: "Without a bucket the compilation cache lives only in memory. With one, compiled programs survive restarts, and suspend-resume can write the workload's state there on a preemption notice.",
	},
	{ id: "sl0", label: "TPU slice 0", col: 0, row: 1, w: 2, group: -1 },
	{ id: "sl1", label: "TPU slice 1", col: 2, row: 1, w: 2, group: -1 },
	...[0, 1, 2, 3].map((i) => ({
		id: `wk${i}`,
		label: "pathways-worker",
		sub: `TPU VM ${i % 2}`,
		col: i,
		row: 1,
		group: 2,
		note: "One worker pod per TPU VM, requesting <code>google.com/tpu</code> resources and pointed at the resource manager. It runs the compiled programs on its chips. An optional colocated Python sidecar in the same pod runs host-side Python (data loading, checkpointing) next to the chips instead of on the head node.",
	})),
];

export const gkeEdges: BoxEdge[] = [
	{ from: "user", to: "proxy", label: "gRPC" },
	{ from: "proxy", to: "prm", both: true },
	{ from: "prm", to: "gcs" },
	{ from: "prm", to: "wk1", both: true, dashed: true },
	{ from: "prm", to: "wk2", both: true, dashed: true },
];

// ---------------------------------------------------------------------------------------------
// Elastic training with pathwaysutils
// ---------------------------------------------------------------------------------------------

export const elasticParticipants: Participant[] = [
	{ id: "loop", label: "Training loop", sub: "@elastic_retry" },
	{ id: "mgr", label: "Manager", sub: "pathwaysutils.elastic" },
	{ id: "pw", label: "Pathways", sub: "proxy + resource manager" },
	{ id: "s0", label: "Slice 0", sub: "8 chips" },
	{ id: "s1", label: "Slice 1", sub: "8 chips" },
];

export const elasticMessages: Message[] = [
	{
		from: "loop",
		to: "mgr",
		label: "wait_for_slices(1)",
		step: "wait",
		phase: "Start",
		note: `The whole training loop is wrapped in ${pwu(MGR, 278, "Manager.elastic_retry")} with <code>minimum_slice_count=1</code>. Before each attempt it calls ${pwu(MGR, 377, "elastic.wait_for_slices")}, which blocks until at least that many slices pass a health check.`,
	},
	{
		from: "mgr",
		to: "s0",
		label: "probe: psum(99 + 1)",
		step: "probe",
		note: `The health check (${pwu(ELA, 55, "_slice_health_psum")}) runs a tiny program on each slice: every chip adds 1 to 99, and a <code>psum</code> adds the results over the slice. It is sent to slice 1 as well.`,
	},
	{
		from: "s0",
		to: "mgr",
		label: "800 = 8 × 100",
		step: "healthy",
		reply: true,
		tone: 1,
		note: "A healthy slice of 8 chips returns 8 × 100 = 800, the value the checker expects. Both slices answer, so the active set is {0, 1}.",
	},
	{
		from: "loop",
		to: "pw",
		label: "train on mesh over slices {0, 1}",
		step: "train",
		note: "The loop builds its mesh from <code>manager.active_devices</code> and trains. The docs pair this with Orbax's in-memory <code>Snapshotter</code>, which copies the replicated training state to pinned host memory on each slice every few steps.",
	},
	{
		from: "s1",
		to: "pw",
		label: "slice 1 fails",
		step: "failure",
		phase: "A slice fails",
		lost: true,
		tone: 2,
		note: "A chip or host of slice 1 fails. Pathways takes the slice out of the job; the client process keeps running.",
	},
	{
		from: "pw",
		to: "loop",
		label: "JaxRuntimeError (DATA_LOSS)",
		step: "error",
		reply: true,
		tone: 2,
		note: `The next operation that touches slice 1 raises <code>jax.errors.JaxRuntimeError</code>. ${pwu(ELA, 308, "is_error_due_to_slice_down")} treats a <code>DATA_LOSS</code> error as a slice failure; <code>DEADLINE_EXCEEDED</code>, <code>NOT_FOUND</code>, <code>INTERNAL</code> and lost sidecar sessions are treated the same way with a warning. Any other error is re-raised.`,
	},
	{
		from: "loop",
		to: "mgr",
		label: "wait_for_slices(1) → {0}",
		step: "shrink",
		note: "The decorator runs the user's <code>on_elastic_event_callback</code>, asks the retry policy whether to go on, and waits for slices again. Only slice 0 passes the probe, which is enough because <code>minimum_slice_count=1</code>. This is <em>replica resize</em>; with the minimum equal to the slice count the loop would instead pause until slice 1 came back.",
	},
	{
		from: "loop",
		to: "pw",
		label: "rebuild mesh, restore, train on {0}",
		step: "resume",
		tone: 1,
		note: `The function runs again from the top: it rebuilds the mesh over slice 0, restores the latest snapshot from host memory (resharded onto the smaller mesh, no remote storage read) and continues. Per-slice quantities shrink with ${pwu(MGR, 209, "scale_by_active_slices")}: a global batch of 256 becomes 256 × 1 / 2 = 128.`,
	},
	{
		from: "mgr",
		to: "s1",
		label: "background probe (every 10 s)",
		step: "monitor",
		phase: "The slice comes back",
		note: `While the loop runs, a monitor thread (${pwu(MGR, 226, "_check_inactive_slices")}) probes the inactive slices every <code>poll_interval</code> seconds (10 by default).`,
	},
	{
		from: "s1",
		to: "mgr",
		label: "800",
		step: "repaired",
		reply: true,
		tone: 1,
		note: "Slice 1 has been repaired and answers correctly, so the manager adds it to <code>available_inactive_slices</code>. It does not interrupt the loop by itself.",
	},
	{
		from: "loop",
		to: "mgr",
		label: "raise ScaleUpSignalError",
		step: "scale up",
		note: `At a step boundary the loop sees that <code>available_inactive_slices</code> is not empty and raises ${pwu(MGR, 39, "ScaleUpSignalError")}. The decorator catches it like a failure, waits for slices, now finds {0, 1}, and reruns the function.`,
	},
	{
		from: "loop",
		to: "pw",
		label: "train on mesh over slices {0, 1}",
		step: "train",
		tone: 1,
		note: "The loop restores the snapshot onto the full mesh and trains on both slices again. Through the whole episode the client process never restarted and no job was resubmitted.",
	},
];
