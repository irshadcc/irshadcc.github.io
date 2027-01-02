// vLLM's async scheduling with speculative decoding, for one request: the scheduler's counters on
// the CPU beside the model runner's counter on the GPU, and the AlgoSteps figure that shows them.
// The rules follow vLLM b0e21b3: Scheduler.schedule() / _update_after_schedule() /
// update_from_output(), AsyncScheduler._update_after_schedule(), and the GPU kernels
// _prepare_pos_seq_lens_kernel and _post_update_kernel (Model Runner V2).
import type {
	AlgoFigure,
	AlgoStep,
	Cell,
	GridPanel,
	Tone,
} from "../algorithms/algoScene";

/** One forward pass: the positions the CPU planned for and the ones the GPU used. */
export interface SpecPass {
	n: number;
	/** Tokens in the request's query: the prompt, or 1 sampled + k draft tokens. */
	len: number;
	planned: number;
	actual: number;
	accepted: number;
	rejected: number;
}

export interface CpuState {
	/** Token ids the scheduler has received (prompt + output). */
	tokens: number;
	placeholders: number;
	computed: number;
}

export interface SpecEvent {
	kind: "schedule" | "result";
	n: number;
	cpu: CpuState;
	/** num_computed_tokens on the GPU once every finished pass has been applied. */
	gpuComputed: number;
	passes: SpecPass[];
}

/** Run passes 0..accepts.length; pass 0 is the prefill, pass i accepts accepts[i - 1] drafts. */
export function simulateAsyncSpec(
	prompt: number,
	k: number,
	accepts: number[],
): SpecEvent[] {
	const cpu: CpuState = { tokens: prompt, placeholders: 0, computed: 0 };
	let gpu = 0;
	let spec = 0;
	const passes: SpecPass[] = [];
	const events: SpecEvent[] = [];
	const log = (kind: SpecEvent["kind"], n: number) =>
		events.push({
			kind,
			n,
			cpu: { ...cpu },
			gpuComputed: gpu,
			passes: passes.map((p) => ({ ...p })),
		});
	const schedule = (n: number) => {
		const len = cpu.tokens + spec + cpu.placeholders - cpu.computed;
		const accepted = n === 0 ? 0 : Math.min(accepts[n - 1], k);
		const p: SpecPass = {
			n,
			len,
			planned: cpu.computed,
			actual: -1,
			accepted,
			rejected: n === 0 ? 0 : k - accepted,
		};
		passes.push(p);
		cpu.computed += len;
		cpu.placeholders += 1 + spec;
		spec = k;
	};
	const start = (n: number) => {
		passes[n].actual = gpu;
	};
	const finish = (n: number) => {
		gpu += passes[n].len - passes[n].rejected;
	};
	const update = (n: number) => {
		const { accepted, rejected } = passes[n];
		cpu.computed -= rejected;
		cpu.placeholders -= rejected;
		cpu.tokens += accepted + 1;
		cpu.placeholders -= accepted + 1;
	};
	schedule(0);
	start(0);
	log("schedule", 0);
	for (let n = 0; n < accepts.length; n++) {
		schedule(n + 1);
		log("schedule", n + 1);
		finish(n);
		start(n + 1);
		update(n);
		log("result", n);
	}
	return events;
}

const cell = (t: string | number, tone: Tone = ""): Cell => ({ t, tone });
const range = (p: number, len: number) =>
	len === 1 ? `${p}` : `${p}–${p + len - 1}`;

export function asyncSpecFigure(
	prompt = 5,
	k = 3,
	accepts = [1, 3, 0, 2],
): AlgoFigure {
	const events = simulateAsyncSpec(prompt, k, accepts);
	const width = Math.max(...events.map((e) => e.cpu.computed));
	const heads = Array.from({ length: width }, (_, i) => i);

	const steps: AlgoStep[] = events.map((e) => {
		const newest = e.passes[e.passes.length - 1];
		const running = e.passes.filter(
			(p) =>
				p.actual >= 0 && (e.kind === "schedule" ? p.n >= e.n - 1 : p.n > e.n),
		);
		const isRunning = (p: SpecPass) => running.includes(p);

		// CPU row: what the scheduler believes has been, or will be, computed.
		const cpuRow: Cell[] = heads.map((i) => {
			if (i >= newest.planned && i < newest.planned + newest.len)
				return cell(newest.n, "hot");
			return i < e.cpu.computed ? cell("", "good") : cell("", "dim");
		});
		// GPU row: KV written by finished passes, then by the running one.
		const gpuRow: Cell[] = heads.map(() => cell("", "dim"));
		for (const p of e.passes) {
			if (p.actual < 0) continue;
			for (let j = 0; j < p.len; j++) {
				const i = p.actual + j;
				if (isRunning(p)) gpuRow[i] = cell(p.n, "hot");
				else if (j < p.len - p.rejected) gpuRow[i] = cell(p.n, "good");
				else gpuRow[i] = cell("✗", "bad");
			}
		}
		const grid: GridPanel = {
			kind: "grid",
			title: "KV positions of the request (number = step that computes them)",
			colHeads: heads,
			rowHeads: ["CPU plan", "GPU"],
			cells: [cpuRow, gpuRow],
			cellW: 27,
		};
		const table: GridPanel = {
			kind: "grid",
			title: "counters",
			colHeads: [
				"known tokens",
				"placeholders",
				"computed (CPU)",
				"computed (GPU)",
			],
			cells: [
				[
					cell(e.cpu.tokens),
					cell(e.cpu.placeholders),
					cell(e.cpu.computed, "accent"),
					cell(e.gpuComputed, "accent"),
				],
			],
		};

		let label: string;
		let note: string;
		if (e.kind === "schedule") {
			const p = e.passes[e.n];
			label = `plan ${e.n}`;
			if (e.n === 0)
				note = `The scheduler plans step 0: the ${prompt} prompt tokens, positions ${range(0, prompt)}. The GPU starts on them.`;
			else if (e.n === 1)
				note = `Step 0 is still running, so its token is unknown. The scheduler plans step 1 anyway: 1 sampled token and ${k} drafts, all placeholders, at positions ${range(p.planned, p.len)}.`;
			else
				note = `Step ${e.n - 1} is still running. The scheduler assumes that all ${k} of its drafts will be accepted and plans step ${e.n} for positions ${range(p.planned, p.len)}.`;
		} else {
			const p = e.passes[e.n];
			const next = e.passes[e.n + 1];
			label = `result ${e.n}`;
			const shift = next.planned - next.actual;
			const where = shift
				? `The GPU reads its own counter, so step ${next.n} runs at positions ${range(next.actual, next.len)}, not the planned ${range(next.planned, next.len)}, and overwrites the rejected KV.`
				: `Nothing was rejected, so step ${next.n} runs exactly where it was planned, at positions ${range(next.actual, next.len)}.`;
			note =
				e.n === 0
					? `Step 0 sampled the first token and the drafter proposed ${k} more, all on the GPU. Step ${next.n} picks them up there and runs at positions ${range(next.actual, next.len)}. The CPU receives the token.`
					: `Step ${e.n} accepted ${p.accepted} of ${k} drafts. ${where}${p.rejected ? ` The CPU then takes ${p.rejected} off its own count.` : ""}`;
		}
		return { label, note, panels: [grid, table] };
	});
	return {
		title: `Async scheduling with ${k} draft tokens: the plan on the CPU, the positions on the GPU`,
		steps,
	};
}
