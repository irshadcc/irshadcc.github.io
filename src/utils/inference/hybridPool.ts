// vLLM's hybrid KV cache manager on a toy model: one pool of equal-sized blocks shared by one
// full-attention group and two sliding-window groups. A small port of KVCacheManager,
// HybridKVCacheCoordinator, FullAttentionManager, SlidingWindowManager and BlockPool at vLLM
// b0e21b3, plus the AlgoSteps figure that shows it. Block 0 is the null block.
import type {
	AlgoFigure,
	AlgoStep,
	Cell,
	GridPanel,
	Tone,
} from "../algorithms/algoScene";

export interface PoolConfig {
	/** Usable blocks (the null block is extra). */
	blocks: number;
	blockSize: number;
	window: number;
	/** One entry per KV cache group. */
	groups: ("full" | "sliding")[];
}

const NULL = 0;

export class HybridPool {
	cfg: PoolConfig;
	/** Free block ids, next to be used first. */
	free: number[];
	refs: number[];
	/** block id → "group|prefix" key while the block is in the prefix cache. */
	hash = new Map<number, string>();
	tables = new Map<string, number[][]>();

	constructor(cfg: PoolConfig) {
		this.cfg = cfg;
		this.free = Array.from({ length: cfg.blocks }, (_, i) => i + 1);
		this.refs = new Array(cfg.blocks + 1).fill(0);
	}

	private lookup(group: number, tokens: number[], block: number) {
		const key = this.key(group, tokens, block);
		for (const [id, k] of this.hash) if (k === key) return id;
		return undefined;
	}

	private key(group: number, tokens: number[], block: number) {
		return `${group}|${tokens.slice(0, (block + 1) * this.cfg.blockSize).join(",")}`;
	}

	private release(ids: number[]) {
		const first: number[] = [];
		const last: number[] = [];
		for (const id of ids) {
			if (id === NULL) continue;
			this.refs[id]--;
			if (this.refs[id] === 0) (this.hash.has(id) ? last : first).push(id);
		}
		this.free = [...first, ...this.free, ...last];
	}

	/** Longest cached prefix usable by every group: full left to right, sliding right to left. */
	findHit(tokens: number[]): { length: number; blocks: number[][] } {
		const { blockSize: B, window, groups } = this.cfg;
		const maxBlocks = Math.floor((tokens.length - 1) / B);
		let n = maxBlocks;
		groups.forEach((kind, g) => {
			if (kind !== "full") return;
			let i = 0;
			while (i < n && this.lookup(g, tokens, i) !== undefined) i++;
			n = i;
		});
		const need = Math.ceil((window - 1) / B);
		const sliding = groups.flatMap((kind, g) =>
			kind === "sliding" ? [g] : [],
		);
		if (sliding.length) {
			let run = 0;
			let end = 0;
			for (let i = n - 1; i >= 0; i--) {
				if (sliding.every((g) => this.lookup(g, tokens, i) !== undefined)) {
					run++;
					if (run === need || i === 0) {
						end = i + run;
						break;
					}
				} else run = 0;
			}
			n = end;
		}
		const firstSliding = Math.max(0, n - need);
		const blocks = groups.map((kind, g) =>
			Array.from({ length: n }, (_, i) =>
				kind === "sliding" && i < firstSliding
					? NULL
					: (this.lookup(g, tokens, i) as number),
			),
		);
		return { length: n * B, blocks };
	}

	/** Blocks for tokens[computed .. total); false (and no change to the tables) if they do not fit. */
	allocate(
		id: string,
		tokens: number[],
		computed: number,
		total: number,
		hit?: number[][],
	): boolean {
		const { blockSize: B, window, groups } = this.cfg;
		const existing = this.tables.get(id);
		if (existing)
			groups.forEach((kind, g) => {
				if (kind !== "sliding") return;
				const skip = Math.floor(Math.max(0, computed - window + 1) / B);
				const freed: number[] = [];
				for (let i = Math.min(skip, existing[g].length) - 1; i >= 0; i--) {
					if (existing[g][i] === NULL) break;
					freed.push(existing[g][i]);
					existing[g][i] = NULL;
				}
				this.release(freed);
			});
		const base = existing ?? hit ?? groups.map(() => []);
		const want = Math.ceil(total / B);
		const revived = existing
			? 0
			: base.flat().filter((b) => b !== NULL && this.refs[b] === 0).length;
		const fresh = base.reduce((s, t) => s + Math.max(0, want - t.length), 0);
		if (fresh + revived > this.free.length) return false;
		const table = base.map((t) => [...t]);
		if (!existing)
			for (const b of table.flat())
				if (b !== NULL) {
					if (this.refs[b] === 0) this.free = this.free.filter((x) => x !== b);
					this.refs[b]++;
				}
		for (const t of table)
			while (t.length < want) {
				const b = this.free.shift() as number;
				this.hash.delete(b);
				this.refs[b] = 1;
				t.push(b);
			}
		this.tables.set(id, table);
		const full = Math.floor(Math.min(total, tokens.length) / B);
		table.forEach((t, g) => {
			for (let i = 0; i < full; i++)
				if (t[i] !== NULL && !this.hash.has(t[i]))
					this.hash.set(t[i], this.key(g, tokens, i));
		});
		return true;
	}

	finish(id: string) {
		for (const t of this.tables.get(id) ?? []) this.release([...t].reverse());
		this.tables.delete(id);
	}
}

const cell = (t: string | number, tone: Tone = ""): Cell => ({ t, tone });

export function hybridPoolFigure(): AlgoFigure {
	const cfg: PoolConfig = {
		blocks: 16,
		blockSize: 4,
		window: 8,
		groups: ["full", "sliding", "sliding"],
	};
	const names = ["full", "slide 1", "slide 2"];
	const pool = new HybridPool(cfg);
	const a = Array.from({ length: 16 }, (_, i) => i);
	const b = [...a.slice(0, 12), 50, 51];
	const steps: AlgoStep[] = [];
	let before = new Set<number>();
	const inUse = () =>
		new Set([...pool.tables.values()].flat(2).filter((x) => x !== NULL));

	const snap = (label: string, note: string) => {
		const now = inUse();
		const owner = new Map<number, string>();
		for (const [id, t] of pool.tables)
			for (const x of t.flat())
				if (x !== NULL) owner.set(x, (owner.get(x) ?? "") + id);
		const tone = (x: number): Tone =>
			now.has(x)
				? before.has(x)
					? "good"
					: "hot"
				: pool.hash.has(x)
					? "accent"
					: "dim";
		const ids = Array.from({ length: cfg.blocks }, (_, i) => i + 1);
		const poolPanel: GridPanel = {
			kind: "grid",
			title: `the pool: ${now.size} blocks in use, ${pool.free.length} free`,
			colHeads: ids,
			cells: [
				ids.map((x) =>
					cell(owner.get(x) ?? (pool.hash.has(x) ? "·" : ""), tone(x)),
				),
			],
			cellW: 32,
		};
		const rows: string[] = [];
		const cells: Cell[][] = [];
		for (const id of ["A", "B"]) {
			const t = pool.tables.get(id);
			names.forEach((name, g) => {
				rows.push(`${id} ${name}`);
				cells.push(
					Array.from({ length: 5 }, (_, i) => {
						const x = t?.[g][i];
						if (x === undefined) return null;
						return x === NULL ? cell("∅", "dim") : cell(x, tone(x));
					}),
				);
			});
		}
		const tables: GridPanel = {
			kind: "grid",
			title: "block tables: one per request and group",
			colHeads: ["0–3", "4–7", "8–11", "12–15", "16–19"],
			rowHeads: rows,
			cells,
			cellW: 48,
		};
		steps.push({ label, note, panels: [poolPanel, tables] });
		before = now;
	};

	const must = (ok: boolean) => {
		if (!ok) throw new Error("hybridPool: allocation failed");
	};
	must(pool.allocate("A", a, 0, 16));
	snap(
		"A prefills",
		"A's 16-token prompt runs in one step. That step needs every prompt token's KV, so each of the three groups gets 4 blocks: 12 of the 16.",
	);
	const a2 = [...a, 100];
	must(pool.allocate("A", a2, 16, 17));
	snap(
		"A decodes",
		"Before A's next token, the sliding groups drop what no later token can attend to: 16 − 8 + 1 = 9 tokens, so 2 whole blocks each. Their table entries become ∅ (the null block). The 4 blocks go back to the one pool but stay cached (marked ·). Then every group takes 1 new block.",
	);
	const hit = pool.findHit(b);
	must(pool.allocate("B", b, hit.length, 14, hit.blocks));
	snap(
		"B hits the cache",
		`B shares A's first 12 tokens. The full group needs all 3 blocks cached; a sliding group needs only the last 2, so its block 0 is ∅. That is a ${hit.length}-token hit. For its last 2 tokens B takes blocks 16, 5 and 9: 5 and 9 held sliding-window KV a moment ago, and 5 could just as well have gone to the full group. All 16 blocks are in use.`,
	);
	pool.finish("A");
	snap(
		"A finishes",
		"A's blocks return to the pool, except the 7 that B also uses. Blocks 4, 8 and 12 stay cached for the next request with A's prompt; 13, 14 and 15 were never full, so they have no hash and are reused first.",
	);
	return {
		title:
			"One pool of 16 blocks for a full-attention group and two sliding-window groups (block size 4, window 8)",
		steps,
	};
}
