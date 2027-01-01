// Covering a SelectionDAG with instructions: the data behind TilingSteps.astro.
//
// Instruction selection visits the DAG from its root towards its inputs. At each node that nothing
// has covered yet it picks one instruction pattern, and that pattern swallows the node plus some of
// the nodes above it. A figure is the DAG's dump and, in the order the selector chose them, the
// instructions with the node ids each one covers.
import { type Dag, parseDag } from "./selectionDag";

export interface TileCandidate {
	/** The TableGen source pattern. */
	pattern: string;
	/** Machine instruction it would produce. */
	inst: string;
	/** Pattern complexity from the generated matcher table. */
	score: number;
	chosen?: boolean;
}

export interface TileStep {
	/** Short name for the timeline. */
	label: string;
	/** Node the selector is looking at. */
	root: string;
	/** Every node the instruction covers, constants included (c0, c1, ... in dump order). */
	covers: string[];
	inst: string;
	asm: string;
	/** Patterns that matched the root here, best first. */
	candidates?: TileCandidate[];
	note: string;
}

export interface TileFigure {
	dump: string;
	intro: string;
	steps: TileStep[];
}

/** Nodes that need no instruction: block inputs, physical-register copies and chain bookkeeping. */
const FREE = new Set(["EntryToken", "CopyFromReg", "CopyToReg", "TokenFactor"]);

/** Node id -> index of the step that covers it. */
export function tileOf(fig: TileFigure): Map<string, number> {
	const out = new Map<string, number>();
	fig.steps.forEach((s, i) => {
		for (const id of s.covers) out.set(id, i);
	});
	return out;
}

/** Problems with a figure's data; empty when the tiles cover the DAG exactly once. */
export function checkTiles(fig: TileFigure): string[] {
	const dag: Dag = parseDag(fig.dump);
	const ids = new Map(dag.nodes.map((n) => [n.id, n]));
	const seen = new Map<string, number>();
	const errors: string[] = [];
	fig.steps.forEach((s, i) => {
		if (!s.covers.includes(s.root)) errors.push(`${s.inst}: root not covered`);
		for (const id of s.covers) {
			if (!ids.has(id)) errors.push(`${s.inst}: no node ${id}`);
			if (seen.has(id)) errors.push(`${id} covered twice`);
			seen.set(id, i);
		}
		// Besides its root, a tile may only hold nodes that feed another node of the same tile.
		for (const id of s.covers) {
			if (id === s.root) continue;
			if (!dag.edges.some((e) => e.from === id && s.covers.includes(e.to)))
				errors.push(`${s.inst}: ${id} is not connected to the tile`);
		}
		const best = Math.max(0, ...(s.candidates ?? []).map((c) => c.score));
		if (s.candidates && s.candidates.find((c) => c.chosen)?.score !== best)
			errors.push(`${s.inst}: the chosen pattern is not the best one`);
	});
	for (const n of dag.nodes)
		if (!FREE.has(n.opcode) && !seen.has(n.id))
			errors.push(`${n.id} (${n.opcode}) is not covered`);
	return errors;
}
