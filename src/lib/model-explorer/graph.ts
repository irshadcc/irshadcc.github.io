// From an FX graph to what the graph view draws: cards for ops, nested boxes for modules,
// wires for tensors, laid out top to bottom with dagre.
//
// 1. Shape plumbing is dropped: nodes whose output is not a tensor (x.shape, shape[0]) only feed
//    view/reshape sizes, and drawing them hides the data flow.
// 2. A collapsed module becomes one card. Every node inside it is owned by that card, so wires
//    into and out of the module end on the card and wires inside it disappear.
// 3. Each expanded module that holds something visible is a box (list containers such as
//    ModuleList are not: their children sit in the list's parent). Boxes are laid out
//    innermost first, each by its own dagre run (see layoutHierarchy), so they stay compact.
//
// Pure functions: no DOM, so the layout can be checked from node.

import { graphlib, layout } from "@dagrejs/dagre";
import type { FxGraph, FxModule, FxNode, FxShape } from "./api";

export type ItemKind =
	| "op"
	| "circle"
	| "module"
	| "input"
	| "output"
	| "param";

/** Colour role of a card, see ROLE_COLOURS in render. */
export type Role =
	| "weight"
	| "norm"
	| "activation"
	| "elementwise"
	| "shape"
	| "attention"
	| "param"
	| "io"
	| "module";

export interface Item {
	id: string;
	kind: ItemKind;
	role: Role;
	title: string;
	subtitle: string;
	/** The FX node, for op / input / output / param items. */
	node?: FxNode;
	/** The module, for a collapsed module's card. */
	module?: FxModule;
	/** Box the item sits in ("" = top level). */
	parent: string;
	/** Parameters the item reads (all of a collapsed module's). */
	params: string[];
	x: number;
	y: number;
	w: number;
	h: number;
}

export interface Box {
	path: string;
	cls: string;
	name: string;
	role: BoxRole;
	numParams: number;
	depth: number;
	x: number;
	y: number;
	w: number;
	h: number;
}

export type BoxRole = "attention" | "mlp" | "norm" | "block" | "list" | "other";

export interface Wire {
	from: string;
	to: string;
	/** FX node whose tensor the wire carries. */
	tensor: string;
	shape: FxShape;
	points: { x: number; y: number }[];
}

export interface GraphView {
	items: Item[];
	boxes: Box[];
	wires: Wire[];
	width: number;
	height: number;
	/** FX node name → id of the item that owns it (itself, or a collapsed module's card). */
	owner: Map<string, string>;
}

const CHAR_W = 7.2;
const CARD_H = 36;
const CIRCLE = 24;
const PILL_H = 26;

const FUNC_ROLES: Record<string, Role> = {
	relu: "activation",
	tanh: "activation",
	sigmoid: "activation",
	silu: "activation",
	gelu: "activation",
	softmax: "attention",
	log_softmax: "activation",
	max_pool2d: "shape",
	avg_pool2d: "shape",
	matmul: "attention",
	"@": "attention",
	view: "shape",
	reshape: "shape",
	transpose: "shape",
	permute: "shape",
	flatten: "shape",
	contiguous: "shape",
	unsqueeze: "shape",
	squeeze: "shape",
	expand: "shape",
	cat: "shape",
	pow: "norm",
	mean: "norm",
	rsqrt: "norm",
	sqrt: "norm",
	layer_norm: "norm",
};

const CIRCLE_LABELS = new Set(["+", "×", "−", "÷"]);

export function boxRole(cls: string): BoxRole {
	if (/attn|attention/i.test(cls)) return "attention";
	if (/mlp|glu|feedforward|ffn/i.test(cls)) return "mlp";
	if (/norm/i.test(cls)) return "norm";
	if (/list|sequential|dict/i.test(cls)) return "list";
	if (/layer|block/i.test(cls)) return "block";
	return "other";
}

export function shapeText(s: FxShape): string {
	if (!s) return "";
	if (s.length && Array.isArray(s[0]))
		return `(${(s as FxShape[]).map(shapeText).join(", ")})`;
	return `[${(s as number[]).join(",")}]`;
}

function lastSegment(path: string): string {
	const i = path.lastIndexOf(".");
	return i < 0 ? path : path.slice(i + 1);
}

/** Ancestors of a module path, outermost first, including the path: "a.b" → ["a", "a.b"]. */
export function ancestors(path: string): string[] {
	if (!path) return [];
	const parts = path.split(".");
	return parts.map((_, i) => parts.slice(0, i + 1).join("."));
}

function isPlumbing(n: FxNode): boolean {
	return (
		(n.op === "call_function" || n.op === "call_method") && n.shape === null
	);
}

function describe(
	n: FxNode,
	modules: Map<string, FxModule>,
): Pick<Item, "kind" | "role" | "title" | "subtitle"> {
	const shape = shapeText(n.shape);
	switch (n.op) {
		case "placeholder":
			return { kind: "input", role: "io", title: n.name, subtitle: shape };
		case "output":
			return { kind: "output", role: "io", title: "output", subtitle: "" };
		case "get_attr":
			return {
				kind: "param",
				role: "param",
				title: lastSegment(n.target),
				subtitle: `param ${shape}`,
			};
		case "call_module": {
			const cls = modules.get(n.module ?? "")?.cls ?? n.label;
			const role: Role = /norm/i.test(cls)
				? "norm"
				: /relu|tanh|gelu|silu|sigmoid|softmax/i.test(cls)
					? "activation"
					: /pool|flatten|dropout/i.test(cls)
						? "shape"
						: "weight";
			return {
				kind: "op",
				role,
				title: lastSegment(n.module ?? n.target),
				subtitle: `${cls} ${shape}`,
			};
		}
		default: {
			if (CIRCLE_LABELS.has(n.label))
				return {
					kind: "circle",
					role: "elementwise",
					title: n.label,
					subtitle: shape,
				};
			const title = n.label === "@" ? "matmul" : n.label;
			return {
				kind: "op",
				role: FUNC_ROLES[n.label] ?? FUNC_ROLES[title] ?? "elementwise",
				title,
				subtitle: shape,
			};
		}
	}
}

function size(
	item: Pick<Item, "kind" | "title" | "subtitle">,
): [number, number] {
	if (item.kind === "circle") return [CIRCLE, CIRCLE];
	const chars = Math.max(item.title.length * 1.08, item.subtitle.length * 0.92);
	if (item.kind === "input" || item.kind === "output")
		return [Math.max(70, chars * CHAR_W + 26), PILL_H];
	return [Math.max(84, chars * CHAR_W + 28), CARD_H];
}

/** The outermost collapsed module among a node's enclosing modules, or null. */
function collapsedOwner(
	n: FxNode,
	collapsed: ReadonlySet<string>,
): string | null {
	const chain = ancestors(n.scope);
	if (n.module) chain.push(n.module);
	for (const p of chain) if (collapsed.has(p)) return p;
	return null;
}

export function buildView(
	graph: FxGraph,
	collapsed: ReadonlySet<string>,
): GraphView {
	const modules = new Map(graph.modules.map((m) => [m.path, m]));
	const byName = new Map(graph.nodes.map((n) => [n.name, n]));
	const owner = new Map<string, string>();
	const items = new Map<string, Item>();

	// List containers (ModuleList, Sequential) get no box: their children sit in the list's parent.
	const isList = (path: string) =>
		boxRole(modules.get(path)?.cls ?? "") === "list";
	const parentOfModule = (path: string): string => {
		let p = path.includes(".") ? path.slice(0, path.lastIndexOf(".")) : "";
		while (p && isList(p))
			p = p.includes(".") ? p.slice(0, p.lastIndexOf(".")) : "";
		return p;
	};
	const boxAncestors = (path: string) =>
		ancestors(path).filter((p) => !isList(p));

	for (const n of graph.nodes) {
		if (isPlumbing(n)) continue;
		const c = collapsedOwner(n, collapsed);
		if (c !== null) {
			const id = `m:${c}`;
			owner.set(n.name, id);
			let it = items.get(id);
			if (!it) {
				const mod = modules.get(c);
				const title = lastSegment(c);
				const subtitle = `${mod?.cls ?? "module"} · ${fmtCount(mod?.numParams ?? 0)} params`;
				it = {
					id,
					kind: "module",
					role: "module",
					title,
					subtitle,
					module: mod,
					parent: parentOfModule(c),
					params: [],
					x: 0,
					y: 0,
					w: 0,
					h: 0,
				};
				[it.w, it.h] = size(it);
				it.h = 40;
				items.set(id, it);
			}
			for (const p of n.params) if (!it.params.includes(p)) it.params.push(p);
			continue;
		}
		const d = describe(n, modules);
		const it: Item = {
			id: n.name,
			...d,
			node: n,
			parent: isList(n.scope) ? parentOfModule(n.scope) : n.scope,
			params: [...n.params],
			x: 0,
			y: 0,
			w: 0,
			h: 0,
		};
		[it.w, it.h] = size(it);
		items.set(n.name, it);
		owner.set(n.name, n.name);
	}

	// Wires: one per (owner of input, owner of reader), skipping self-loops.
	const wires = new Map<string, Wire>();
	for (const n of graph.nodes) {
		const to = owner.get(n.name);
		if (!to) continue;
		for (const inp of n.inputs) {
			const from = owner.get(inp);
			if (!from || from === to) continue;
			const key = `${from}→${to}`;
			if (!wires.has(key))
				wires.set(key, {
					from,
					to,
					tensor: inp,
					shape: byName.get(inp)?.shape ?? null,
					points: [],
				});
		}
	}

	// Boxes: every expanded module (not the root, not a list) that encloses a visible item.
	const boxPaths = new Set<string>();
	for (const it of items.values())
		for (const p of boxAncestors(it.parent)) boxPaths.add(p);

	const placed = layoutHierarchy(
		[...items.values()],
		[...wires.values()],
		boxPaths,
		parentOfModule,
		(p) => modules.get(p)?.cls ?? "",
	);
	const boxes: Box[] = [...boxPaths].map((p) => {
		const b = placed.boxes.get(p) ?? { x: 0, y: 0, w: 0, h: 0 };
		const mod = modules.get(p);
		return {
			path: p,
			cls: mod?.cls ?? "",
			name: lastSegment(p),
			role: boxRole(mod?.cls ?? ""),
			numParams: mod?.numParams ?? 0,
			depth: p.split(".").length,
			...b,
		};
	});
	boxes.sort((a, b) => a.depth - b.depth);
	return {
		items: [...items.values()],
		boxes,
		wires: [...wires.values()],
		width: placed.width,
		height: placed.height,
		owner,
	};
}

// ------------------------------------------------------------------------- layout

interface Pt {
	x: number;
	y: number;
}

interface ScopeLayout {
	/** Outer size of the box (for the root: of the whole drawing). */
	w: number;
	h: number;
	/** Child id → centre, relative to the scope's interior origin. */
	centre: Map<string, Pt>;
	/** "a→b" (child ids, or "in" / "out" ports) → wire points, relative to the interior. */
	routes: Map<string, Pt[]>;
}

const PAD_X = 12;
const PAD_TOP = 26;
const PAD_BOTTOM = 10;
const ROOT_MARGIN = 16;
const PORT = "\u0000in";
const OUT = "\u0000out";

/**
 * Hierarchical layout. Each module is laid out on its own by dagre, with its child modules as
 * single nodes of their (already computed) size, innermost first; so a module's contents stay
 * together in a compact box and nothing outside pulls them sideways. A wire that crosses a box
 * border is split into pieces, one per module it passes through: inside its source's modules
 * it runs to an "out" port at the bottom, between siblings it follows that level's dagre route,
 * and inside its target's modules it runs from an "in" port at the top. Each piece is routed by
 * dagre in its own module, so wires go around siblings instead of across them.
 */
function layoutHierarchy(
	items: Item[],
	wires: Wire[],
	boxPaths: Set<string>,
	parentOf: (path: string) => string,
	clsOf: (path: string) => string,
): {
	boxes: Map<string, { x: number; y: number; w: number; h: number }>;
	width: number;
	height: number;
} {
	const itemById = new Map(items.map((i) => [i.id, i]));
	const boxId = (p: string) => `b:${p}`;
	// Containing scopes of an item, innermost first, ending with the root "".
	const chain = (id: string): string[] => {
		const out: string[] = [];
		let p = itemById.get(id)?.parent ?? "";
		while (p) {
			out.push(p);
			p = parentOf(p);
		}
		out.push("");
		return out;
	};
	// The child of `scope` that holds item `id`.
	const childIn = (id: string, ch: string[], scope: string): string => {
		const k = ch.indexOf(scope);
		return k === 0 ? id : boxId(ch[k - 1]);
	};

	// Children and edges per scope.
	const children = new Map<string, Set<string>>([["", new Set()]]);
	for (const p of boxPaths) children.set(p, new Set());
	for (const it of items) children.get(it.parent)?.add(it.id);
	for (const p of boxPaths) children.get(parentOf(p))?.add(boxId(p));
	const edges = new Map<string, Set<string>>();
	const addEdge = (scope: string, a: string, b: string) => {
		if (!edges.has(scope)) edges.set(scope, new Set());
		edges.get(scope)?.add(`${a}\u0001${b}`);
	};
	const plans = wires.map((w) => {
		const cu = chain(w.from);
		const cv = chain(w.to);
		const lca = cu.find((s) => cv.includes(s)) ?? "";
		const pieces: { scope: string; a: string; b: string }[] = [];
		for (const s of cu) {
			if (s === lca) break;
			pieces.push({ scope: s, a: childIn(w.from, cu, s), b: OUT });
		}
		pieces.push({
			scope: lca,
			a: childIn(w.from, cu, lca),
			b: childIn(w.to, cv, lca),
		});
		const down: typeof pieces = [];
		for (const s of cv) {
			if (s === lca) break;
			down.push({ scope: s, a: PORT, b: childIn(w.to, cv, s) });
		}
		pieces.push(...down.reverse());
		for (const pc of pieces) addEdge(pc.scope, pc.a, pc.b);
		return pieces;
	});

	// Lay out innermost scopes first.
	const order = [...boxPaths].sort(
		(a, b) => b.split(".").length - a.split(".").length,
	);
	order.push("");
	const scopes = new Map<string, ScopeLayout>();
	const sizeOf = (id: string): [number, number] => {
		if (id === PORT || id === OUT) return [8, 2];
		const it = itemById.get(id);
		if (it) return [it.w, it.h];
		const sl = scopes.get(id.slice(2));
		return sl ? [sl.w, sl.h] : [40, 20];
	};
	for (const scope of order) {
		const g = new graphlib.Graph({ multigraph: false });
		g.setGraph({
			rankdir: "TB",
			nodesep: 18,
			ranksep: 22,
			edgesep: 10,
			ranker: "tight-tree",
			marginx: 0,
			marginy: 0,
		});
		g.setDefaultEdgeLabel(() => ({}));
		const kids = children.get(scope) ?? new Set<string>();
		for (const id of kids) {
			const [w, h] = sizeOf(id);
			g.setNode(id, { width: w, height: h });
		}
		for (const key of edges.get(scope) ?? []) {
			const [a, b] = key.split("\u0001");
			for (const id of [a, b])
				if (!g.hasNode(id)) {
					const [w, h] = sizeOf(id);
					g.setNode(id, { width: w, height: h });
				}
			g.setEdge(a, b, { weight: a === PORT || b === OUT ? 2 : 4, minlen: 1 });
		}
		layout(g);
		const gg = g.graph();
		const centre = new Map<string, Pt>();
		for (const id of g.nodes()) {
			const n = g.node(id);
			centre.set(id, { x: n.x, y: n.y });
		}
		const routes = new Map<string, Pt[]>();
		for (const e of g.edges()) {
			const pts = (g.edge(e).points ?? []) as Pt[];
			routes.set(
				`${e.v}\u0001${e.w}`,
				pts.map((p) => ({ x: p.x, y: p.y })),
			);
		}
		const iw = gg.width ?? 0;
		const ih = gg.height ?? 0;
		if (scope) {
			const header =
				(lastSegment(scope).length + clsOf(scope).length + 14) * 6.2 + 28;
			scopes.set(scope, {
				w: Math.max(iw + 2 * PAD_X, header),
				h: ih + PAD_TOP + PAD_BOTTOM,
				centre,
				routes,
			});
			// Centre the contents when the header made the box wider.
			const extra = (Math.max(iw + 2 * PAD_X, header) - (iw + 2 * PAD_X)) / 2;
			if (extra > 0) {
				for (const c of centre.values()) c.x += extra;
				for (const r of routes.values()) for (const p of r) p.x += extra;
			}
		} else {
			scopes.set("", {
				w: iw + 2 * ROOT_MARGIN,
				h: ih + 2 * ROOT_MARGIN,
				centre,
				routes,
			});
		}
	}

	// Absolute placement, outermost first.
	const origin = new Map<string, Pt>([
		["", { x: ROOT_MARGIN, y: ROOT_MARGIN }],
	]);
	const boxes = new Map<
		string,
		{ x: number; y: number; w: number; h: number }
	>();
	const place = (scope: string) => {
		const sl = scopes.get(scope);
		const o = origin.get(scope);
		if (!sl || !o) return;
		for (const id of children.get(scope) ?? []) {
			const c = sl.centre.get(id);
			if (!c) continue;
			const it = itemById.get(id);
			if (it) {
				it.x = o.x + c.x - it.w / 2;
				it.y = o.y + c.y - it.h / 2;
				continue;
			}
			const p = id.slice(2);
			const inner = scopes.get(p);
			if (!inner) continue;
			const b = {
				x: o.x + c.x - inner.w / 2,
				y: o.y + c.y - inner.h / 2,
				w: inner.w,
				h: inner.h,
			};
			boxes.set(p, b);
			origin.set(p, { x: b.x + PAD_X, y: b.y + PAD_TOP });
			place(p);
		}
	};
	place("");

	wires.forEach((w, i) => {
		const pts: Pt[] = [];
		for (const pc of plans[i]) {
			const o = origin.get(pc.scope);
			const r = scopes.get(pc.scope)?.routes.get(`${pc.a}\u0001${pc.b}`);
			if (!o || !r) continue;
			for (const p of r) {
				const q = { x: o.x + p.x, y: o.y + p.y };
				const last = pts[pts.length - 1];
				if (
					!last ||
					Math.abs(last.x - q.x) > 0.5 ||
					Math.abs(last.y - q.y) > 0.5
				)
					pts.push(q);
			}
		}
		w.points = pts;
	});
	const root = scopes.get("");
	return { boxes, width: root?.w ?? 0, height: root?.h ?? 0 };
}

/** Modules collapsed by default: normalisation layers (a handful of ops that hide the flow). */
export function defaultCollapsed(graph: FxGraph): Set<string> {
	const out = new Set<string>();
	for (const m of graph.modules)
		if (m.path && boxRole(m.cls) === "norm") out.add(m.path);
	return out;
}

/** Every module with children, for "collapse all" (the outermost ones are enough). */
export function topModules(graph: FxGraph, depth: number): Set<string> {
	const out = new Set<string>();
	const hasOps = new Set(graph.nodes.map((n) => n.scope));
	for (const m of graph.modules) {
		if (!m.path) continue;
		const d = m.path.split(".").length;
		if (
			d === depth &&
			(hasOps.has(m.path) || graph.modules.some((c) => c.parent === m.path))
		)
			out.add(m.path);
	}
	return out;
}

export function fmtCount(n: number): string {
	if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
	if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
	if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
	return String(n);
}
