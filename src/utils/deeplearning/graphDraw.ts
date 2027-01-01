// SVG drawing of directed graphical models for GraphRow, GraphExplorer and NetInference: circles
// for variables (shaded when observed), words in rounded boxes, bare text for parameters, and
// plates. Returns strings, so the same code runs at build time and in the browser. Colours are in
// graphicalModel.css.

export interface GraphNode {
	id: string;
	/** "x_1" puts the 1 in a subscript. Labels of more than two letters are drawn in a box. */
	label: string;
	x: number;
	y: number;
	/** param: a fixed number, drawn without a circle. dots: "...". */
	kind?: "open" | "observed" | "param" | "dots";
	/** Where a probability bar goes, away from the links (default below). */
	bar?: "above" | "right" | "below";
}

export interface GraphEdge {
	from: string;
	to: string;
	/** Sideways bend in pixels. */
	bend?: number;
}

export interface Plate {
	x: number;
	y: number;
	w: number;
	h: number;
	label: string;
}

export interface GraphSpec {
	w: number;
	h: number;
	nodes: GraphNode[];
	edges: GraphEdge[];
	plates?: Plate[];
}

export interface DrawOptions {
	/** Extra classes by node id, and by "from>to" for edges. */
	nodeClass?: Record<string, string>;
	edgeClass?: Record<string, string>;
	/** Makes nodes focusable buttons with this label. */
	button?: (id: string) => string;
	/** p(node = 1), drawn as a bar next to the node, with a tick at `prior`. */
	bars?: Record<string, { p: number; prior: number; text: string }>;
	/** Keeps arrowhead ids unique on the page. */
	id: string;
}

const R = 17;
const f = (v: number) => String(Math.round(v * 10) / 10);
const esc = (s: string) =>
	s
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");

const isWord = (n: GraphNode) =>
	n.kind !== "param" && n.kind !== "dots" && n.label.split("_")[0].length > 2;
const halfWidth = (n: GraphNode) =>
	isWord(n) ? Math.max(24, n.label.length * 3.6 + 10) : R;

function label(n: GraphNode): string {
	const [base, sub] = n.label.split("_");
	const body = sub
		? `${esc(base)}<tspan class="gm-sub" dy="4">${esc(sub)}</tspan>`
		: esc(base);
	return `<text x="${f(n.x)}" y="${f(n.y + 5)}" text-anchor="middle" class="${isWord(n) ? "gm-word" : "gm-math"}">${body}</text>`;
}

/** Point on the border of n in the direction of (tx, ty), `gap` pixels outside it. */
function border(n: GraphNode, tx: number, ty: number, gap: number) {
	const dx = tx - n.x;
	const dy = ty - n.y;
	const d = Math.hypot(dx, dy) || 1;
	const hw = halfWidth(n);
	const r = isWord(n)
		? Math.min(
				hw / Math.max(1e-6, Math.abs(dx / d)),
				15 / Math.max(1e-6, Math.abs(dy / d)),
			)
		: n.kind === "param"
			? 12
			: R;
	return [n.x + (dx / d) * (r + gap), n.y + (dy / d) * (r + gap)];
}

export function drawGraph(g: GraphSpec, o: DrawOptions): string {
	const by = new Map(g.nodes.map((n) => [n.id, n]));
	const tones = ["", "on", "off"];
	const out = [
		`<defs>${tones
			.map(
				(t) =>
					`<marker id="${o.id}-${t}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.6 L8,4 L0,7.4 Z" class="gm-head ${t}"/></marker>`,
			)
			.join("")}</defs>`,
	];
	for (const p of g.plates ?? [])
		out.push(
			`<rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="5" class="gm-plate"/><text x="${p.x + p.w - 8}" y="${p.y + p.h - 7}" text-anchor="end" class="gm-math gm-small">${esc(p.label)}</text>`,
		);
	for (const e of g.edges) {
		const a = by.get(e.from);
		const b = by.get(e.to);
		if (!a || !b) throw new Error(`unknown node in ${e.from} > ${e.to}`);
		const d = Math.hypot(b.x - a.x, b.y - a.y) || 1;
		// Control point of a quadratic curve, moved sideways by twice the bend.
		const k = 2 * (e.bend ?? 0);
		const cx = (a.x + b.x) / 2 + (k * (b.y - a.y)) / d;
		const cy = (a.y + b.y) / 2 - (k * (b.x - a.x)) / d;
		const [x1, y1] = border(a, cx, cy, 0);
		const [x2, y2] = border(b, cx, cy, 2);
		const cls = o.edgeClass?.[`${e.from}>${e.to}`] ?? "";
		const tone = tones.includes(cls) ? cls : "";
		out.push(
			`<path d="M${f(x1)},${f(y1)} Q${f(cx)},${f(cy)} ${f(x2)},${f(y2)}" class="gm-edge ${cls}" marker-end="url(#${o.id}-${tone})"/>`,
		);
	}
	for (const n of g.nodes) {
		const cls = `gm-node ${n.kind ?? "open"} ${o.nodeClass?.[n.id] ?? ""}`;
		const attrs = o.button
			? ` data-node="${esc(n.id)}" tabindex="0" role="button" aria-label="${esc(o.button(n.id))}"`
			: "";
		const hw = halfWidth(n);
		const shape =
			n.kind === "param" || n.kind === "dots"
				? ""
				: isWord(n)
					? `<rect x="${f(n.x - hw)}" y="${n.y - 15}" width="${f(2 * hw)}" height="30" rx="15"/>`
					: `<circle cx="${n.x}" cy="${n.y}" r="${R}"/>`;
		const bar = o.bars?.[n.id];
		const w = 44;
		const side = n.bar ?? "below";
		const mid = side === "right" ? n.x + hw + 10 + w / 2 : n.x;
		const bx = mid - w / 2;
		const by0 = n.y + { above: -29, right: -9, below: 23 }[side];
		const textY = side === "above" ? by0 - 6 : by0 + 19;
		const barSvg = bar
			? `<rect x="${f(bx)}" y="${by0}" width="${w}" height="6" rx="1" class="gm-bar-bg"/><rect x="${f(bx)}" y="${by0}" width="${f(w * bar.p)}" height="6" rx="1" class="gm-bar"/><line x1="${f(bx + w * bar.prior)}" x2="${f(bx + w * bar.prior)}" y1="${by0 - 2}" y2="${by0 + 8}" class="gm-prior"/><text x="${f(mid)}" y="${textY}" text-anchor="middle" class="gm-value">${esc(bar.text)}</text>`
			: "";
		out.push(`<g class="${cls}"${attrs}>${shape}${label(n)}${barSvg}</g>`);
	}
	return out.join("");
}
