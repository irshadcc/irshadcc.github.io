// Scene model and SVG drawing for AlgoSteps.astro. A figure is a list of steps; a step is a note
// plus panels, and a panel is a grid of cells, a node-link graph or an x-y plot. Every draw
// function returns an SVG string whose colours come from algoSteps.css (light and dark).

/** hot: being looked at now; good: settled / chosen; bad: rejected; accent: marked; dim: inactive. */
export type Tone = "" | "hot" | "good" | "bad" | "accent" | "dim";

export type Cell = string | number | { t: string | number; tone?: Tone } | null;

export interface GridPanel {
	kind: "grid";
	title?: string;
	colHeads?: (string | number)[];
	rowHeads?: (string | number)[];
	/** null leaves a gap. */
	cells: Cell[][];
	cellW?: number;
}

export interface GraphNode {
	id: string;
	x: number;
	y: number;
	t: string;
	/** Small text under the node. */
	sub?: string;
	tone?: Tone;
	r?: number;
	/** Draw a rounded box of this width instead of a circle. */
	w?: number;
}

export interface GraphEdge {
	a: string;
	b: string;
	t?: string;
	tone?: Tone;
	directed?: boolean;
	dashed?: boolean;
	/** Sideways bend of the edge, in pixels. */
	bend?: number;
}

export interface GraphPanel {
	kind: "graph";
	title?: string;
	w: number;
	h: number;
	nodes: GraphNode[];
	edges: GraphEdge[];
	/** Free text, e.g. column headings. */
	labels?: { x: number; y: number; t: string }[];
}

export interface PlotPanel {
	kind: "plot";
	title?: string;
	x: [number, number];
	y: [number, number];
	w?: number;
	h?: number;
	xLabel?: string;
	yLabel?: string;
	xTicks?: number[];
	yTicks?: number[];
	series?: {
		pts: [number, number][];
		tone?: Tone;
		dashed?: boolean;
		thick?: boolean;
		fill?: boolean;
	}[];
	points?: {
		x: number;
		y: number;
		t?: string;
		tone?: Tone;
		/** Put the text on the left of the dot. */
		left?: boolean;
	}[];
	rects?: {
		x0: number;
		y0: number;
		x1: number;
		y1: number;
		tone?: Tone;
		t?: string;
	}[];
	/** Same scale on both axes, no axis lines (for geometry). */
	plane?: boolean;
}

export type Panel = GridPanel | GraphPanel | PlotPanel;

export interface AlgoStep {
	/** Short text on the timeline button. */
	label: string;
	note: string;
	panels: Panel[];
	/** Panels side by side instead of stacked; they wrap when there is no room. */
	row?: boolean;
}

export interface AlgoFigure {
	title: string;
	steps: AlgoStep[];
}

const esc = (s: string | number) =>
	String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const txt = (
	x: number,
	y: number,
	s: string | number,
	cls: string,
	anchor = "middle",
) =>
	`<text x="${f(x)}" y="${f(y)}" class="${cls}" text-anchor="${anchor}">${esc(s)}</text>`;
const f = (v: number) => String(Math.round(v * 100) / 100);
const svg = (w: number, h: number, body: string, label: string) =>
	`<svg viewBox="0 0 ${f(w)} ${f(h)}" width="${f(w)}" height="${f(h)}" role="img" aria-label="${esc(label).replace(/"/g, "&quot;")}">${body}</svg>`;

const textW = (s: string | number, px = 7.2) => String(s).length * px;

function drawGrid(p: GridPanel): string {
	const cols = Math.max(...p.cells.map((r) => r.length));
	const all = p.cells.flat().map((c) => (c && typeof c === "object" ? c.t : c));
	const cw =
		p.cellW ??
		Math.max(
			30,
			...all.map((t) => textW(t ?? "") + 12),
			...(p.colHeads ?? []).map((t) => textW(t, 6.4) + 8),
		);
	const ch = 26;
	const left = p.rowHeads
		? Math.max(...p.rowHeads.map((t) => textW(t, 6.6))) + 12
		: 2;
	const top = p.colHeads ? 20 : 2;
	const out: string[] = [];
	p.colHeads?.forEach((t, j) =>
		out.push(txt(left + j * cw + cw / 2, 13, t, "alg-head")),
	);
	p.cells.forEach((row, i) => {
		const y = top + i * ch;
		if (p.rowHeads)
			out.push(txt(left - 8, y + ch / 2 + 4, p.rowHeads[i], "alg-head", "end"));
		row.forEach((c, j) => {
			if (c === null) return;
			const { t, tone = "" } = typeof c === "object" ? c : { t: c };
			const x = left + j * cw;
			out.push(
				`<rect x="${f(x)}" y="${y}" width="${f(cw)}" height="${ch}" class="alg-cell ${tone}"/>`,
				txt(x + cw / 2, y + ch / 2 + 4, t, `alg-t ${tone}`),
			);
		});
	});
	return svg(
		left + cols * cw + 2,
		top + p.cells.length * ch + 2,
		out.join(""),
		p.title ?? "table",
	);
}

const NODE_R = 15;

function drawGraph(p: GraphPanel): string {
	const at = new Map(p.nodes.map((n) => [n.id, n]));
	const out: string[] = [];
	const labels: string[] = [];
	for (const e of p.edges) {
		const a = at.get(e.a);
		const b = at.get(e.b);
		if (!a || !b) throw new Error(`AlgoSteps: unknown node ${e.a} or ${e.b}`);
		const bend = e.bend ?? 0;
		const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
		const nx = -(b.y - a.y) / len;
		const ny = (b.x - a.x) / len;
		const mx = (a.x + b.x) / 2 + nx * bend * 2;
		const my = (a.y + b.y) / 2 + ny * bend * 2;
		// stop the line at the border of each node
		const trim = (n: GraphNode, extra: number): [number, number] => {
			const dx = mx - n.x;
			const dy = my - n.y;
			const d = Math.hypot(dx, dy) || 1;
			const r = n.w
				? Math.min(
						n.w / 2 / Math.abs(dx / d || 1e-9),
						13 / Math.abs(dy / d || 1e-9),
					)
				: (n.r ?? NODE_R);
			return [n.x + (dx / d) * (r + extra), n.y + (dy / d) * (r + extra)];
		};
		const [x1, y1] = trim(a, 0);
		const [x2, y2] = trim(b, e.directed ? 7 : 0);
		const cls = `alg-edge ${e.tone ?? ""}${e.dashed ? " dashed" : ""}`;
		out.push(
			`<path d="M${f(x1)} ${f(y1)}Q${f(mx)} ${f(my)} ${f(x2)} ${f(y2)}" class="${cls}"/>`,
		);
		if (e.directed) {
			const d = Math.hypot(x2 - mx, y2 - my) || 1;
			const ux = (x2 - mx) / d;
			const uy = (y2 - my) / d;
			const tip = [x2 + ux * 6, y2 + uy * 6];
			out.push(
				`<path d="M${f(tip[0])} ${f(tip[1])}L${f(x2 - ux * 2 - uy * 4)} ${f(y2 - uy * 2 + ux * 4)}L${f(x2 - ux * 2 + uy * 4)} ${f(y2 - uy * 2 - ux * 4)}z" class="alg-tip ${e.tone ?? ""}"/>`,
			);
		}
		if (e.t) {
			const lx = (a.x + b.x) / 2 + nx * bend;
			const ly = (a.y + b.y) / 2 + ny * bend;
			const w = textW(e.t, 6.4) + 6;
			labels.push(
				`<rect x="${f(lx - w / 2)}" y="${f(ly - 8)}" width="${f(w)}" height="15" rx="3" class="alg-lab"/>`,
				txt(lx, ly + 4, e.t, `alg-et ${e.tone ?? ""}`),
			);
		}
	}
	out.push(...labels);
	for (const n of p.nodes) {
		const cls = `alg-node ${n.tone ?? ""}`;
		out.push(
			n.w
				? `<rect x="${f(n.x - n.w / 2)}" y="${f(n.y - 13)}" width="${n.w}" height="26" rx="6" class="${cls}"/>`
				: `<circle cx="${f(n.x)}" cy="${f(n.y)}" r="${n.r ?? NODE_R}" class="${cls}"/>`,
			txt(n.x, n.y + 4, n.t, `alg-t ${n.tone ?? ""}`),
		);
		if (n.sub)
			out.push(
				txt(n.x, n.y + (n.w ? 13 : (n.r ?? NODE_R)) + 13, n.sub, "alg-sub"),
			);
	}
	for (const l of p.labels ?? []) out.push(txt(l.x, l.y, l.t, "alg-head"));
	return svg(p.w, p.h, out.join(""), p.title ?? "graph");
}

function drawPlot(p: PlotPanel): string {
	const W = p.w ?? 560;
	const [x0, x1] = p.x;
	const [y0, y1] = p.y;
	const m = p.plane
		? { l: 14, r: 14, t: 14, b: 14 }
		: { l: 52, r: 16, t: 12, b: 36 };
	const iw = W - m.l - m.r;
	const ih = p.plane ? (iw * (y1 - y0)) / (x1 - x0) : (p.h ?? 230) - m.t - m.b;
	const H = ih + m.t + m.b;
	const X = (v: number) => m.l + ((v - x0) / (x1 - x0)) * iw;
	const Y = (v: number) => m.t + ih - ((v - y0) / (y1 - y0)) * ih;
	const out: string[] = [];
	if (!p.plane) {
		for (const t of p.yTicks ?? [])
			out.push(
				`<path d="M${m.l} ${f(Y(t))}H${f(W - m.r)}" class="alg-gridline"/>`,
				txt(m.l - 6, Y(t) + 4, t, "alg-sub", "end"),
			);
		for (const t of p.xTicks ?? [])
			out.push(txt(X(t), m.t + ih + 15, t, "alg-sub"));
		out.push(
			`<path d="M${m.l} ${m.t}V${f(m.t + ih)}H${f(W - m.r)}" class="alg-axis"/>`,
		);
		if (p.xLabel) out.push(txt(m.l + iw / 2, H - 4, p.xLabel, "alg-head"));
		if (p.yLabel)
			out.push(
				`<text transform="translate(11 ${f(m.t + ih / 2)}) rotate(-90)" text-anchor="middle" class="alg-head">${esc(p.yLabel)}</text>`,
			);
	}
	for (const r of p.rects ?? []) {
		const xa = Math.min(X(r.x0), X(r.x1));
		const ya = Math.min(Y(r.y0), Y(r.y1));
		out.push(
			`<rect x="${f(xa)}" y="${f(ya)}" width="${f(Math.abs(X(r.x1) - X(r.x0)))}" height="${f(Math.abs(Y(r.y1) - Y(r.y0)))}" class="alg-area ${r.tone ?? ""}"/>`,
		);
		if (r.t)
			out.push(
				txt(
					(X(r.x0) + X(r.x1)) / 2,
					(Y(r.y0) + Y(r.y1)) / 2 + 4,
					r.t,
					`alg-t ${r.tone ?? ""}`,
				),
			);
	}
	for (const s of p.series ?? []) {
		const d = s.pts
			.map(([x, y], i) => `${i ? "L" : "M"}${f(X(x))} ${f(Y(y))}`)
			.join("");
		out.push(
			`<path d="${d}${s.fill ? "z" : ""}" class="${s.fill ? "alg-area" : "alg-line"} ${s.tone ?? ""}${s.dashed ? " dashed" : ""}${s.thick ? " thick" : ""}"/>`,
		);
	}
	for (const q of p.points ?? []) {
		out.push(
			`<circle cx="${f(X(q.x))}" cy="${f(Y(q.y))}" r="4.5" class="alg-dot ${q.tone ?? ""}"/>`,
		);
		if (q.t) {
			const right = q.left || X(q.x) > W - 60;
			out.push(
				txt(
					X(q.x) + (right ? -8 : 8),
					Y(q.y) - 7,
					q.t,
					"alg-pt",
					right ? "end" : "start",
				),
			);
		}
	}
	return svg(W, H, out.join(""), p.title ?? "plot");
}

export function drawPanel(p: Panel): string {
	if (p.kind === "grid") return drawGrid(p);
	return p.kind === "graph" ? drawGraph(p) : drawPlot(p);
}
