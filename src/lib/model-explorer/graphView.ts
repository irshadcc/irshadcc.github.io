// GraphView: draws a laid-out GraphView (graph.ts) on a Canvas2D, in the look of the explorer
// mock-up: white cards with a coloured bar by role, module boxes tinted by kind, right-angled
// wires with arrowheads, round "+" / "×" nodes for elementwise ops.
//
// Interaction:  drag = pan · ctrl/⌘ + wheel (or wheel once the canvas has focus) = zoom ·
// click a card = select · click a box's − / a module card's + = collapse / expand ·
// double-click a module card = expand · hover = tooltip with target, shape, arguments.
// Text is skipped when it would be smaller than 5 px on screen, so zoomed-out views stay fast.

import type { Box, Item, GraphView as Layout, Role, Wire } from "./graph";
import { fmtCount, shapeText } from "./graph";

export const ROLE_COLOURS: Record<Role, string> = {
	weight: "#3f7fb5",
	attention: "#16466f",
	norm: "#6c9a5b",
	activation: "#c2793a",
	elementwise: "#b5a24a",
	shape: "#9c9a92",
	param: "#8a63a8",
	io: "#6a6a64",
	module: "#1f4f78",
};

const BOX_TINT: Record<Box["role"], [string, string]> = {
	attention: ["rgba(63,127,181,0.07)", "#3f7fb5"],
	mlp: ["rgba(194,121,58,0.07)", "#c2793a"],
	norm: ["rgba(108,154,91,0.08)", "#6c9a5b"],
	block: ["rgba(127,127,120,0.04)", "#8f8d85"],
	list: ["rgba(0,0,0,0)", "#b9b6ab"],
	other: ["rgba(127,127,120,0.04)", "#8f8d85"],
};

const MONO = "ui-monospace, Menlo, 'SF Mono', monospace";
const SANS = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif";

export interface Theme {
	bg: string;
	card: string;
	text: string;
	muted: string;
	faint: string;
	accent: string;
	accentSoft: string;
}

export function readTheme(el: Element): Theme {
	const cs = getComputedStyle(el);
	const v = (n: string, d: string) => cs.getPropertyValue(n).trim() || d;
	const bg = v("--bg", "#fbfaf6");
	return {
		bg,
		card: v("--mx-card", "#ffffff"),
		text: v("--text", "#1c1c1a"),
		muted: v("--muted", "#6a6a64"),
		faint: v("--faint", "#d9d6cc"),
		accent: v("--accent", "#1f4f78"),
		accentSoft: v("--accent-soft", "#e3ebf2"),
	};
}

export interface GraphViewOptions {
	onSelect?: (item: Item | null) => void;
	onToggle?: (modulePath: string) => void;
	/** Badges drawn on items (e.g. "X", "Y" for the chosen surface axes). */
	badges?: () => Map<string, string[]>;
}

type Hit =
	| { type: "item"; item: Item }
	| { type: "toggle"; path: string }
	| { type: "box"; box: Box };

export class GraphView {
	readonly canvas: HTMLCanvasElement;
	private ctx: CanvasRenderingContext2D;
	private layout: Layout | null = null;
	private scale = 1;
	private tx = 0;
	private ty = 0;
	private selected: string | null = null;
	private hover: Hit | null = null;
	private drag: {
		x: number;
		y: number;
		tx: number;
		ty: number;
		moved: number;
	} | null = null;
	private frame = 0;
	private theme: Theme;
	private tooltip: HTMLDivElement;
	private ro: ResizeObserver;

	constructor(
		private host: HTMLElement,
		private opts: GraphViewOptions = {},
	) {
		this.canvas = document.createElement("canvas");
		this.canvas.className = "mx-graph-canvas";
		this.canvas.tabIndex = 0;
		host.appendChild(this.canvas);
		this.tooltip = document.createElement("div");
		this.tooltip.className = "mx-tooltip";
		this.tooltip.hidden = true;
		host.appendChild(this.tooltip);
		const ctx = this.canvas.getContext("2d");
		if (!ctx) throw new Error("no 2d context");
		this.ctx = ctx;
		this.theme = readTheme(host);
		this.bind();
		this.ro = new ResizeObserver(() => this.render());
		this.ro.observe(host);
		matchMedia("(prefers-color-scheme: dark)").addEventListener(
			"change",
			() => {
				this.theme = readTheme(host);
				this.render();
			},
		);
	}

	setLayout(layout: Layout, keepView = false): void {
		this.layout = layout;
		if (!keepView) this.fit();
		this.render();
	}

	select(id: string | null): void {
		this.selected = id;
		this.render();
	}

	/** Fit the whole graph if that keeps text readable; otherwise show its top at a readable
	 *  scale (the reader pans down), centred horizontally when it fits. */
	fit(): void {
		if (!this.layout) return;
		const r = this.host.getBoundingClientRect();
		const s = Math.min(
			r.width / (this.layout.width + 20),
			r.height / (this.layout.height + 20),
		);
		const sw = r.width / (this.layout.width + 20);
		// Too tall to fit readably: fit the width instead and start at the top.
		this.scale = s >= 0.6 ? Math.min(1, s) : Math.max(0.6, Math.min(1, sw));
		const w = this.layout.width * this.scale;
		const h = this.layout.height * this.scale;
		this.tx = w <= r.width ? (r.width - w) / 2 : 10;
		this.ty = h <= r.height ? (r.height - h) / 2 : 10;
		this.render();
	}

	/** Pan so the item is centred. */
	reveal(id: string): void {
		const it = this.layout?.items.find((i) => i.id === id);
		if (!it) return;
		const r = this.host.getBoundingClientRect();
		this.tx = r.width / 2 - (it.x + it.w / 2) * this.scale;
		this.ty = r.height / 2 - (it.y + it.h / 2) * this.scale;
		this.render();
	}

	zoomBy(f: number, cx?: number, cy?: number): void {
		const r = this.host.getBoundingClientRect();
		const px = cx ?? r.width / 2;
		const py = cy ?? r.height / 2;
		const s = Math.max(0.08, Math.min(3, this.scale * f));
		this.tx = px - ((px - this.tx) * s) / this.scale;
		this.ty = py - ((py - this.ty) * s) / this.scale;
		this.scale = s;
		this.render();
	}

	render(): void {
		if (this.frame) return;
		this.frame = requestAnimationFrame(() => {
			this.frame = 0;
			this.draw();
		});
	}

	dispose(): void {
		this.ro.disconnect();
		this.canvas.remove();
		this.tooltip.remove();
	}

	// ---------------------------------------------------------------- input

	private toWorld(px: number, py: number): [number, number] {
		return [(px - this.tx) / this.scale, (py - this.ty) / this.scale];
	}

	private hitTest(px: number, py: number): Hit | null {
		if (!this.layout) return null;
		const [x, y] = this.toWorld(px, py);
		for (const it of this.layout.items) {
			if (x >= it.x && x <= it.x + it.w && y >= it.y && y <= it.y + it.h) {
				if (it.kind === "module" && it.module) {
					const t = toggleRect(it.x + it.w, it.y);
					if (inside(x, y, t)) return { type: "toggle", path: it.module.path };
				}
				return { type: "item", item: it };
			}
		}
		// Boxes, innermost first.
		for (let i = this.layout.boxes.length - 1; i >= 0; i--) {
			const b = this.layout.boxes[i];
			if (inside(x, y, toggleRect(b.x + b.w, b.y)))
				return { type: "toggle", path: b.path };
			if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + 20)
				return { type: "box", box: b };
		}
		return null;
	}

	private bind(): void {
		const c = this.canvas;
		const pos = (e: MouseEvent) => {
			const r = c.getBoundingClientRect();
			return [e.clientX - r.left, e.clientY - r.top] as const;
		};
		c.addEventListener("pointerdown", (e) => {
			const [x, y] = pos(e);
			this.drag = { x, y, tx: this.tx, ty: this.ty, moved: 0 };
			c.setPointerCapture(e.pointerId);
		});
		c.addEventListener("pointermove", (e) => {
			const [x, y] = pos(e);
			if (this.drag) {
				const dx = x - this.drag.x;
				const dy = y - this.drag.y;
				this.drag.moved = Math.max(this.drag.moved, Math.hypot(dx, dy));
				if (this.drag.moved > 3) {
					this.tx = this.drag.tx + dx;
					this.ty = this.drag.ty + dy;
					this.tooltip.hidden = true;
					this.render();
					return;
				}
			}
			const h = this.hitTest(x, y);
			if (!sameHit(h, this.hover)) {
				this.hover = h;
				this.render();
			}
			c.style.cursor = h ? "pointer" : "grab";
			this.showTooltip(h, x, y);
		});
		c.addEventListener("pointerleave", () => {
			this.hover = null;
			this.tooltip.hidden = true;
			this.render();
		});
		c.addEventListener("pointerup", (e) => {
			const d = this.drag;
			this.drag = null;
			if (d && d.moved > 3) return;
			const [x, y] = pos(e);
			const h = this.hitTest(x, y);
			if (h?.type === "toggle") this.opts.onToggle?.(h.path);
			else if (h?.type === "item") {
				this.selected = h.item.id;
				this.opts.onSelect?.(h.item);
				this.render();
			}
		});
		c.addEventListener("dblclick", (e) => {
			const [x, y] = pos(e);
			const h = this.hitTest(x, y);
			if (h?.type === "item" && h.item.module)
				this.opts.onToggle?.(h.item.module.path);
			if (h?.type === "box") this.opts.onToggle?.(h.box.path);
		});
		c.addEventListener(
			"wheel",
			(e) => {
				if (!(e.ctrlKey || e.metaKey || document.activeElement === c)) return;
				e.preventDefault();
				const [x, y] = pos(e);
				this.zoomBy(Math.exp(-e.deltaY * 0.0015), x, y);
			},
			{ passive: false },
		);
		c.addEventListener("keydown", (e) => {
			if (e.key === "+" || e.key === "=") this.zoomBy(1.2);
			else if (e.key === "-") this.zoomBy(1 / 1.2);
			else if (e.key === "0" || e.key === "f") this.fit();
			else if (e.key === "Escape") {
				this.selected = null;
				this.opts.onSelect?.(null);
				this.render();
			}
		});
	}

	private showTooltip(h: Hit | null, px: number, py: number): void {
		const t = this.tooltip;
		if (!h || h.type === "toggle") {
			t.hidden = true;
			return;
		}
		let html = "";
		if (h.type === "item") {
			const it = h.item;
			if (it.node) {
				const n = it.node;
				html = `<b>${esc(n.name)}</b> <span class="mx-muted">${n.op}</span><br><code>${esc(n.target)}${n.args ? `(${esc(n.args)})` : ""}</code>`;
				if (n.shape)
					html += `<br>out ${esc(shapeText(n.shape))}${n.dtype ? ` · ${n.dtype}` : ""}`;
				if (n.scope)
					html += `<br><span class="mx-muted">in ${esc(n.scope)}</span>`;
				if (it.params.length)
					html += `<br><span class="mx-accent">click to pick weights: ${it.params.map(esc).join(", ")}</span>`;
			} else if (it.module) {
				html = `<b>${esc(it.module.path)}</b> <span class="mx-muted">${esc(it.module.cls)} · ${fmtCount(it.module.numParams)} params</span><br><span class="mx-accent">click: pick its weights · double-click: expand</span>`;
			}
		} else {
			const b = h.box;
			html = `<b>${esc(b.path)}</b> <span class="mx-muted">${esc(b.cls)} · ${fmtCount(b.numParams)} params</span><br><span class="mx-accent">double-click or − to collapse</span>`;
		}
		t.innerHTML = html;
		t.hidden = false;
		const r = this.host.getBoundingClientRect();
		const left = Math.min(px + 14, r.width - 330);
		t.style.left = `${Math.max(4, left)}px`;
		t.style.top = `${py + 16}px`;
	}

	// ---------------------------------------------------------------- drawing

	private draw(): void {
		const c = this.canvas;
		const r = this.host.getBoundingClientRect();
		const dpr = Math.min(2, window.devicePixelRatio || 1);
		const w = Math.round(r.width * dpr);
		const h = Math.round(r.height * dpr);
		if (c.width !== w || c.height !== h) {
			c.width = w;
			c.height = h;
			c.style.width = `${r.width}px`;
			c.style.height = `${r.height}px`;
		}
		const ctx = this.ctx;
		ctx.setTransform(1, 0, 0, 1, 0, 0);
		ctx.clearRect(0, 0, w, h);
		if (!this.layout) return;
		ctx.setTransform(
			dpr * this.scale,
			0,
			0,
			dpr * this.scale,
			dpr * this.tx,
			dpr * this.ty,
		);
		const view = {
			x0: -this.tx / this.scale,
			y0: -this.ty / this.scale,
			x1: (r.width - this.tx) / this.scale,
			y1: (r.height - this.ty) / this.scale,
		};
		const visible = (x: number, y: number, ww: number, hh: number) =>
			x + ww >= view.x0 && x <= view.x1 && y + hh >= view.y0 && y <= view.y1;
		const text = this.scale * 11 >= 5;

		for (const b of this.layout.boxes)
			if (visible(b.x, b.y, b.w, b.h)) this.drawBox(b, text);

		const sel = this.selected;
		const hov = this.hover?.type === "item" ? this.hover.item.id : null;
		const lit = (wr: Wire) =>
			wr.from === sel || wr.to === sel || wr.from === hov || wr.to === hov;
		for (const wr of this.layout.wires) if (!lit(wr)) this.drawWire(wr, false);
		for (const wr of this.layout.wires) if (lit(wr)) this.drawWire(wr, true);

		const badges = this.opts.badges?.() ?? new Map<string, string[]>();
		for (const it of this.layout.items)
			if (visible(it.x, it.y, it.w, it.h))
				this.drawItem(
					it,
					text,
					it.id === sel,
					it.id === hov,
					badges.get(it.id),
				);
	}

	private drawBox(b: Box, text: boolean): void {
		const ctx = this.ctx;
		const th = this.theme;
		const [fill, stroke] = BOX_TINT[b.role];
		const hovered =
			this.hover?.type === "box" && this.hover.box.path === b.path;
		roundRect(ctx, b.x, b.y, b.w, b.h, 8);
		ctx.fillStyle = fill;
		ctx.fill();
		ctx.lineWidth = hovered ? 1.8 : 1.1;
		ctx.strokeStyle = stroke;
		ctx.setLineDash(b.role === "list" ? [5, 4] : []);
		ctx.stroke();
		ctx.setLineDash([]);
		if (!text) return;
		ctx.font = `700 11px ${MONO}`;
		ctx.fillStyle = stroke;
		ctx.textBaseline = "middle";
		ctx.textAlign = "left";
		const name = `${b.name}`;
		ctx.fillText(name, b.x + 10, b.y + 12);
		const nw = ctx.measureText(name).width;
		ctx.font = `400 10px ${SANS}`;
		ctx.fillStyle = th.muted;
		ctx.fillText(
			` · ${b.cls} · ${fmtCount(b.numParams)}`,
			b.x + 10 + nw,
			b.y + 12,
		);
		this.drawToggle(b.x + b.w, b.y, "−", stroke);
	}

	private drawToggle(
		right: number,
		top: number,
		sign: string,
		colour: string,
	): void {
		const ctx = this.ctx;
		const t = toggleRect(right, top);
		const hovered = false;
		roundRect(ctx, t.x, t.y, t.w, t.h, 3);
		ctx.fillStyle = hovered ? colour : this.theme.card;
		ctx.fill();
		ctx.strokeStyle = colour;
		ctx.lineWidth = 1;
		ctx.stroke();
		ctx.fillStyle = colour;
		ctx.font = `700 12px ${SANS}`;
		ctx.textAlign = "center";
		ctx.textBaseline = "middle";
		ctx.fillText(sign, t.x + t.w / 2, t.y + t.h / 2 + 0.5);
	}

	private drawWire(wr: Wire, lit: boolean): void {
		const pts = wr.points;
		if (pts.length < 2) return;
		const ctx = this.ctx;
		const col = lit ? this.theme.accent : this.theme.muted;
		ctx.beginPath();
		ctx.moveTo(pts[0].x, pts[0].y);
		// Smooth through the dagre points with quadratic joins.
		for (let i = 1; i < pts.length - 1; i++) {
			const mx = (pts[i].x + pts[i + 1].x) / 2;
			const my = (pts[i].y + pts[i + 1].y) / 2;
			ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
		}
		const last = pts[pts.length - 1];
		ctx.lineTo(last.x, last.y);
		ctx.strokeStyle = col;
		ctx.globalAlpha = lit ? 1 : 0.55;
		ctx.lineWidth = lit ? 1.8 : 1.1;
		ctx.stroke();
		const prev = pts[pts.length - 2];
		const ang = Math.atan2(last.y - prev.y, last.x - prev.x);
		ctx.beginPath();
		ctx.moveTo(last.x, last.y);
		ctx.lineTo(
			last.x - 7 * Math.cos(ang - 0.4),
			last.y - 7 * Math.sin(ang - 0.4),
		);
		ctx.lineTo(
			last.x - 7 * Math.cos(ang + 0.4),
			last.y - 7 * Math.sin(ang + 0.4),
		);
		ctx.closePath();
		ctx.fillStyle = col;
		ctx.fill();
		ctx.globalAlpha = 1;
	}

	private drawItem(
		it: Item,
		text: boolean,
		selected: boolean,
		hovered: boolean,
		badges?: string[],
	): void {
		const ctx = this.ctx;
		const th = this.theme;
		const colour = ROLE_COLOURS[it.role];
		const stroke = selected ? th.accent : hovered ? colour : th.faint;
		const lw = selected ? 2.2 : hovered ? 1.6 : 1;
		if (it.kind === "circle") {
			const cx = it.x + it.w / 2;
			const cy = it.y + it.h / 2;
			ctx.beginPath();
			ctx.arc(cx, cy, it.w / 2, 0, Math.PI * 2);
			ctx.fillStyle = th.card;
			ctx.fill();
			ctx.strokeStyle = selected ? th.accent : th.muted;
			ctx.lineWidth = lw;
			ctx.stroke();
			ctx.fillStyle = th.text;
			ctx.font = `700 14px ${SANS}`;
			ctx.textAlign = "center";
			ctx.textBaseline = "middle";
			ctx.fillText(it.title, cx, cy + 0.5);
			return;
		}
		const pill = it.kind === "input" || it.kind === "output";
		roundRect(ctx, it.x, it.y, it.w, it.h, pill ? it.h / 2 : 6);
		ctx.fillStyle = pill ? th.accentSoft : th.card;
		ctx.fill();
		ctx.strokeStyle = stroke;
		ctx.lineWidth = lw;
		ctx.stroke();
		if (!pill) {
			ctx.save();
			roundRect(ctx, it.x, it.y, it.w, it.h, 6);
			ctx.clip();
			ctx.fillStyle = colour;
			ctx.fillRect(it.x, it.y, it.kind === "module" ? 5 : 4, it.h);
			ctx.restore();
		}
		if (it.kind === "module")
			this.drawToggle(it.x + it.w, it.y, "+", ROLE_COLOURS.module);
		if (!text) return;
		ctx.textAlign = pill ? "center" : "left";
		ctx.textBaseline = "middle";
		const x = pill ? it.x + it.w / 2 : it.x + 12;
		const two = it.subtitle && !pill;
		ctx.font = `600 11.5px ${MONO}`;
		ctx.fillStyle = th.text;
		const title = pill && it.subtitle ? `${it.title} ${it.subtitle}` : it.title;
		ctx.fillText(title, x, it.y + (two ? it.h / 2 - 7 : it.h / 2));
		if (two) {
			ctx.font = `400 10px ${MONO}`;
			ctx.fillStyle = th.muted;
			ctx.fillText(it.subtitle, x, it.y + it.h / 2 + 8);
		}
		if (it.params.length && !pill) {
			// A small dot: this card has weights to pick.
			ctx.beginPath();
			ctx.arc(it.x + it.w - 8, it.y + it.h - 8, 2.5, 0, Math.PI * 2);
			ctx.fillStyle = ROLE_COLOURS.param;
			ctx.fill();
		}
		if (badges?.length) {
			let bx = it.x + it.w - 4;
			for (const label of badges) {
				const bw = 8 + label.length * 7;
				bx -= bw;
				roundRect(ctx, bx, it.y - 9, bw, 16, 8);
				ctx.fillStyle = label.startsWith("X") ? "#d9480f" : "#2b8a3e";
				ctx.fill();
				ctx.fillStyle = "#fff";
				ctx.font = `700 10px ${SANS}`;
				ctx.textAlign = "center";
				ctx.fillText(label, bx + bw / 2, it.y - 0.5);
				bx -= 3;
			}
		}
	}
}

function toggleRect(right: number, top: number) {
	return { x: right - 20, y: top + 4, w: 15, h: 15 };
}

function inside(
	x: number,
	y: number,
	r: { x: number; y: number; w: number; h: number },
) {
	return x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
}

function sameHit(a: Hit | null, b: Hit | null): boolean {
	if (!a || !b) return a === b;
	if (a.type !== b.type) return false;
	if (a.type === "item" && b.type === "item") return a.item.id === b.item.id;
	if (a.type === "toggle" && b.type === "toggle") return a.path === b.path;
	if (a.type === "box" && b.type === "box") return a.box.path === b.box.path;
	return false;
}

export function roundRect(
	ctx: CanvasRenderingContext2D,
	x: number,
	y: number,
	w: number,
	h: number,
	r: number,
): void {
	ctx.beginPath();
	ctx.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2));
}

export function esc(s: string): string {
	return s.replace(
		/[&<>"]/g,
		(c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c,
	);
}
