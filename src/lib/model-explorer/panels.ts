// Canvas helpers for the explorer's bottom panels:
//   MatrixCanvas   a matrix as a diverging heat map (weights, activations); hover reads a cell,
//                  click picks it; marked cells (the chosen surface axes) are outlined
//   PointsCanvas   2-D points coloured by class over the model's class-probability field;
//                  click a point to select that input
//   drawImage      a 1 × H × W image as grey pixels
// Colours follow the site theme through CSS variables (see graphView.readTheme).

import type { Field, Sample } from "./api";
import { type Theme, readTheme } from "./graphView";

export const CLASS_COLOURS = [
	"#3f7fb5",
	"#c2793a",
	"#6c9a5b",
	"#8a63a8",
	"#b84f63",
	"#b5a24a",
];

const NEG = [33, 102, 172];
const POS = [178, 24, 43];

function hexRgb(hex: string): number[] {
	const h = hex.replace("#", "");
	const f =
		h.length === 3
			? h
					.split("")
					.map((c) => c + c)
					.join("")
			: h;
	return [0, 2, 4].map((i) => Number.parseInt(f.slice(i, i + 2), 16));
}

function mix(a: number[], b: number[], t: number): string {
	return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
}

/** Diverging colour for v in [-m, m]: blue below 0, the card colour at 0, red above. */
export function diverging(v: number, m: number, mid: number[]): string {
	const t = m > 0 ? Math.max(-1, Math.min(1, v / m)) : 0;
	return t < 0 ? mix(mid, NEG, -t) : mix(mid, POS, t);
}

export interface MatrixData {
	rows: number;
	cols: number;
	/** Row-major, rows × cols. */
	values: number[];
}

export interface Mark {
	label: string;
	colour: string;
}

export interface MatrixCanvasOptions {
	onPick?: (flat: number, r: number, c: number) => void;
	onHover?: (
		cell: { r: number; c: number; v: number; flat: number } | null,
	) => void;
	maxCell?: number;
	minCell?: number;
	/** Largest drawn height before the host scrolls. */
	maxHeight?: number;
}

export class MatrixCanvas {
	readonly canvas: HTMLCanvasElement;
	private data: MatrixData | null = null;
	private marks = new Map<number, Mark[]>();
	private cell = 8;
	private pad = { l: 0, t: 0 };
	private hoverCell: number | null = null;
	private scaleMax = 1;
	private theme: Theme;

	constructor(
		private host: HTMLElement,
		private opts: MatrixCanvasOptions = {},
	) {
		this.canvas = document.createElement("canvas");
		this.canvas.className = "mx-matrix";
		host.appendChild(this.canvas);
		this.theme = readTheme(host);
		const at = (e: MouseEvent) => {
			if (!this.data) return null;
			const r = this.canvas.getBoundingClientRect();
			const c = Math.floor((e.clientX - r.left - this.pad.l) / this.cell);
			const rr = Math.floor((e.clientY - r.top - this.pad.t) / this.cell);
			if (c < 0 || rr < 0 || c >= this.data.cols || rr >= this.data.rows)
				return null;
			return {
				r: rr,
				c,
				flat: rr * this.data.cols + c,
				v: this.data.values[rr * this.data.cols + c],
			};
		};
		this.canvas.addEventListener("pointermove", (e) => {
			const h = at(e);
			const flat = h?.flat ?? null;
			if (flat !== this.hoverCell) {
				this.hoverCell = flat;
				this.draw();
			}
			this.canvas.style.cursor =
				h && this.opts.onPick ? "crosshair" : "default";
			this.opts.onHover?.(h);
		});
		this.canvas.addEventListener("pointerleave", () => {
			this.hoverCell = null;
			this.draw();
			this.opts.onHover?.(null);
		});
		this.canvas.addEventListener("click", (e) => {
			const h = at(e);
			if (h) this.opts.onPick?.(h.flat, h.r, h.c);
		});
	}

	set(
		data: MatrixData | null,
		marks: Map<number, Mark[]> = new Map(),
		scaleMax?: number,
	): void {
		this.data = data;
		this.marks = marks;
		if (data) {
			let m = 0;
			for (const v of data.values) m = Math.max(m, Math.abs(v));
			this.scaleMax = scaleMax ?? m;
		}
		this.draw();
	}

	setMarks(marks: Map<number, Mark[]>): void {
		this.marks = marks;
		this.draw();
	}

	draw(): void {
		const c = this.canvas;
		const ctx = c.getContext("2d");
		if (!ctx) return;
		this.theme = readTheme(this.host);
		const d = this.data;
		if (!d) {
			c.width = c.height = 0;
			c.style.width = c.style.height = "0px";
			return;
		}
		const avail = Math.max(60, this.host.clientWidth - 4);
		const labels = d.rows > 1;
		this.pad = { l: labels ? 22 : 2, t: 14 };
		const cell = Math.max(
			this.opts.minCell ?? 3,
			Math.min(
				this.opts.maxCell ?? 24,
				Math.floor((avail - this.pad.l - 2) / d.cols),
			),
		);
		this.cell = cell;
		const w = this.pad.l + d.cols * cell + 2;
		const h = this.pad.t + d.rows * cell + 2;
		const dpr = Math.min(2, window.devicePixelRatio || 1);
		c.width = Math.round(w * dpr);
		c.height = Math.round(h * dpr);
		c.style.width = `${w}px`;
		c.style.height = `${h}px`;
		ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
		const mid = hexRgb(
			this.theme.card.startsWith("#") ? this.theme.card : "#ffffff",
		);
		for (let r = 0; r < d.rows; r++)
			for (let k = 0; k < d.cols; k++) {
				ctx.fillStyle = diverging(d.values[r * d.cols + k], this.scaleMax, mid);
				ctx.fillRect(
					this.pad.l + k * cell,
					this.pad.t + r * cell,
					cell - (cell > 5 ? 1 : 0),
					cell - (cell > 5 ? 1 : 0),
				);
			}
		// Index ticks every 4 / 8 / ... cells.
		ctx.fillStyle = this.theme.muted;
		ctx.font = "9px ui-monospace, Menlo, monospace";
		ctx.textBaseline = "alphabetic";
		const step = Math.max(1, 2 ** Math.ceil(Math.log2(28 / cell)));
		ctx.textAlign = "center";
		for (let k = 0; k < d.cols; k += step)
			ctx.fillText(String(k), this.pad.l + k * cell + cell / 2, 10);
		if (labels) {
			ctx.textAlign = "right";
			ctx.textBaseline = "middle";
			for (let r = 0; r < d.rows; r += step)
				ctx.fillText(
					String(r),
					this.pad.l - 4,
					this.pad.t + r * cell + cell / 2,
				);
		}
		const outline = (flat: number, colour: string, lw: number) => {
			const r = Math.floor(flat / d.cols);
			const k = flat % d.cols;
			ctx.strokeStyle = colour;
			ctx.lineWidth = lw;
			ctx.strokeRect(
				this.pad.l + k * cell - 0.5,
				this.pad.t + r * cell - 0.5,
				cell,
				cell,
			);
		};
		if (this.hoverCell !== null) outline(this.hoverCell, this.theme.text, 1.2);
		for (const [flat, ms] of this.marks) {
			outline(flat, ms[0].colour, 2.4);
			if (cell >= 11) {
				const r = Math.floor(flat / d.cols);
				const k = flat % d.cols;
				ctx.fillStyle = ms[0].colour;
				ctx.font = `700 ${Math.min(11, cell - 2)}px Inter, Helvetica, sans-serif`;
				ctx.textAlign = "center";
				ctx.textBaseline = "middle";
				ctx.fillText(
					ms.map((m) => m.label).join(""),
					this.pad.l + k * cell + cell / 2,
					this.pad.t + r * cell + cell / 2,
				);
			}
		}
	}
}

// ------------------------------------------------------------------------- points

export interface PointsCanvasOptions {
	onPick?: (index: number) => void;
	size?: number;
}

export class PointsCanvas {
	readonly canvas: HTMLCanvasElement;
	private points: Sample[] = [];
	private field: Field | null = null;
	private selected = -1;
	private bounds: { x0: number; x1: number; y0: number; y1: number } = {
		x0: -2,
		x1: 2,
		y0: -2,
		y1: 2,
	};
	private size: number;

	constructor(
		private host: HTMLElement,
		private opts: PointsCanvasOptions = {},
	) {
		this.size = opts.size ?? 260;
		this.canvas = document.createElement("canvas");
		this.canvas.className = "mx-points";
		host.appendChild(this.canvas);
		this.canvas.addEventListener("click", (e) => {
			const r = this.canvas.getBoundingClientRect();
			const px = e.clientX - r.left;
			const py = e.clientY - r.top;
			let best = -1;
			let bd = 12 * 12;
			for (const p of this.points) {
				const [x, y] = p.x as [number, number];
				const [sx, sy] = this.toScreen(x, y);
				const d = (sx - px) ** 2 + (sy - py) ** 2;
				if (d < bd) {
					bd = d;
					best = p.index;
				}
			}
			if (best >= 0) this.opts.onPick?.(best);
		});
	}

	set(points: Sample[], field: Field | null, selected: number): void {
		this.points = points;
		this.field = field ?? this.field;
		this.selected = selected;
		if (this.field) {
			this.bounds = {
				x0: this.field.xRange[0],
				x1: this.field.xRange[1],
				y0: this.field.yRange[0],
				y1: this.field.yRange[1],
			};
		} else if (points.length) {
			const xs = points.map((p) => (p.x as number[])[0]);
			const ys = points.map((p) => (p.x as number[])[1]);
			this.bounds = {
				x0: Math.min(...xs) - 0.3,
				x1: Math.max(...xs) + 0.3,
				y0: Math.min(...ys) - 0.3,
				y1: Math.max(...ys) + 0.3,
			};
		}
		this.draw();
	}

	private toScreen(x: number, y: number): [number, number] {
		const b = this.bounds;
		const s = this.size;
		return [
			((x - b.x0) / (b.x1 - b.x0)) * s,
			s - ((y - b.y0) / (b.y1 - b.y0)) * s,
		];
	}

	draw(): void {
		const s = this.size;
		const c = this.canvas;
		const dpr = Math.min(2, window.devicePixelRatio || 1);
		c.width = s * dpr;
		c.height = s * dpr;
		c.style.width = `${s}px`;
		c.style.height = `${s}px`;
		const ctx = c.getContext("2d");
		if (!ctx) return;
		ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
		const th = readTheme(this.host);
		ctx.fillStyle = th.card;
		ctx.fillRect(0, 0, s, s);
		const f = this.field;
		if (f) {
			const C = f.probs.length / (f.n * f.n);
			const cw = s / f.n;
			for (let j = 0; j < f.n; j++)
				for (let i = 0; i < f.n; i++) {
					let best = 0;
					let bp = -1;
					for (let k = 0; k < C; k++) {
						const p = f.probs[(j * f.n + i) * C + k];
						if (p > bp) {
							bp = p;
							best = k;
						}
					}
					ctx.fillStyle = CLASS_COLOURS[best % CLASS_COLOURS.length];
					// Confident regions darker; the boundary (p ≈ 1/C) fades out.
					ctx.globalAlpha =
						0.08 + 0.32 * Math.max(0, (bp - 1 / C) / (1 - 1 / C));
					ctx.fillRect(i * cw, s - (j + 1) * cw, cw + 0.5, cw + 0.5);
				}
			ctx.globalAlpha = 1;
		}
		for (const p of this.points) {
			const [x, y] = p.x as [number, number];
			const [sx, sy] = this.toScreen(x, y);
			const yc = p.y as number;
			ctx.beginPath();
			ctx.arc(sx, sy, 2.6, 0, Math.PI * 2);
			ctx.fillStyle = CLASS_COLOURS[yc % CLASS_COLOURS.length];
			ctx.fill();
			if (p.pred !== undefined && p.pred !== p.y) {
				ctx.strokeStyle = th.text;
				ctx.lineWidth = 0.8;
				ctx.stroke();
			}
		}
		const sel = this.points.find((p) => p.index === this.selected);
		if (sel) {
			const [x, y] = sel.x as [number, number];
			const [sx, sy] = this.toScreen(x, y);
			ctx.beginPath();
			ctx.arc(sx, sy, 7, 0, Math.PI * 2);
			ctx.strokeStyle = th.text;
			ctx.lineWidth = 2;
			ctx.stroke();
		}
		ctx.strokeStyle = th.faint;
		ctx.lineWidth = 1;
		ctx.strokeRect(0.5, 0.5, s - 1, s - 1);
	}
}

/** A 1 × H × W image (values in [0, 1]) as grey squares of `px` pixels. */
export function drawImage(
	canvas: HTMLCanvasElement,
	img: number[][][],
	px = 13,
): void {
	const plane = img[0];
	const h = plane.length;
	const w = plane[0].length;
	const dpr = Math.min(2, window.devicePixelRatio || 1);
	canvas.width = w * px * dpr;
	canvas.height = h * px * dpr;
	canvas.style.width = `${w * px}px`;
	canvas.style.height = `${h * px}px`;
	const ctx = canvas.getContext("2d");
	if (!ctx) return;
	ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
	for (let r = 0; r < h; r++)
		for (let c = 0; c < w; c++) {
			const g = Math.round(255 * (1 - plane[r][c]));
			ctx.fillStyle = `rgb(${g},${g},${g})`;
			ctx.fillRect(c * px, r * px, px, px);
		}
}
