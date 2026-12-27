// Scales, number formats and SVG drawing for DataPlot.astro: measured points and lines from plain
// data, on linear or log axes. drawPlot returns SVG as a string, so the same code draws the chart
// at build time and again in the browser at the figure's real width; text then keeps its size on
// a phone instead of shrinking with the picture. DataBars and HeatTable share the formats.

export type Format = "number" | "percent" | "times";

/** 1, 2, 3: the site's chart colours in fixed order. muted: context, such as a theory line. */
export type Tone = 1 | 2 | 3 | "muted";

export interface Axis {
	min: number;
	max: number;
	ticks: number[];
	label?: string;
	/** Name of the axis in the hover readout and the table, if the label is too long for it. */
	short?: string;
	log?: boolean;
	format?: Format;
}

export interface DataSeries {
	name: string;
	points: [number, number][];
	tone?: Tone;
	/** Join the points with a line (default true). */
	line?: boolean;
	/** Mark every point with a dot. */
	dots?: boolean;
	dashed?: boolean;
	/** Writes a name into the plot, at a position given in data units. */
	label?: {
		x: number;
		y: number;
		text?: string;
		anchor?: "start" | "middle" | "end";
	};
	/** Drawn, but left out of the legend, the hover readout and the table. */
	quiet?: boolean;
}

/** A dashed line across the plot at x or at y. */
export interface RefLine {
	x?: number;
	y?: number;
	text?: string;
}

export interface PlotSpec {
	x: Axis;
	y: Axis;
	series: DataSeries[];
	refs?: RefLine[];
	height?: number;
}

export interface PlotLayout {
	left: number;
	right: number;
	top: number;
	bottom: number;
	X: (v: number) => number;
	Y: (v: number) => number;
}

/** Three significant digits, thousands separated, no trailing zeros. */
export function show(v: number, format: Format = "number"): string {
	if (format === "percent") return `${Math.round(v * 100) || 0}%`;
	const n =
		Math.abs(v) >= 1000
			? Math.round(v).toLocaleString("en-US")
			: String(Number(v.toPrecision(3)));
	return (format === "times" ? `${n}×` : n).replace("-", "−");
}

/** Position of v between the ends of an axis, 0 to 1. */
export function fraction(v: number, a: Axis): number {
	return a.log
		? Math.log(v / a.min) / Math.log(a.max / a.min)
		: (v - a.min) / (a.max - a.min);
}

const CHAR = 6.2;

export function plotLayout(spec: PlotSpec, width: number): PlotLayout {
	const height = spec.height ?? 280;
	const widest = Math.max(
		...spec.y.ticks.map((t) => show(t, spec.y.format).length),
	);
	const left = Math.ceil(widest * CHAR) + 14 + (spec.y.label ? 16 : 0);
	const right = width - 16;
	const top = 14;
	const bottom = height - (spec.x.label ? 42 : 26);
	return {
		left,
		right,
		top,
		bottom,
		X: (v) => left + fraction(v, spec.x) * (right - left),
		Y: (v) => bottom - fraction(v, spec.y) * (bottom - top),
	};
}

/** Every k-th tick, with the smallest k that leaves room for the labels. */
export function visibleTicks(a: Axis, length: number): number[] {
	const need =
		Math.max(...a.ticks.map((t) => show(t, a.format).length)) * CHAR + 10;
	const pos = a.ticks.map((t) => fraction(t, a) * length);
	for (let k = 1; k < a.ticks.length; k++) {
		const kept = pos.filter((_, i) => i % k === 0);
		if (kept.every((p, i) => i === 0 || Math.abs(p - kept[i - 1]) >= need))
			return a.ticks.filter((_, i) => i % k === 0);
	}
	return a.ticks.slice(0, 1);
}

/** Tone of the i-th series: its own, or its place among the series that carry a colour. */
export function toneOf(spec: PlotSpec, i: number): Tone {
	const own = spec.series[i].tone;
	if (own) return own;
	const before = spec.series.slice(0, i).filter((s) => !s.tone).length;
	return ((before % 3) + 1) as Tone;
}

/** The x values that at least one series was measured at, in order. */
export function measuredX(spec: PlotSpec): number[] {
	const xs = spec.series
		.filter((s) => !s.quiet)
		.flatMap((s) => s.points.map((p) => p[0]));
	return [...new Set(xs)].sort((a, b) => a - b);
}

/** One row per measured x: the x, then each series' value there, or null. */
export function plotRows(spec: PlotSpec): (number | null)[][] {
	const cols = spec.series
		.filter((s) => !s.quiet)
		.map((s) => new Map(s.points));
	return measuredX(spec).map((x) => [x, ...cols.map((c) => c.get(x) ?? null)]);
}

const esc = (s: string) =>
	s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const r = (v: number) => String(Math.round(v * 10) / 10);

/** The whole chart except for the hover marks, as the inside of an <svg> of this width. */
export function drawPlot(spec: PlotSpec, width: number): string {
	const g = plotLayout(spec, width);
	const height = spec.height ?? 280;
	const out: string[] = [];
	const line = (
		x1: number,
		y1: number,
		x2: number,
		y2: number,
		cls: string,
	) => {
		out.push(
			`<line x1="${r(x1)}" y1="${r(y1)}" x2="${r(x2)}" y2="${r(y2)}" class="${cls}"/>`,
		);
	};
	const text = (
		x: number,
		y: number,
		s: string,
		cls: string,
		anchor = "middle",
		more = "",
	) => {
		out.push(
			`<text x="${r(x)}" y="${r(y)}" class="${cls}" text-anchor="${anchor}"${more}>${esc(s)}</text>`,
		);
	};

	for (const t of spec.y.ticks) {
		line(g.left, g.Y(t), g.right, g.Y(t), "dp-grid");
		text(g.left - 7, g.Y(t) + 4, show(t, spec.y.format), "dp-tick", "end");
	}
	for (const t of visibleTicks(spec.x, g.right - g.left))
		text(g.X(t), g.bottom + 16, show(t, spec.x.format), "dp-tick");
	if (spec.x.label)
		text((g.left + g.right) / 2, height - 7, spec.x.label, "dp-name");
	if (spec.y.label) {
		const cy = (g.top + g.bottom) / 2;
		text(
			12,
			cy,
			spec.y.label,
			"dp-name",
			"middle",
			` transform="rotate(-90 12 ${r(cy)})"`,
		);
	}
	for (const q of spec.refs ?? []) {
		if (q.x !== undefined) line(g.X(q.x), g.top, g.X(q.x), g.bottom, "dp-ref");
		if (q.y !== undefined) line(g.left, g.Y(q.y), g.right, g.Y(q.y), "dp-ref");
	}
	spec.series.forEach((s, i) => {
		const tone = `t${toneOf(spec, i)}`;
		if (s.line !== false) {
			const d = s.points
				.map(([x, y], k) => `${k ? "L" : "M"}${r(g.X(x))} ${r(g.Y(y))}`)
				.join("");
			out.push(
				`<path d="${d}" class="dp-line ${tone}${s.dashed ? " dashed" : ""}"/>`,
			);
		}
		if (s.dots)
			for (const [x, y] of s.points)
				out.push(
					`<circle cx="${r(g.X(x))}" cy="${r(g.Y(y))}" r="4" class="dp-dot ${tone}"/>`,
				);
	});
	// Words last, so that lines never cover them.
	for (const q of spec.refs ?? []) {
		if (!q.text) continue;
		if (q.x !== undefined) {
			const flip = g.X(q.x) > g.right - q.text.length * CHAR - 8;
			text(
				g.X(q.x) + (flip ? -5 : 5),
				g.top + 10,
				q.text,
				"dp-note",
				flip ? "end" : "start",
			);
		} else if (q.y !== undefined)
			text(g.right, g.Y(q.y) - 5, q.text, "dp-note", "end");
	}
	for (const s of spec.series)
		if (s.label)
			text(
				g.X(s.label.x),
				g.Y(s.label.y),
				s.label.text ?? s.name,
				"dp-label",
				s.label.anchor ?? "start",
			);
	return out.join("");
}
