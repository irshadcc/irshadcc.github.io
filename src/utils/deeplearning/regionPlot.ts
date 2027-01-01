// Drawing for RegionPlot.astro: areas of the plane coloured by class, level lines of functions,
// points and labels, returned as an SVG string at build time.

/** 0, 1, 2: a class colour. "none": no single class wins (hatched). */
export type RegionClass = 0 | 1 | 2 | "none";

export interface RegionPanel {
	title: string;
	x: [number, number];
	y: [number, number];
	xLabel?: string;
	yLabel?: string;
	/** Class at a point, and the strength of its colour from 0 to 1 (default 0.5). */
	region?: (x: number, y: number) => { k: RegionClass; strength?: number };
	/** Lines where f(x, y) = 0. `tone` is a class colour; the default is the text colour. */
	lines?: {
		f: (x: number, y: number) => number;
		tone?: 0 | 1 | 2;
		thin?: boolean;
	}[];
	points?: { x: number; y: number; k: 0 | 1 | 2 }[];
	segments?: { from: [number, number]; to: [number, number] }[];
	labels?: { x: number; y: number; text: string }[];
	/** Small crosses, such as the centres of basis functions. */
	crosses?: [number, number][];
	/** Grid cells per axis for tracing `lines` (default 90); choose it so that corners fall on nodes. */
	grid?: number;
}

const W = 320;
const H = 300;
const BOX = { x: 34, y: 24, w: 276, h: 236 };
const LEVELS = 8;
const r1 = (v: number) => String(Math.round(v * 10) / 10);
const esc = (s: string) =>
	s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** Segments where f = 0 on an n × n grid (marching squares with linear interpolation). */
export function zeroLine(
	f: (x: number, y: number) => number,
	x: [number, number],
	y: [number, number],
	n = 90,
): [number, number, number, number][] {
	const X = (i: number) => x[0] + ((x[1] - x[0]) * i) / n;
	const Y = (j: number) => y[0] + ((y[1] - y[0]) * j) / n;
	const v = Array.from({ length: n + 1 }, (_, j) =>
		Array.from({ length: n + 1 }, (_, i) => f(X(i), Y(j))),
	);
	const out: [number, number, number, number][] = [];
	for (let j = 0; j < n; j++)
		for (let i = 0; i < n; i++) {
			const c = [
				[i, j],
				[i + 1, j],
				[i + 1, j + 1],
				[i, j + 1],
			];
			const hits: [number, number][] = [];
			for (let e = 0; e < 4; e++) {
				const [ai, aj] = c[e];
				const [bi, bj] = c[(e + 1) % 4];
				const [va, vb] = [v[aj][ai], v[bj][bi]];
				if (va > 0 === vb > 0) continue;
				const s = va / (va - vb);
				hits.push([X(ai + s * (bi - ai)), Y(aj + s * (bj - aj))]);
			}
			for (let h = 0; h + 1 < hits.length; h += 2)
				out.push([...hits[h], ...hits[h + 1]]);
		}
	return out;
}

/** One panel as the inside of a 320 × 300 <svg>. `id` keeps the hatch pattern unique. */
export function drawRegions(p: RegionPanel, id: string): string {
	const sx = (v: number) => BOX.x + ((v - p.x[0]) / (p.x[1] - p.x[0])) * BOX.w;
	const sy = (v: number) =>
		BOX.y + BOX.h - ((v - p.y[0]) / (p.y[1] - p.y[0])) * BOX.h;
	const out: string[] = [
		`<defs><pattern id="${id}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="rp-hatch"/></pattern></defs>`,
		`<text x="${BOX.x + BOX.w / 2}" y="15" class="rp-title" text-anchor="middle">${esc(p.title)}</text>`,
	];
	const region = p.region;
	if (region) {
		// Cells of 2 × 2 units, joined into one path per colour and strength.
		const step = 2;
		const paths = new Map<string, string>();
		for (let py = 0; py < BOX.h; py += step) {
			let start = 0;
			let key = "";
			const flush = (end: number) => {
				if (!key) return;
				const d = `M${BOX.x + start} ${BOX.y + py}h${end - start}v${step}h${start - end}z`;
				paths.set(key, (paths.get(key) ?? "") + d);
			};
			for (let px = 0; px < BOX.w; px += step) {
				const x = p.x[0] + ((px + step / 2) / BOX.w) * (p.x[1] - p.x[0]);
				const y = p.y[1] - ((py + step / 2) / BOX.h) * (p.y[1] - p.y[0]);
				const q = region(x, y);
				const now = `${q.k}|${Math.round((q.strength ?? 0.5) * LEVELS)}`;
				if (now !== key) {
					flush(px);
					start = px;
					key = now;
				}
			}
			flush(BOX.w);
		}
		for (const [key, d] of paths) {
			const [k, level] = key.split("|");
			out.push(
				k === "none"
					? `<path d="${d}" fill="url(#${id})"/>`
					: `<path d="${d}" class="rp-fill c${k}" fill-opacity="${r1((0.6 * Number(level)) / LEVELS + 0.049)}" shape-rendering="crispEdges"/>`,
			);
		}
	}
	const tick = (a: [number, number]) => {
		const s = [0.25, 0.5, 1, 2, 5].find((t) => (a[1] - a[0]) / t <= 6) ?? 10;
		const ts: number[] = [];
		for (let t = Math.ceil(a[0] / s - 1e-9) * s; t <= a[1] + 1e-9; t += s)
			ts.push(Number(t.toFixed(6)));
		return ts;
	};
	const name = (t: number) => String(t).replace("-", "−");
	for (const t of tick(p.x))
		out.push(
			`<text x="${r1(sx(t))}" y="${BOX.y + BOX.h + 14}" class="smp-tick" text-anchor="middle">${name(t)}</text>`,
		);
	for (const t of tick(p.y))
		out.push(
			`<text x="${BOX.x - 5}" y="${r1(sy(t) + 3.5)}" class="smp-tick" text-anchor="end">${name(t)}</text>`,
		);
	out.push(
		`<text x="${BOX.x + BOX.w / 2}" y="${H - 8}" class="smp-label" text-anchor="middle">${esc(p.xLabel ?? "x₁")}</text>`,
		`<text x="9" y="${BOX.y + BOX.h / 2}" class="smp-label" text-anchor="middle" transform="rotate(-90 9 ${BOX.y + BOX.h / 2})">${esc(p.yLabel ?? "x₂")}</text>`,
	);
	for (const l of p.lines ?? []) {
		const d = zeroLine(l.f, p.x, p.y, p.grid)
			.map(
				([a, b, c, e]) =>
					`M${r1(sx(a))} ${r1(sy(b))}L${r1(sx(c))} ${r1(sy(e))}`,
			)
			.join("");
		const cls = `rp-line${l.tone === undefined ? "" : ` c${l.tone}`}${l.thin ? " thin" : ""}`;
		out.push(`<path d="${d}" class="${cls}"/>`);
	}
	for (const s of p.segments ?? [])
		out.push(
			`<line x1="${r1(sx(s.from[0]))}" y1="${r1(sy(s.from[1]))}" x2="${r1(sx(s.to[0]))}" y2="${r1(sy(s.to[1]))}" class="rp-line thin"/>`,
		);
	for (const q of p.points ?? [])
		out.push(
			`<circle cx="${r1(sx(q.x))}" cy="${r1(sy(q.y))}" r="3" class="rp-point c${q.k}"/>`,
		);
	for (const [x, y] of p.crosses ?? [])
		out.push(
			`<path d="M${r1(sx(x) - 5)} ${r1(sy(y))}h10M${r1(sx(x))} ${r1(sy(y) - 5)}v10" class="rp-line"/>`,
		);
	for (const l of p.labels ?? [])
		out.push(
			`<text x="${r1(sx(l.x))}" y="${r1(sy(l.y))}" class="rp-label" text-anchor="middle">${esc(l.text)}</text>`,
		);
	out.push(
		`<rect x="${BOX.x}" y="${BOX.y}" width="${BOX.w}" height="${BOX.h}" class="smp-plotbox"/>`,
	);
	return out.join("");
}

export const viewBox = `0 0 ${W} ${H}`;
