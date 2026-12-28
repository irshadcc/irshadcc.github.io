// A small orthographic 3D-to-SVG sketchpad for scenes.ts. World z is up.
// `az` and `el` place the viewer; screen depth is dropped, not divided out.
import { type M4, type V3, direction, origin, point } from "./frames.ts";

export type View = { az: number; el: number };
type P2 = [number, number];
const f1 = (n: number) => n.toFixed(1);

export class Sketch {
	private out: string[] = [];
	private r: V3;
	private u: V3;
	private scale: number;
	private at: P2;
	private centre: V3;
	constructor(view: View, scale: number, at: P2, centre: V3 = [0, 0, 0]) {
		this.scale = scale;
		this.at = at;
		this.centre = centre;
		const [a, e] = [(view.az * Math.PI) / 180, (view.el * Math.PI) / 180];
		this.r = [-Math.sin(a), Math.cos(a), 0];
		this.u = [
			-Math.cos(a) * Math.sin(e),
			-Math.sin(a) * Math.sin(e),
			Math.cos(e),
		];
	}
	to(p: V3): P2 {
		const d = p.map((v, i) => v - this.centre[i]);
		const dot = (q: V3) => d[0] * q[0] + d[1] * q[1] + d[2] * q[2];
		return [
			this.at[0] + this.scale * dot(this.r),
			this.at[1] - this.scale * dot(this.u),
		];
	}
	path(ps: V3[], cls: string, close = false) {
		const d = ps.map((p) => this.to(p).map(f1).join(",")).join("L");
		this.out.push(`<path d="M${d}${close ? "Z" : ""}" class="${cls}"/>`);
	}
	dot(p: V3, r: number, cls: string) {
		const [x, y] = this.to(p);
		this.out.push(
			`<circle cx="${f1(x)}" cy="${f1(y)}" r="${r}" class="${cls}"/>`,
		);
	}
	text(p: V3, s: string, dx = 0, dy = 0, cls = "") {
		const [x, y] = this.to(p);
		this.out.push(label(x + dx, y + dy, s, cls));
	}
	arrow(a: V3, b: V3, cls: string, name = "") {
		const [p, q] = [this.to(a), this.to(b)];
		const [dx, dy] = [q[0] - p[0], q[1] - p[1]];
		const n = Math.hypot(dx, dy);
		if (n < 3) {
			this.dot(b, 3, `${cls} fl-tip`);
			if (name) this.out.push(label(q[0] + 9, q[1] - 7, name, cls));
			return;
		}
		const [ux, uy] = [dx / n, dy / n];
		const h = Math.min(8, n / 2);
		const [bx, by] = [q[0] - ux * h, q[1] - uy * h];
		const w = h * 0.45;
		this.out.push(
			`<path d="M${f1(p[0])},${f1(p[1])}L${f1(bx)},${f1(by)}" class="${cls}"/>`,
			`<path d="M${f1(q[0])},${f1(q[1])}L${f1(bx - uy * w)},${f1(by + ux * w)}L${f1(bx + uy * w)},${f1(by - ux * w)}Z" class="${cls} fl-tip"/>`,
		);
		if (name)
			this.out.push(label(q[0] + ux * 10, q[1] + uy * 10 + 5, name, cls));
	}
	/** The three axes of a frame. `names` = "" hides the labels. */
	frame(T: M4, len: number, names = "xyz", cls = "") {
		const o = origin(T);
		for (const i of [0, 1, 2]) {
			const e: V3 = [0, 0, 0];
			e[i] = len;
			this.arrow(o, point(T, e), `fl-${"xyz"[i]} ${cls}`, names[i] ?? "");
		}
	}
	/** Dashed staircase from the origin of T to a point: x, then y, then z. */
	steps(T: M4, p: V3) {
		let from = origin(T);
		for (const i of [0, 1, 2]) {
			const e: V3 = [0, 0, 0];
			e[i] = p[i];
			const d = direction(T, e);
			const next = from.map((v, k) => v + d[k]) as V3;
			this.path([from, next], `fl-${"xyz"[i]} fl-dash`);
			from = next;
		}
	}
	box(T: M4, lo: V3, hi: V3, cls: string) {
		const c = (i: number, j: number, k: number) =>
			point(T, [i ? hi[0] : lo[0], j ? hi[1] : lo[1], k ? hi[2] : lo[2]]);
		for (const s of [0, 1]) {
			this.path([c(s, 0, 0), c(s, 1, 0), c(s, 1, 1), c(s, 0, 1)], cls, true);
			this.path([c(0, s, 0), c(1, s, 0), c(1, s, 1), c(0, s, 1)], cls, true);
			this.path([c(0, 0, s), c(1, 0, s), c(1, 1, s), c(0, 1, s)], cls, true);
		}
	}
	/** Floor grid with one-metre (or `step`) spacing. */
	grid(x0: number, x1: number, y0: number, y1: number, step = 1) {
		for (let x = x0; x <= x1 + 1e-9; x += step)
			this.path(
				[
					[x, y0, 0],
					[x, y1, 0],
				],
				"fl-grid",
			);
		for (let y = y0; y <= y1 + 1e-9; y += step)
			this.path(
				[
					[x0, y, 0],
					[x1, y, 0],
				],
				"fl-grid",
			);
	}
	/** Circle of radius r in the plane spanned by axes i and j of T. */
	ring(T: M4, r: number, i: number, j: number, cls: string) {
		const ps = Array.from({ length: 49 }, (_, k) => {
			const e: V3 = [0, 0, 0];
			e[i] = r * Math.cos((k * Math.PI) / 24);
			e[j] = r * Math.sin((k * Math.PI) / 24);
			return point(T, e);
		});
		this.path(ps, cls);
	}
	get svg() {
		return this.out.join("");
	}
}

export const label = (x: number, y: number, s: string, cls = "") =>
	`<text x="${f1(x)}" y="${f1(y)}" class="${cls}">${s}</text>`;
