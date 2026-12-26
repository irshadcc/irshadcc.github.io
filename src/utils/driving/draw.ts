// Browser-side drawing helpers shared by the driving figures: a metric top view and SVG marks.
import { el } from "../sampling/plot";
import { type Box3, corners } from "./driving";

export interface View {
	/** Metres to SVG units. Ego x points right and y up on the page. */
	sx: (x: number) => number;
	sy: (y: number) => number;
	k: number;
}

export function topView(
	x0: number,
	y0: number,
	k: number,
	left: number,
	bottom: number,
): View {
	return {
		sx: (x) => left + (x - x0) * k,
		sy: (y) => bottom - (y - y0) * k,
		k,
	};
}

export function poly(
	v: View,
	pts: readonly (readonly [number, number])[],
): string {
	return pts
		.map(([x, y]) => `${v.sx(x).toFixed(1)},${v.sy(y).toFixed(1)}`)
		.join(" ");
}

export function drawBox(
	parent: Element,
	v: View,
	b: Pick<Box3, "x" | "y" | "l" | "w" | "yaw"> & { vx?: number; vy?: number },
	cls: string,
	t = 0,
) {
	return el("polygon", { points: poly(v, corners(b, t)), class: cls }, parent);
}

/** The ego car as a solid footprint with a notch at the front, centred on the lidar. */
export function drawEgo(parent: Element, v: View, x = 0, y = 0) {
	el(
		"polygon",
		{
			points: poly(v, [
				[x - 2.3, y - 0.95],
				[x + 1.6, y - 0.95],
				[x + 2.3, y],
				[x + 1.6, y + 0.95],
				[x - 2.3, y + 0.95],
			]),
			class: "ego",
		},
		parent,
	);
}

/** Many small dots as one path, which stays fast for thousands of points. */
export function dots(
	parent: Element,
	v: View,
	pts: readonly { x: number; y: number }[],
	cls: string,
	r = 1.1,
	opacity = 1,
) {
	if (!pts.length) return;
	// Different elevations often hit the same x,y on a vertical wall.
	// Deduplicate only the projected marks, never the underlying measurements.
	const positions = new Set(
		pts.map((p) => `${(v.sx(p.x) - r).toFixed(1)},${v.sy(p.y).toFixed(1)}`),
	);
	const circle = `a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
	const d = Array.from(positions, (xy) => `M${xy}${circle}`).join("");
	el("path", { d, class: cls, opacity }, parent);
}

/** Clip everything drawn into the returned group to a rectangle. */
let clipId = 0;
export function clipped(
	svg: Element,
	x: number,
	y: number,
	w: number,
	h: number,
): SVGElement {
	const id = `drv-clip-${clipId++}`;
	const c = el("clipPath", { id }, el("defs", {}, svg));
	el("rect", { x, y, width: w, height: h }, c);
	return el("g", { "clip-path": `url(#${id})` }, svg);
}

export const input = (root: Element, name: string) =>
	Number(root.querySelector<HTMLInputElement>(`.i-${name}`)?.value ?? 0);

export const setText = (root: Element, sel: string, text: string) => {
	const e = root.querySelector(sel);
	if (e) e.textContent = text;
};
