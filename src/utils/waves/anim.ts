// Browser helpers shared by the wave figures: a play / pause button tied to a time slider,
// arrows, and wavy "photon" paths.
import { el } from "../sampling/plot";

export const val = (fig: Element, cls: string) =>
	Number(fig.querySelector<HTMLInputElement>(`.i-${cls}`)?.value);

export function put(fig: Element, cls: string, text: string) {
	for (const e of fig.querySelectorAll(`.${cls}`)) e.textContent = text;
}

/**
 * Wires the `.wv-play` button to the `.i-time` slider: playing moves the slider from its minimum
 * to its maximum in `seconds`, then starts again. Nothing moves until the reader presses play.
 */
export function bindTime(fig: HTMLElement, seconds: number, draw: () => void) {
	const btn = fig.querySelector<HTMLButtonElement>(".wv-play");
	const time = fig.querySelector<HTMLInputElement>(".i-time");
	if (!btn || !time) return;
	const lo = Number(time.min);
	const span = Number(time.max) - lo;
	let last: number | undefined;
	let raf = 0;
	const stop = () => {
		cancelAnimationFrame(raf);
		last = undefined;
		btn.textContent = "Play";
	};
	const tick = (now: number) => {
		const step =
			last === undefined ? 0 : ((now - last) / 1000 / seconds) * span;
		last = now;
		time.value = String(lo + ((Number(time.value) - lo + step) % span));
		draw();
		raf = requestAnimationFrame(tick);
	};
	btn.addEventListener("click", () => {
		if (last !== undefined) return stop();
		last = performance.now();
		btn.textContent = "Pause";
		raf = requestAnimationFrame(tick);
	});
	time.addEventListener("input", stop);
}

export function arrow(
	g: Element,
	x1: number,
	y1: number,
	x2: number,
	y2: number,
	cls = "arrow",
	head = "arrow-head",
) {
	const len = Math.hypot(x2 - x1, y2 - y1);
	if (len < 1.5) return;
	const [ux, uy] = [(x2 - x1) / len, (y2 - y1) / len];
	const h = Math.min(7, len * 0.6);
	const [bx, by] = [x2 - ux * h, y2 - uy * h];
	el("line", { x1, y1, x2: bx, y2: by, class: cls }, g);
	el(
		"path",
		{
			d: `M${x2},${y2}L${bx - uy * h * 0.5},${by + ux * h * 0.5}L${bx + uy * h * 0.5},${by - ux * h * 0.5}Z`,
			class: head,
		},
		g,
	);
}

/** A wavy arrow of length `len` starting at (x, y) and pointing at `deg` (0 = right, 90 = up). */
export function photon(
	g: Element,
	x: number,
	y: number,
	len: number,
	deg = 0,
	wave = 9,
) {
	let d = "M0,0";
	for (let s = 1; s <= len - 7; s++)
		d += `L${s},${(-4 * Math.sin((2 * Math.PI * s) / wave)).toFixed(2)}`;
	const p = el("g", { transform: `translate(${x} ${y}) rotate(${-deg})` }, g);
	el("path", { d, class: "light" }, p);
	el(
		"path",
		{ d: `M${len},0L${len - 8},-4.5L${len - 8},4.5Z`, class: "light-fill" },
		p,
	);
}
