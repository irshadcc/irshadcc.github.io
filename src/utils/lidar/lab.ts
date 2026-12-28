import {
	type Mode,
	projection,
	readouts,
	waveform,
	workedEquations,
} from "./diagrams";
import type { createView } from "./scene";

export function attach(fig: HTMLElement) {
	const mode = fig.dataset.view as Mode;
	const [first, second] = fig.querySelectorAll<HTMLInputElement>("input");
	const fields = fig.querySelectorAll<HTMLDivElement>(".ll-values div");
	const steps = fig.querySelectorAll<HTMLDivElement>(".ll-equations div");
	const canvas = fig.querySelector("canvas");
	const labels = fig.querySelector<HTMLElement>(".ll-labels");
	const svg = fig.querySelector<SVGElement>(".ll-fallback");
	const plot = fig.querySelector<SVGElement>(".ll-wave");
	const actions = fig.querySelector<HTMLElement>(".ll-actions");
	const help = fig.querySelector<HTMLElement>(".ll-help");
	const button = (action: string) =>
		fig.querySelector<HTMLButtonElement>(`[data-action="${action}"]`);
	const play = button("play");
	const above = button("above");
	const points = button("points");
	if (!canvas || !svg || !actions || !labels || !above || !help) return;
	let view: ReturnType<typeof createView>;
	let frame = 0;
	let cloud = false;
	let top = false;
	const setText = (node: Element | null, value: string) => {
		if (node && node.textContent !== value) node.textContent = value;
	};
	const refresh = () => {
		const a = first.valueAsNumber;
		const b = second.valueAsNumber;
		for (const input of [first, second]) {
			const value = input.value + input.dataset.unit;
			setText(input.previousElementSibling, value);
			input.setAttribute("aria-valuetext", value);
		}
		for (const [i, [name, value]] of readouts(mode, a, b).entries()) {
			setText(fields[i].firstElementChild, name);
			setText(fields[i].lastElementChild, value);
		}
		if (steps.length) {
			for (const [i, [, , expression, result]] of workedEquations(
				mode,
				a,
				b,
			).entries()) {
				setText(steps[i].children[2], expression);
				setText(steps[i].lastElementChild, result);
			}
		}
		if (plot) plot.innerHTML = waveform(a, b);
		if (!view) svg.innerHTML = projection(mode, a, b);
		else view.update(a, b, cloud);
	};
	const stop = () => {
		cancelAnimationFrame(frame);
		frame = 0;
		setText(play, second.value === "100" ? "Replay" : "Play pulse");
	};
	play?.addEventListener("click", () => {
		if (frame) {
			stop();
			return;
		}
		if (second.value === "100") second.value = "0";
		const start = performance.now() - 40 * second.valueAsNumber;
		const tick = (now: number) => {
			const percent = Math.min(
				100,
				Math.max(0, Math.floor((now - start) / 40)),
			);
			if (second.valueAsNumber !== percent) {
				second.valueAsNumber = percent;
				refresh();
			}
			if (percent < 100) frame = requestAnimationFrame(tick);
			else stop();
		};
		setText(play, "Pause");
		frame = requestAnimationFrame(tick);
	});
	for (const input of [first, second]) {
		input.disabled = false;
		input.addEventListener("input", () => {
			stop();
			refresh();
		});
	}
	button("reset")?.addEventListener("click", () => {
		first.value = first.defaultValue;
		second.value = second.defaultValue;
		stop();
		cloud = false;
		top = false;
		above.setAttribute("aria-pressed", "false");
		points?.setAttribute("aria-pressed", "false");
		view?.reset(false);
		refresh();
	});
	above.addEventListener("click", () => {
		top = !top;
		above.setAttribute("aria-pressed", String(top));
		view?.reset(top);
	});
	points?.addEventListener("click", () => {
		cloud = !cloud;
		points.setAttribute("aria-pressed", String(cloud));
		refresh();
	});
	let drag: { x: number; y: number } | undefined;
	canvas.addEventListener("pointerdown", (event) => {
		canvas.setPointerCapture(event.pointerId);
		drag = { x: event.clientX, y: event.clientY };
	});
	canvas.addEventListener("pointermove", (event) => {
		if (!drag || !canvas.hasPointerCapture(event.pointerId)) return;
		top = false;
		above.setAttribute("aria-pressed", "false");
		view?.orbit(event.clientX - drag.x, event.clientY - drag.y);
		drag = { x: event.clientX, y: event.clientY };
	});
	canvas.addEventListener("lostpointercapture", () => {
		drag = undefined;
	});
	actions.hidden = false;
	refresh();

	// Retain the fully interactive projection if the browser lacks WebGL 2.
	const fallback = () => {
		view = undefined;
		canvas.hidden = above.hidden = labels.hidden = true;
		if (points) points.hidden = true;
		svg.removeAttribute("hidden");
		help.hidden = false;
		help.textContent = "2D view";
		refresh();
	};
	canvas.addEventListener("webglcontextlost", fallback);
	const observe = new IntersectionObserver(
		async ([entry], observer) => {
			if (!entry.isIntersecting) return;
			observer.disconnect();
			try {
				const { createView } = await import("./scene");
				view = createView(canvas, labels, mode, steps.length > 0);
				if (!view) {
					fallback();
					return;
				}
				canvas.hidden = above.hidden = help.hidden = false;
				if (points) points.hidden = false;
				svg.setAttribute("hidden", "");
				refresh();
				view.resize();
				new ResizeObserver(() => view?.resize()).observe(labels);
			} catch (error) {
				console.warn("Using the LiDAR projection", error);
				fallback();
			}
		},
		{ rootMargin: "320px 0px" },
	);
	observe.observe(fig);
	if (play)
		new IntersectionObserver(([entry]) => {
			if (!entry.isIntersecting) stop();
		}).observe(fig);
}
