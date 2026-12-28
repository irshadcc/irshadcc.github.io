import {
	type StreetFrame,
	brakeScene,
	centreScene,
	streetScene,
} from "./lidarGeometry";
import type { makeStreet } from "./streetView";

export function attachStreet(fig: HTMLElement) {
	const mode = fig.dataset.mode as StreetFrame["mode"];
	const canvas = fig.querySelector<HTMLCanvasElement>(".ls-world");
	const overlay = fig.querySelector<HTMLCanvasElement>(".ls-marks");
	const svg = fig.querySelector("svg");
	const panel = fig.querySelector<HTMLElement>(".ls-panel");
	const top = fig.querySelector<HTMLButtonElement>(".ls-top");
	const help = fig.querySelector<HTMLElement>(".ls-help");
	const van = fig.querySelector<HTMLInputElement>(".ls-van");
	const body = fig.querySelector<HTMLLabelElement>(".ls-body");
	const equation = fig.querySelector(".ls-math b");
	const note = fig.querySelector("figcaption");
	const sliders = fig.querySelectorAll<HTMLInputElement>('input[type="range"]');
	if (
		!canvas ||
		!overlay ||
		!svg ||
		!top ||
		!panel ||
		!help ||
		!equation ||
		!note
	)
		return;

	let view: ReturnType<typeof makeStreet>;
	function update() {
		for (const slider of sliders) {
			const value = `${slider.value} ${slider.dataset.unit}`;
			slider.setAttribute("aria-valuetext", value);
			if (slider.previousElementSibling)
				slider.previousElementSibling.textContent = value;
		}
		const a = sliders[0].valueAsNumber;
		const above = top?.getAttribute("aria-pressed") === "true";
		const frame =
			mode === "visibility"
				? streetScene(a, !!van?.checked, above)
				: mode === "centre"
					? centreScene(a, above)
					: brakeScene(a, sliders[1].valueAsNumber, above);
		if (svg) svg.innerHTML = frame.svg;
		if (equation) equation.textContent = frame.equation;
		if (note) note.textContent = frame.note;
		view?.update(frame, !!body?.querySelector("input")?.checked);
	}
	panel.hidden = false;
	panel.addEventListener("input", update);
	top.addEventListener("click", () => {
		const above = top.getAttribute("aria-pressed") !== "true";
		top.setAttribute("aria-pressed", String(above));
		view?.reset(above);
		update();
	});
	panel.querySelector(".ls-reset")?.addEventListener("click", () => {
		for (const input of panel.querySelectorAll("input")) {
			if (input.type === "checkbox") input.checked = input.defaultChecked;
			else input.value = input.defaultValue;
		}
		top.setAttribute("aria-pressed", "false");
		view?.reset(false);
		update();
	});

	canvas.addEventListener("pointerdown", (e) =>
		canvas.setPointerCapture(e.pointerId),
	);
	canvas.addEventListener("pointermove", (e) => {
		if (!canvas.hasPointerCapture(e.pointerId)) return;
		top.setAttribute("aria-pressed", "false");
		view?.orbit(e.movementX, e.movementY);
	});
	const fallback = () => {
		view = undefined;
		canvas.hidden = overlay.hidden = true;
		svg.removeAttribute("hidden");
		if (body) body.hidden = true;
		help.textContent = "2D view";
		update();
	};
	canvas.addEventListener("webglcontextlost", fallback);
	const observer = new IntersectionObserver(
		async ([entry]) => {
			if (!entry.isIntersecting) return;
			observer.disconnect();
			try {
				const { makeStreet } = await import("./streetView");
				view = makeStreet(canvas, overlay, mode);
				if (!view) return fallback();
				svg.setAttribute("hidden", "");
				canvas.hidden = overlay.hidden = false;
				if (body) body.hidden = false;
				view.reset(top.getAttribute("aria-pressed") === "true");
				update();
				new ResizeObserver(() => view?.resize()).observe(canvas);
			} catch (error) {
				console.warn("Using the street projection", error);
				fallback();
			}
		},
		{ rootMargin: "320px 0px" },
	);
	observer.observe(fig);
}
