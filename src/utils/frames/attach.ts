// Browser side of FrameLab.astro: read the controls, turn the view, redraw.
import { type Mode, scene, specs } from "./scenes.ts";

export function attach(fig: HTMLElement) {
	const mode = fig.dataset.mode as Mode;
	const svg = fig.querySelector("svg");
	const note = fig.querySelector(".smp-narration");
	const metrics = fig.querySelector(".smp-metrics");
	if (!svg || !note || !metrics) return;
	const inputs = [
		...fig.querySelectorAll<HTMLInputElement | HTMLSelectElement>(
			".fl-controls input, .fl-controls select",
		),
	];
	const home = specs[mode].view;
	let view = home ? { ...home } : undefined;
	const top = fig.querySelector<HTMLButtonElement>('[data-view="top"]');

	function render() {
		if (!svg || !note || !metrics) return;
		const s = scene(
			mode,
			inputs.map((el) => Number(el.value)),
			view,
		);
		svg.innerHTML = s.svg;
		if (note.textContent !== s.note) note.textContent = s.note;
		[...metrics.children].forEach((box, i) => {
			box.children[0].textContent = s.readouts[i][0];
			box.children[1].textContent = s.readouts[i][1];
		});
		for (const el of inputs) {
			const out = el.parentElement?.querySelector("strong");
			if (out) out.textContent = `${el.value}${el.dataset.unit ?? ""}`;
		}
		top?.setAttribute("aria-pressed", String(view?.el === 90));
	}
	fig.addEventListener("input", render);

	if (home && view) {
		const turn = (dx: number, dy: number) => {
			if (!view) return;
			view.az -= dx;
			view.el = Math.min(90, Math.max(2, view.el + dy));
			render();
		};
		fig.querySelector(".fl-turn")?.removeAttribute("hidden");
		svg.classList.add("fl-grab");
		svg.setAttribute("tabindex", "0");
		let last: [number, number] | null = null;
		svg.addEventListener("pointerdown", (e) => {
			last = [e.clientX, e.clientY];
			svg.setPointerCapture(e.pointerId);
		});
		svg.addEventListener("pointermove", (e) => {
			if (!last) return;
			turn((e.clientX - last[0]) * 0.5, (e.clientY - last[1]) * 0.4);
			last = [e.clientX, e.clientY];
		});
		for (const end of ["pointerup", "pointercancel"] as const)
			svg.addEventListener(end, () => {
				last = null;
			});
		svg.addEventListener("keydown", (e) => {
			const step = {
				ArrowLeft: [-6, 0],
				ArrowRight: [6, 0],
				ArrowUp: [0, -6],
				ArrowDown: [0, 6],
			}[e.key];
			if (!step) return;
			e.preventDefault();
			turn(step[0], step[1]);
		});
		top?.addEventListener("click", () => {
			view = view?.el === 90 ? { ...home } : { az: -90, el: 90 };
			render();
		});
		fig.querySelector('[data-view="reset"]')?.addEventListener("click", () => {
			view = { ...home };
			inputs.forEach((el, i) => {
				el.value = String(specs[mode].controls[i].value);
			});
			render();
		});
	}
	// Browsers may restore old slider positions after a reload.
	render();
}
