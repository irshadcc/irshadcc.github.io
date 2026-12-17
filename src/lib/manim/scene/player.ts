// ScenePlayer: shows a construct function in a page, with play / pause, step and a scrubber.
//
//   const player = new ScenePlayer(container, { construct, aspect: 16 / 9 });
//
// Steps are the play() / wait() calls that have a `label`; with no labels, every play() is a
// step. The caption shows the label of the step in progress.

import { clearTexCache } from "../mobject/tex";
import { CanvasRenderer } from "./renderer";
import { type Construct, type Segment, probeScene, runScene } from "./scene";

export interface PlayerOptions {
	construct: Construct;
	/** Width over height; 16 / 9 by default. */
	aspect?: number;
	frameHeight?: number;
	/** Canvas background; manim's dark grey by default. */
	background?: string;
	autoplay?: boolean;
	loop?: boolean;
	/** Playback speed multiplier. */
	speed?: number;
	/** Show the caption line under the controls. */
	captions?: boolean;
	/** Called with the current time and the index of the current step after each frame. */
	onFrame?: (time: number, step: number) => void;
}

const STYLE_ID = "manim-player-style";
const CSS = `
.manim-player { font-family: var(--sans, sans-serif); }
.manim-stage { position: relative; overflow: hidden; border-radius: 6px; line-height: 0; }
.manim-stage canvas { display: block; width: 100%; }
.manim-overlay { position: absolute; inset: 0; pointer-events: none; line-height: normal; }
.manim-text { font-family: var(--sans, "Helvetica Neue", Arial, sans-serif); }
.manim-tex .katex { font-size: 1em; }
.manim-controls { display: flex; align-items: center; gap: 0.4rem; margin-top: 0.45rem; }
.manim-controls button { display: inline-flex; align-items: center; justify-content: center; width: 2rem; height: 1.8rem; padding: 0;
  border: 1px solid var(--faint, #ccc); border-radius: 4px; background: var(--surface, #f3f1ea); color: var(--text, #111); cursor: pointer; }
.manim-controls button:hover { border-color: var(--accent, #1f4f78); }
.manim-controls button svg { width: 0.85rem; height: 0.85rem; fill: currentColor; }
.manim-controls .manim-scrub { flex: 1; min-width: 4rem; accent-color: var(--accent, #1f4f78); }
.manim-controls .manim-time { font-family: var(--mono, monospace); font-size: 0.72rem; color: var(--muted, #666); min-width: 6.5rem; text-align: right; }
.manim-caption { margin: 0.35rem 0 0; font-size: 0.85rem; color: var(--text, #111); min-height: 1.3em; }
.manim-caption .manim-step { color: var(--muted, #666); font-variant-numeric: tabular-nums; margin-right: 0.4rem; }
`;

const ICONS = {
	first: '<svg viewBox="0 0 16 16"><path d="M3 3h2v10H3zM13 3v10L6 8z"/></svg>',
	prev: '<svg viewBox="0 0 16 16"><path d="M12 3v10L5 8zM3 3h2v10H3z" transform="translate(1 0)"/></svg>',
	play: '<svg viewBox="0 0 16 16"><path d="M4 2.5v11L13.5 8z"/></svg>',
	pause: '<svg viewBox="0 0 16 16"><path d="M4 3h3v10H4zM9 3h3v10H9z"/></svg>',
	next: '<svg viewBox="0 0 16 16"><path d="M4 3v10l7-5zM11 3h2v10h-2z"/></svg>',
};

function injectStyle(): void {
	if (document.getElementById(STYLE_ID)) return;
	const style = document.createElement("style");
	style.id = STYLE_ID;
	style.textContent = CSS;
	document.head.appendChild(style);
}

export class ScenePlayer {
	root: HTMLElement;
	renderer: CanvasRenderer;
	opts: PlayerOptions;
	duration = 0;
	segments: Segment[] = [];
	/** Times the step buttons jump between. */
	stops: number[] = [];
	/** The segments that count as steps, in order. */
	steps: Segment[] = [];
	time = 0;
	playing = false;
	private raf = 0;
	private last = 0;
	private scrub: HTMLInputElement;
	private timeLabel: HTMLElement;
	private caption?: HTMLElement;
	private playBtn: HTMLButtonElement;
	private resizeObs?: ResizeObserver;
	private stage: HTMLElement;

	constructor(container: HTMLElement, opts: PlayerOptions) {
		injectStyle();
		this.opts = opts;
		this.root = document.createElement("div");
		this.root.className = "manim-player";
		this.stage = document.createElement("div");
		this.stage.className = "manim-stage";
		const canvas = document.createElement("canvas");
		const overlay = document.createElement("div");
		overlay.className = "manim-overlay";
		this.stage.append(canvas, overlay);

		const controls = document.createElement("div");
		controls.className = "manim-controls";
		const btn = (name: keyof typeof ICONS, label: string, fn: () => void) => {
			const b = document.createElement("button");
			b.type = "button";
			b.innerHTML = ICONS[name];
			b.setAttribute("aria-label", label);
			b.title = label;
			b.addEventListener("click", fn);
			controls.appendChild(b);
			return b;
		};
		btn("first", "Start", () => this.seek(0, true));
		btn("prev", "Previous step", () => this.step(-1));
		this.playBtn = btn("play", "Play", () => this.toggle());
		btn("next", "Next step", () => this.step(1));
		this.scrub = document.createElement("input");
		this.scrub.type = "range";
		this.scrub.className = "manim-scrub";
		this.scrub.min = "0";
		this.scrub.step = "0.01";
		this.scrub.setAttribute("aria-label", "Time");
		this.scrub.addEventListener("input", () =>
			this.seek(Number(this.scrub.value), true),
		);
		controls.appendChild(this.scrub);
		this.timeLabel = document.createElement("span");
		this.timeLabel.className = "manim-time";
		controls.appendChild(this.timeLabel);

		this.root.append(this.stage, controls);
		if (opts.captions ?? true) {
			this.caption = document.createElement("p");
			this.caption.className = "manim-caption";
			this.caption.setAttribute("aria-live", "polite");
			this.root.appendChild(this.caption);
		}
		container.appendChild(this.root);

		this.renderer = new CanvasRenderer(canvas, overlay, {
			background: opts.background ?? "#1b1d21",
		});
		this.load(opts.construct);
		this.fit();
		if (typeof ResizeObserver !== "undefined") {
			this.resizeObs = new ResizeObserver(() => this.fit());
			this.resizeObs.observe(this.root);
		}
		// Formulas are measured when built; measure again once the KaTeX fonts are in.
		document.fonts?.ready.then(() => {
			clearTexCache();
			this.seek(this.time);
		});
		if (opts.autoplay) this.play();
	}

	private sceneConfig() {
		return {
			aspect: this.opts.aspect ?? 16 / 9,
			frameHeight: this.opts.frameHeight,
		};
	}

	/** Swap in a new construct function, keeping the player. */
	load(construct: Construct): void {
		this.opts.construct = construct;
		const { duration, segments } = probeScene(construct, this.sceneConfig());
		this.duration = duration;
		this.segments = segments;
		const labelled = segments.filter((s) => s.label);
		const steps =
			labelled.length > 0
				? labelled
				: segments.filter((s) => s.kind === "play");
		this.steps = steps;
		this.stops = [0, ...steps.map((s) => s.end)].filter(
			(t, i, a) => i === 0 || t > a[i - 1] + 1e-9,
		);
		this.scrub.max = String(duration);
		this.seek(Math.min(this.time, duration));
	}

	private fit(): void {
		const w = this.stage.clientWidth || 640;
		const h = w / (this.opts.aspect ?? 16 / 9);
		this.renderer.resize(w, h);
		this.seek(this.time);
	}

	/** Index of the step shown at time t (0 = before the first step ends). */
	stepAt(t: number): number {
		let k = 0;
		for (let i = 1; i < this.stops.length; i++)
			if (t >= this.stops[i] - 1e-6) k = i;
		return k;
	}

	seek(t: number, user = false): void {
		if (user) this.pause();
		this.time = Math.max(0, Math.min(this.duration, t));
		const scene = runScene(this.opts.construct, this.time, this.sceneConfig());
		this.renderer.render(scene);
		this.scrub.value = String(this.time);
		this.timeLabel.textContent = `${this.time.toFixed(1)} / ${this.duration.toFixed(1)} s`;
		const k = this.stepAt(this.time);
		if (this.caption) {
			// The step running now; on a boundary, the step that just ended.
			const n = this.steps.length;
			const ended = this.stops.filter(
				(s, i) => i > 0 && s < this.time - 1e-6,
			).length;
			const current = Math.min(ended + 1, n);
			const label = this.steps[current - 1]?.label ?? "";
			this.caption.innerHTML = label
				? `<span class="manim-step">${current}/${n}</span>${label}`
				: "";
		}
		this.opts.onFrame?.(this.time, k);
	}

	/** Jump to the next (+1) or previous (-1) step boundary. */
	step(dir: 1 | -1): void {
		this.pause();
		const t = this.time;
		if (dir > 0) {
			const next = this.stops.find((s) => s > t + 1e-6);
			this.seek(next ?? this.duration);
		} else {
			const prev = [...this.stops].reverse().find((s) => s < t - 1e-6);
			this.seek(prev ?? 0);
		}
	}

	play(): void {
		if (this.playing) return;
		if (this.time >= this.duration - 1e-6) this.time = 0;
		this.playing = true;
		this.playBtn.innerHTML = ICONS.pause;
		this.playBtn.setAttribute("aria-label", "Pause");
		this.last = performance.now();
		const tick = (now: number) => {
			if (!this.playing) return;
			const dt = ((now - this.last) / 1000) * (this.opts.speed ?? 1);
			this.last = now;
			let t = this.time + dt;
			if (t >= this.duration) {
				if (this.opts.loop) t = 0;
				else {
					this.seek(this.duration);
					this.pause();
					return;
				}
			}
			this.seek(t);
			this.raf = requestAnimationFrame(tick);
		};
		this.raf = requestAnimationFrame(tick);
	}

	pause(): void {
		this.playing = false;
		cancelAnimationFrame(this.raf);
		this.playBtn.innerHTML = ICONS.play;
		this.playBtn.setAttribute("aria-label", "Play");
	}

	toggle(): void {
		if (this.playing) this.pause();
		else this.play();
	}

	destroy(): void {
		this.pause();
		this.resizeObs?.disconnect();
		this.root.remove();
	}
}
