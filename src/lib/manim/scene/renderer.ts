// Draws a Scene on a 2D canvas, with formulas and text in an HTML layer on top (stands in for
// manimlib/camera and its OpenGL shaders).
//
// Scene units map to pixels with the origin in the middle and y up. A VMobject becomes one
// canvas path (its subpaths as moveTo + bezierCurveTo), filled with the nonzero rule and then
// stroked; stroke width w is 0.01 w scene units, as in manim's Cairo renderer. HtmlMobjects
// (Tex, Text, DecimalNumber) are positioned elements, so they always sit above the canvas.

import type { Mobject } from "../mobject/mobject";
import { HtmlMobject } from "../mobject/tex";
import { VMobject } from "../mobject/vmobject";
import { toRgba } from "../utils/color";
import { type Vec3, norm, sub } from "../utils/vec";
import type { Scene } from "./scene";

/** Scene units per em at fontSize 48; matches tex.ts. */
const EM_AT_48 = 0.6;

export interface RendererConfig {
	background?: string;
}

export class CanvasRenderer {
	canvas: HTMLCanvasElement;
	overlay: HTMLElement;
	ctx: CanvasRenderingContext2D;
	background: string;
	cssWidth = 0;
	cssHeight = 0;
	dpr = 1;
	frameWidth = 1;
	frameHeight = 1;
	private pool: HTMLElement[] = [];

	constructor(
		canvas: HTMLCanvasElement,
		overlay: HTMLElement,
		config: RendererConfig = {},
	) {
		this.canvas = canvas;
		this.overlay = overlay;
		const ctx = canvas.getContext("2d");
		if (!ctx) throw new Error("CanvasRenderer: no 2D context");
		this.ctx = ctx;
		this.background = config.background ?? "#000000";
	}

	resize(cssWidth: number, cssHeight: number): void {
		this.cssWidth = cssWidth;
		this.cssHeight = cssHeight;
		this.dpr = window.devicePixelRatio || 1;
		this.canvas.width = Math.round(cssWidth * this.dpr);
		this.canvas.height = Math.round(cssHeight * this.dpr);
		this.canvas.style.width = `${cssWidth}px`;
		this.canvas.style.height = `${cssHeight}px`;
	}

	/** CSS pixels per scene unit. */
	get scale(): number {
		return this.cssWidth / this.frameWidth;
	}

	toPx(p: Vec3): [number, number] {
		const s = this.scale;
		return [
			(p[0] + this.frameWidth / 2) * s,
			(this.frameHeight / 2 - p[1]) * s,
		];
	}

	render(scene: Scene): void {
		this.frameWidth = scene.frameWidth;
		this.frameHeight = scene.frameHeight;
		const ctx = this.ctx;
		ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
		ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);
		if (this.background !== "transparent") {
			ctx.fillStyle = this.background;
			ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);
		}
		const html: HtmlMobject[] = [];
		for (const top of scene.mobjects)
			for (const m of top.getFamily()) {
				if (m instanceof VMobject) this.drawVMobject(m);
				else if (m instanceof HtmlMobject) html.push(m);
			}
		this.syncOverlay(html);
	}

	drawVMobject(m: VMobject): void {
		const pts = m.points;
		if (pts.length < 4) return;
		const fill = m.fillOpacity > 0;
		const stroke = m.strokeWidth > 0 && m.strokeOpacity > 0;
		if (!fill && !stroke) return;
		const ctx = this.ctx;
		ctx.save();
		const clip = (m as Mobject & { clipBox?: [Vec3, Vec3] }).clipBox;
		if (clip) {
			const [x0, y0] = this.toPx(clip[0]);
			const [x1, y1] = this.toPx(clip[1]);
			ctx.beginPath();
			ctx.rect(
				Math.min(x0, x1),
				Math.min(y0, y1),
				Math.abs(x1 - x0),
				Math.abs(y1 - y0),
			);
			ctx.clip();
		}
		ctx.beginPath();
		for (const sp of m.getSubpaths()) {
			const [sx, sy] = this.toPx(sp[0]);
			ctx.moveTo(sx, sy);
			for (let i = 0; i + 3 < sp.length; i += 4) {
				const [ax, ay] = this.toPx(sp[i + 1]);
				const [bx, by] = this.toPx(sp[i + 2]);
				const [cx, cy] = this.toPx(sp[i + 3]);
				ctx.bezierCurveTo(ax, ay, bx, by, cx, cy);
			}
		}
		if (fill) {
			ctx.fillStyle = toRgba(m.fillColor, m.fillOpacity);
			ctx.fill("nonzero");
		}
		if (stroke) {
			ctx.lineWidth = m.strokeWidth * 0.01 * this.scale;
			ctx.lineCap = "round";
			ctx.lineJoin = "round";
			ctx.strokeStyle = toRgba(m.strokeColor, m.strokeOpacity);
			ctx.stroke();
		}
		ctx.restore();
	}

	private element(i: number): HTMLElement {
		let el = this.pool[i];
		if (!el) {
			el = document.createElement("div");
			el.style.position = "absolute";
			el.style.left = "0";
			el.style.top = "0";
			el.style.whiteSpace = "nowrap";
			el.style.lineHeight = "1.2";
			el.style.transformOrigin = "50% 50%";
			el.style.pointerEvents = "none";
			this.overlay.appendChild(el);
			this.pool[i] = el;
		}
		return el;
	}

	private placeHtml(
		el: HTMLElement,
		m: HtmlMobject,
		html: string,
		kind: string,
		sx: number,
		sy: number,
		opacity: number,
	): void {
		if (el.dataset.html !== html) {
			el.innerHTML = html;
			el.dataset.html = html;
		}
		el.className = `manim-${kind}`;
		el.style.display = "";
		const p = m.points;
		const center: Vec3 = [(p[0][0] + p[2][0]) / 2, (p[0][1] + p[2][1]) / 2, 0];
		const v = sub(p[1], p[0]);
		const angle = Math.atan2(v[1], v[0]);
		const s = this.scale;
		const em = (m.fontSize / 48) * EM_AT_48;
		const [cx, cy] = this.toPx(center);
		el.style.fontSize = `${em * s}px`;
		el.style.color = m.color;
		el.style.opacity = String(Math.max(0, Math.min(1, opacity)));
		el.style.transform = `translate(${cx}px, ${cy}px) translate(-50%, -50%) rotate(${-angle}rad) scale(${sx}, ${sy})`;
		el.style.clipPath =
			m.reveal < 1
				? `inset(-10% ${(1 - Math.max(0, m.reveal)) * 100}% -10% -10%)`
				: "";
	}

	private syncOverlay(items: HtmlMobject[]): void {
		let i = 0;
		for (const m of items) {
			if (m.points.length !== 4 || m.opacity <= 0) continue;
			const w = norm(sub(m.points[1], m.points[0]));
			const h = norm(sub(m.points[3], m.points[0]));
			if (m.fadeFrom) {
				// Cross-fade: both layers keep their own shape, scaled by the blended box height.
				const a = m.fadeFrom.alpha;
				const k = m.baseHeight > 0 ? h / m.baseHeight : 1;
				this.placeHtml(
					this.element(i++),
					m,
					m.fadeFrom.html,
					m.fadeFrom.kind,
					k,
					k,
					m.opacity * (1 - a),
				);
				this.placeHtml(
					this.element(i++),
					m,
					m.html,
					m.kind,
					k,
					k,
					m.opacity * a,
				);
			} else {
				const sx = m.baseWidth > 0 ? w / m.baseWidth : 1;
				const sy = m.baseHeight > 0 ? h / m.baseHeight : 1;
				this.placeHtml(this.element(i++), m, m.html, m.kind, sx, sy, m.opacity);
			}
		}
		for (let j = i; j < this.pool.length; j++)
			this.pool[j].style.display = "none";
	}
}
