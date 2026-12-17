// Text and formulas (stands in for manimlib/mobject/svg/tex_mobject.py and text_mobject.py).
//
// manim turns LaTeX into SVG glyph paths. Here a formula is typeset by KaTeX into HTML and
// drawn by the renderer as an overlay element; the mobject itself is a box (4 corner points)
// that moves, scales, recolours and fades like any other. So layout methods (nextTo, moveTo,
// scale, toEdge) work, but a formula is one piece: it has no glyph submobjects, Write reveals
// it left to right, and Transform between two formulas cross-fades them.

import katex from "katex";
import { DEFAULT_MOBJECT_COLOR } from "../constants";
import { type Vec3, copyVec, lerp, norm, sub } from "../utils/vec";
import { Mobject, type MobjectConfig } from "./mobject";

/** Scene units per em at fontSize 48 (manim's default font size). */
const EM_AT_48 = 0.6;

export interface HtmlConfig extends MobjectConfig {
	fontSize?: number;
}

interface Measure {
	w: number;
	h: number;
}
const measureCache = new Map<string, Measure>();

/** Forget measured sizes, e.g. once web fonts have loaded. */
export function clearTexCache(): void {
	measureCache.clear();
}

/** Width and height of `html` in em, measured in a hidden element (estimated without a DOM). */
function measure(html: string, kind: string): Measure {
	const key = `${kind}\u0000${html}`;
	const hit = measureCache.get(key);
	if (hit) return hit;
	let m: Measure;
	if (typeof document === "undefined" || !document.body) {
		const text = html.replace(/<[^>]*>/g, "");
		m = { w: Math.max(0.5, text.length * 0.5), h: 1.2 };
	} else {
		const div = document.createElement("div");
		div.className = `manim-${kind}`;
		div.style.cssText =
			"position:absolute;left:-10000px;top:0;visibility:hidden;font-size:100px;white-space:nowrap;line-height:1.2;";
		div.innerHTML = html;
		document.body.appendChild(div);
		const inner = (div.firstElementChild as HTMLElement | null) ?? div;
		const r = inner.getBoundingClientRect();
		const rd = div.getBoundingClientRect();
		m = {
			w: Math.max(r.width, 1) / 100,
			h: Math.max(r.height, rd.height * 0.8, 1) / 100,
		};
		div.remove();
	}
	measureCache.set(key, m);
	return m;
}

/** A mobject drawn from HTML: its box is points [UL, UR, DR, DL]. */
export class HtmlMobject extends Mobject {
	html: string;
	kind: "tex" | "text";
	/** Size of the unscaled box in scene units. */
	baseWidth: number;
	baseHeight: number;
	/** Fraction shown from the left, for Write / ShowCreation. */
	reveal = 1;
	/** During a Transform between different HTML: the old HTML and how far the fade has gone. */
	fadeFrom?: { html: string; kind: "tex" | "text"; alpha: number };
	fontSize: number;

	constructor(html: string, kind: "tex" | "text", config: HtmlConfig = {}) {
		super({ color: DEFAULT_MOBJECT_COLOR, ...config });
		this.html = html;
		this.kind = kind;
		this.fontSize = config.fontSize ?? 48;
		const em = (this.fontSize / 48) * EM_AT_48;
		const m = measure(html, kind);
		this.baseWidth = m.w * em;
		this.baseHeight = m.h * em;
		const w = this.baseWidth / 2;
		const h = this.baseHeight / 2;
		this.points = [
			[-w, h, 0],
			[w, h, 0],
			[w, -h, 0],
			[-w, -h, 0],
		];
	}

	/** Swap in new HTML, keeping the centre and the current scale. */
	protected setHtml(html: string): this {
		if (html === this.html) return this;
		const scale = this.getScaleFactor();
		const center = this.getCenter();
		const angle = this.getAngle();
		this.html = html;
		const em = (this.fontSize / 48) * EM_AT_48;
		const m = measure(html, this.kind);
		this.baseWidth = m.w * em;
		this.baseHeight = m.h * em;
		const w = (this.baseWidth * scale) / 2;
		const h = (this.baseHeight * scale) / 2;
		this.points = [
			[-w, h, 0],
			[w, h, 0],
			[w, -h, 0],
			[-w, -h, 0],
		];
		if (angle) this.rotate(angle);
		this.moveTo(center);
		return this;
	}

	/** Current width over the unscaled width. */
	getScaleFactor(): number {
		return this.points.length === 4
			? norm(sub(this.points[1], this.points[0])) / (this.baseWidth || 1)
			: 1;
	}

	getAngle(): number {
		if (this.points.length !== 4) return 0;
		const v = sub(this.points[1], this.points[0]);
		return Math.atan2(v[1], v[0]);
	}

	override interpolate(
		m1: Mobject,
		m2: Mobject,
		alpha: number,
		pathFunc?: (a: Vec3, b: Vec3, t: number) => Vec3,
	): this {
		super.interpolate(m1, m2, alpha, pathFunc);
		if (m1 instanceof HtmlMobject && m2 instanceof HtmlMobject) {
			this.reveal = lerp(m1.reveal, m2.reveal, alpha);
			this.baseWidth = lerp(m1.baseWidth, m2.baseWidth, alpha);
			this.baseHeight = lerp(m1.baseHeight, m2.baseHeight, alpha);
			if (m1.html !== m2.html && alpha < 1) {
				this.html = m2.html;
				this.kind = m2.kind;
				this.fadeFrom = { html: m1.html, kind: m1.kind, alpha };
			} else {
				this.html = alpha < 1 ? m1.html : m2.html;
				this.fadeFrom = undefined;
				if (alpha >= 1) {
					this.baseWidth = m2.baseWidth;
					this.baseHeight = m2.baseHeight;
				}
			}
		}
		return this;
	}

	override pointwiseBecomePartial(mob: Mobject, _a: number, b: number): this {
		this.points = mob.points.map(copyVec);
		this.reveal = b;
		return this;
	}

	override alignPoints(mob: Mobject): void {
		if (mob instanceof HtmlMobject) return;
		super.alignPoints(mob);
	}
}

/** A formula in math mode, typeset by KaTeX: `new Tex("e^{i\\pi} + 1 = 0")`. */
export class Tex extends HtmlMobject {
	tex: string;

	constructor(
		tex: string,
		config: HtmlConfig & { displayMode?: boolean } = {},
	) {
		super(renderTex(tex, config.displayMode ?? false), "tex", config);
		this.tex = tex;
	}

	/** Change the formula in place, keeping position and scale. */
	setTex(tex: string): this {
		this.tex = tex;
		return this.setHtml(renderTex(tex, false));
	}
}

/** manim community's name for the same thing. */
export const MathTex = Tex;

/** Text mode LaTeX (`\text{...}`), as manimgl's TexText. */
export class TexText extends Tex {
	constructor(text: string, config: HtmlConfig = {}) {
		super(`\\text{${text}}`, config);
	}
}

/** Plain text in the page's sans-serif font. */
export class Text extends HtmlMobject {
	text: string;

	constructor(text: string, config: HtmlConfig = {}) {
		super(escapeHtml(text), "text", config);
		this.text = text;
	}

	setText(text: string): this {
		this.text = text;
		return this.setHtml(escapeHtml(text));
	}
}

export interface DecimalConfig extends HtmlConfig {
	numDecimalPlaces?: number;
	includeSign?: boolean;
	/** LaTeX appended after the number, e.g. "\\%". */
	unit?: string;
}

/** A number shown as a formula; setValue changes it and keeps its place. */
export class DecimalNumber extends Tex {
	value: number;
	numDecimalPlaces: number;
	includeSign: boolean;
	unit: string;

	constructor(value = 0, config: DecimalConfig = {}) {
		const places = config.numDecimalPlaces ?? 2;
		super(
			formatNumber(
				value,
				places,
				config.includeSign ?? false,
				config.unit ?? "",
			),
			config,
		);
		this.value = value;
		this.numDecimalPlaces = places;
		this.includeSign = config.includeSign ?? false;
		this.unit = config.unit ?? "";
	}

	setValue(value: number): this {
		this.value = value;
		this.tex = formatNumber(
			value,
			this.numDecimalPlaces,
			this.includeSign,
			this.unit,
		);
		return this.setHtml(renderTex(this.tex, false));
	}

	getValue(): number {
		return this.value;
	}

	override interpolate(
		m1: Mobject,
		m2: Mobject,
		alpha: number,
		pathFunc?: (a: Vec3, b: Vec3, t: number) => Vec3,
	): this {
		if (m1 instanceof DecimalNumber && m2 instanceof DecimalNumber) {
			Mobject.prototype.interpolate.call(this, m1, m2, alpha, pathFunc);
			this.setValue(lerp(m1.value, m2.value, alpha));
			return this;
		}
		return super.interpolate(m1, m2, alpha, pathFunc);
	}
}

export class Integer extends DecimalNumber {
	constructor(value = 0, config: DecimalConfig = {}) {
		super(Math.round(value), { ...config, numDecimalPlaces: 0 });
	}
}

function formatNumber(
	v: number,
	places: number,
	sign: boolean,
	unit: string,
): string {
	let s = Math.abs(v).toFixed(places);
	if (Number(s) === 0) v = 0;
	if (v < 0) s = `-${s}`;
	else if (sign) s = `+${s}`;
	return `${s}${unit}`;
}

const texCache = new Map<string, string>();
function renderTex(tex: string, displayMode: boolean): string {
	const key = `${displayMode ? 1 : 0}${tex}`;
	let html = texCache.get(key);
	if (html === undefined) {
		html = katex.renderToString(tex, {
			throwOnError: false,
			displayMode,
			output: "html",
		});
		texCache.set(key, html);
	}
	return html;
}

function escapeHtml(s: string): string {
	return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
