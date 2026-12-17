// VMobject: a mobject drawn as a path of cubic Bezier curves with a fill and a stroke
// (after manimlib/mobject/types/vectorized_mobject.py, which uses quadratic curves; this port
// uses cubic ones, 4 points per curve, because the canvas draws them directly).

import { DEFAULT_MOBJECT_COLOR, DEFAULT_STROKE_WIDTH } from "../constants";
import {
	cubicPoint,
	insertNCurves,
	integerInterpolate,
	partialBezierPoints,
	smoothHandles,
} from "../utils/bezier";
import { type Color, interpolateColor } from "../utils/color";
import { type Vec3, copyVec, lerp, lerpVec, vecEq } from "../utils/vec";
import { Mobject, type MobjectConfig } from "./mobject";

export interface VMobjectConfig extends MobjectConfig {
	fillColor?: Color;
	fillOpacity?: number;
	strokeColor?: Color;
	strokeOpacity?: number;
	strokeWidth?: number;
}

export interface StyleOpts {
	fillColor?: Color;
	fillOpacity?: number;
	strokeColor?: Color;
	strokeOpacity?: number;
	strokeWidth?: number;
}

export class VMobject extends Mobject {
	fillColor: Color;
	fillOpacity: number;
	strokeColor: Color;
	strokeOpacity: number;
	strokeWidth: number;
	/** Where the next addLineTo starts after startNewPath, before any curve exists there. */
	pendingStart?: Vec3;

	constructor(config: VMobjectConfig = {}) {
		super(config);
		const color = config.color ?? DEFAULT_MOBJECT_COLOR;
		this.fillColor = config.fillColor ?? color;
		this.fillOpacity = config.fillOpacity ?? 0;
		this.strokeColor = config.strokeColor ?? color;
		this.strokeOpacity = config.strokeOpacity ?? config.opacity ?? 1;
		this.strokeWidth = config.strokeWidth ?? DEFAULT_STROKE_WIDTH;
		this.color = this.strokeColor;
	}

	// ---- Style

	setFill(color?: Color, opacity?: number, family = true): this {
		for (const m of family ? this.getFamily() : [this])
			if (m instanceof VMobject) {
				if (color !== undefined) m.fillColor = color;
				if (opacity !== undefined) m.fillOpacity = opacity;
			}
		return this;
	}

	setStroke(
		color?: Color,
		width?: number,
		opacity?: number,
		family = true,
	): this {
		for (const m of family ? this.getFamily() : [this])
			if (m instanceof VMobject) {
				if (color !== undefined) {
					m.strokeColor = color;
					m.color = color;
				}
				if (width !== undefined) m.strokeWidth = width;
				if (opacity !== undefined) m.strokeOpacity = opacity;
			}
		return this;
	}

	setStyle(style: StyleOpts, family = true): this {
		this.setFill(style.fillColor, style.fillOpacity, family);
		this.setStroke(
			style.strokeColor,
			style.strokeWidth,
			style.strokeOpacity,
			family,
		);
		return this;
	}

	getStyle(): Required<StyleOpts> {
		return {
			fillColor: this.fillColor,
			fillOpacity: this.fillOpacity,
			strokeColor: this.strokeColor,
			strokeOpacity: this.strokeOpacity,
			strokeWidth: this.strokeWidth,
		};
	}

	matchStyle(mob: VMobject, family = true): this {
		this.setStyle(mob.getStyle(), false);
		if (family) {
			const a = this.submobjects;
			const b = mob.submobjects;
			for (let i = 0; i < Math.min(a.length, b.length); i++)
				if (a[i] instanceof VMobject && b[i] instanceof VMobject)
					(a[i] as VMobject).matchStyle(b[i] as VMobject);
		}
		return this;
	}

	override setColor(color: Color, family = true): this {
		for (const m of family ? this.getFamily() : [this]) {
			m.color = color;
			if (m instanceof VMobject) {
				m.fillColor = color;
				m.strokeColor = color;
			}
		}
		return this;
	}

	override getColor(): Color {
		return this.strokeWidth > 0 && this.strokeOpacity > 0
			? this.strokeColor
			: this.fillColor;
	}

	override setOpacity(opacity: number, family = true): this {
		for (const m of family ? this.getFamily() : [this]) {
			m.opacity = opacity;
			if (m instanceof VMobject) {
				m.fillOpacity = opacity;
				m.strokeOpacity = opacity;
			}
		}
		return this;
	}

	override fade(darkness = 0.5): this {
		for (const m of this.getFamily()) {
			if (m instanceof VMobject) {
				m.fillOpacity *= 1 - darkness;
				m.strokeOpacity *= 1 - darkness;
			}
			m.opacity *= 1 - darkness;
		}
		return this;
	}

	override getOpacity(): number {
		return this.strokeOpacity;
	}

	override interpolateStyle(m1: Mobject, m2: Mobject, alpha: number): void {
		super.interpolateStyle(m1, m2, alpha);
		if (!(m1 instanceof VMobject && m2 instanceof VMobject)) return;
		this.fillColor = interpolateColor(m1.fillColor, m2.fillColor, alpha);
		this.strokeColor = interpolateColor(m1.strokeColor, m2.strokeColor, alpha);
		this.fillOpacity = lerp(m1.fillOpacity, m2.fillOpacity, alpha);
		this.strokeOpacity = lerp(m1.strokeOpacity, m2.strokeOpacity, alpha);
		this.strokeWidth = lerp(m1.strokeWidth, m2.strokeWidth, alpha);
	}

	// ---- Building paths

	startNewPath(point: Vec3): this {
		this.pendingStart = copyVec(point);
		return this;
	}

	private lastPoint(): Vec3 {
		if (this.pendingStart) return this.pendingStart;
		if (this.points.length === 0)
			throw new Error("VMobject: call startNewPath before adding curves");
		return this.points[this.points.length - 1];
	}

	addCubicBezierCurve(a: Vec3, h1: Vec3, h2: Vec3, b: Vec3): this {
		this.points.push(copyVec(a), copyVec(h1), copyVec(h2), copyVec(b));
		this.pendingStart = undefined;
		return this;
	}

	addCubicBezierCurveTo(h1: Vec3, h2: Vec3, b: Vec3): this {
		return this.addCubicBezierCurve(this.lastPoint(), h1, h2, b);
	}

	addLineTo(point: Vec3): this {
		const a = this.lastPoint();
		return this.addCubicBezierCurve(
			a,
			lerpVec(a, point, 1 / 3),
			lerpVec(a, point, 2 / 3),
			point,
		);
	}

	addSmoothCurveTo(point: Vec3): this {
		const a = this.lastPoint();
		const n = this.points.length;
		const h1: Vec3 =
			n >= 4 && !this.pendingStart
				? [
						2 * a[0] - this.points[n - 2][0],
						2 * a[1] - this.points[n - 2][1],
						2 * a[2] - this.points[n - 2][2],
					]
				: lerpVec(a, point, 1 / 3);
		return this.addCubicBezierCurve(a, h1, lerpVec(h1, point, 0.5), point);
	}

	/** Straight segments through `points` in order. */
	setPointsAsCorners(points: Vec3[]): this {
		this.points = [];
		for (let i = 0; i + 1 < points.length; i++) {
			const a = points[i];
			const b = points[i + 1];
			this.points.push(
				copyVec(a),
				lerpVec(a, b, 1 / 3),
				lerpVec(a, b, 2 / 3),
				copyVec(b),
			);
		}
		return this;
	}

	/** A smooth curve through `points` in order. */
	setPointsSmoothly(points: Vec3[]): this {
		this.points = smoothHandles(points).map(copyVec);
		return this;
	}

	/** Close the current subpath with a straight line back to its start. */
	closePath(): this {
		const sp = this.getSubpaths();
		if (sp.length === 0) return this;
		const last = sp[sp.length - 1];
		if (!vecEq(last[0], last[last.length - 1])) this.addLineTo(last[0]);
		return this;
	}

	appendVectorizedMobject(vm: VMobject): this {
		this.points.push(...vm.points.map(copyVec));
		return this;
	}

	// ---- Reading paths

	getNumCurves(): number {
		return Math.floor(this.points.length / 4);
	}

	getNthCurve(n: number): Vec3[] {
		return this.points.slice(4 * n, 4 * n + 4);
	}

	getAnchors(): Vec3[] {
		const out: Vec3[] = [];
		for (let k = 0; k < this.getNumCurves(); k++) {
			if (k === 0 || !vecEq(this.points[4 * k - 1], this.points[4 * k]))
				out.push(this.points[4 * k]);
			out.push(this.points[4 * k + 3]);
		}
		return out;
	}

	/** Point lists of the connected pieces; a new piece starts where a curve does not continue. */
	getSubpaths(): Vec3[][] {
		const out: Vec3[][] = [];
		let cur: Vec3[] = [];
		for (let k = 0; k < this.getNumCurves(); k++) {
			const c = this.getNthCurve(k);
			if (cur.length > 0 && !vecEq(cur[cur.length - 1], c[0])) {
				out.push(cur);
				cur = [];
			}
			cur.push(...c);
		}
		if (cur.length > 0) out.push(cur);
		return out;
	}

	isClosed(): boolean {
		return (
			this.points.length > 0 &&
			vecEq(this.points[0], this.points[this.points.length - 1])
		);
	}

	/** Approximate length of each curve, from 10 chords per curve. */
	getCurveLengths(): number[] {
		const out: number[] = [];
		for (let k = 0; k < this.getNumCurves(); k++) {
			const c = this.getNthCurve(k);
			let len = 0;
			let prev = c[0];
			for (let i = 1; i <= 10; i++) {
				const p = cubicPoint(c, i / 10);
				len += Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]);
				prev = p;
			}
			out.push(len);
		}
		return out;
	}

	getArcLength(): number {
		return this.getCurveLengths().reduce((a, b) => a + b, 0);
	}

	/** The point a fraction `alpha` of the way along the path, by arc length. */
	pointFromProportion(alpha: number): Vec3 {
		const n = this.getNumCurves();
		if (n === 0) return this.getCenter();
		const lengths = this.getCurveLengths();
		const total = lengths.reduce((a, b) => a + b, 0);
		if (total === 0) return copyVec(this.points[0]);
		let target = Math.min(Math.max(alpha, 0), 1) * total;
		for (let k = 0; k < n; k++) {
			if (target <= lengths[k] || k === n - 1)
				return cubicPoint(
					this.getNthCurve(k),
					lengths[k] === 0 ? 0 : Math.min(1, target / lengths[k]),
				);
			target -= lengths[k];
		}
		return copyVec(this.points[this.points.length - 1]);
	}

	/** Unit tangent direction at `alpha` along the path. */
	tangentFromProportion(alpha: number, da = 1e-3): Vec3 {
		const a = this.pointFromProportion(Math.max(0, alpha - da));
		const b = this.pointFromProportion(Math.min(1, alpha + da));
		const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
		return d === 0 ? [1, 0, 0] : [(b[0] - a[0]) / d, (b[1] - a[1]) / d, 0];
	}

	// ---- Partial paths and alignment

	/**
	 * Become the part of `vm` between proportions a and b of its curves. The number of curves is
	 * kept (curves outside the range collapse to a point), so the result still lines up with
	 * `vm` for interpolation.
	 */
	override pointwiseBecomePartial(vm: Mobject, a: number, b: number): this {
		const pts = vm.points;
		const n = Math.floor(pts.length / 4);
		if (n === 0) {
			this.points = pts.map(copyVec);
			return this;
		}
		if (a <= 0 && b >= 1) {
			this.points = pts.map(copyVec);
			return this;
		}
		const [lo, loRes] = integerInterpolate(0, n, a);
		const [hi, hiRes] = integerInterpolate(0, n, b);
		const curve = (k: number) => pts.slice(4 * k, 4 * k + 4);
		const out: Vec3[] = [];
		const startPt = cubicPoint(curve(lo), loRes);
		const endPt = cubicPoint(curve(hi), hiRes);
		for (let k = 0; k < n; k++) {
			if (k < lo) out.push(startPt, startPt, startPt, startPt);
			else if (k === lo && k === hi)
				out.push(...partialBezierPoints(curve(k), loRes, hiRes));
			else if (k === lo) out.push(...partialBezierPoints(curve(k), loRes, 1));
			else if (k < hi) out.push(...curve(k).map(copyVec));
			else if (k === hi) out.push(...partialBezierPoints(curve(k), 0, hiRes));
			else out.push(endPt, endPt, endPt, endPt);
		}
		this.points = out.map(copyVec);
		return this;
	}

	/** Only the curves between proportions a and b, with no collapsed padding. */
	getPartialPoints(a: number, b: number): Vec3[] {
		const n = this.getNumCurves();
		if (n === 0 || b <= a) return [];
		const [lo, loRes] = integerInterpolate(0, n, a);
		const [hi, hiRes] = integerInterpolate(0, n, b);
		const out: Vec3[] = [];
		for (let k = lo; k <= hi; k++) {
			const c = this.getNthCurve(k);
			const s = k === lo ? loRes : 0;
			const e = k === hi ? hiRes : 1;
			if (e > s) out.push(...partialBezierPoints(c, s, e));
		}
		return out;
	}

	/**
	 * Give this and `mob` the same number of subpaths and of curves in each, splitting curves
	 * where one has fewer (manim's align_points).
	 */
	override alignPoints(mob: Mobject): void {
		if (!(mob instanceof VMobject)) {
			super.alignPoints(mob);
			return;
		}
		if (
			this.points.length === mob.points.length &&
			this.getSubpaths().length === mob.getSubpaths().length
		)
			return;
		if (this.points.length === 0)
			this.points = degenerate(this.getCenter(), mob.getNumCurves());
		if (mob.points.length === 0)
			mob.points = degenerate(mob.getCenter(), this.getNumCurves());
		const sp1 = this.getSubpaths();
		const sp2 = mob.getSubpaths();
		const nsp = Math.max(sp1.length, sp2.length);
		const pad = (sp: Vec3[][]) => {
			while (sp.length < nsp) {
				const last = sp[sp.length - 1];
				const p = last[last.length - 1];
				sp.push([copyVec(p), copyVec(p), copyVec(p), copyVec(p)]);
			}
		};
		pad(sp1);
		pad(sp2);
		const out1: Vec3[] = [];
		const out2: Vec3[] = [];
		for (let i = 0; i < nsp; i++) {
			let a = sp1[i];
			let b = sp2[i];
			const diff = b.length / 4 - a.length / 4;
			if (diff > 0) a = insertNCurves(a, diff);
			else if (diff < 0) b = insertNCurves(b, -diff);
			out1.push(...a);
			out2.push(...b);
		}
		this.points = out1;
		mob.points = out2;
	}

	override getPointMobject(center?: Vec3): Mobject {
		const c = super.getPointMobject(center) as VMobject;
		return c;
	}
}

function degenerate(p: Vec3, curves: number): Vec3[] {
	return Array.from({ length: 4 * Math.max(1, curves) }, () => copyVec(p));
}

/** A group of VMobjects; it has no points of its own. */
export class VGroup extends VMobject {
	constructor(...mobs: Mobject[]) {
		super();
		this.add(...mobs);
	}
}

/** The path of `vm` cut into `numDashes` dashes, each `dashedRatio` of its slot. */
export class DashedVMobject extends VMobject {
	constructor(
		vm: VMobject,
		opts: { numDashes?: number; dashedRatio?: number } = {},
	) {
		super();
		const numDashes = opts.numDashes ?? 15;
		const ratio = opts.dashedRatio ?? 0.5;
		const lengths = vm.getCurveLengths();
		const total = lengths.reduce((a, b) => a + b, 0);
		// Proportions are by curve count in getPartialPoints; convert arc length to them.
		const cum = [0];
		for (const l of lengths) cum.push(cum[cum.length - 1] + l);
		const toProp = (s: number) => {
			const target = s * total;
			for (let k = 0; k < lengths.length; k++)
				if (target <= cum[k + 1] || k === lengths.length - 1)
					return (
						(k + (lengths[k] === 0 ? 0 : (target - cum[k]) / lengths[k])) /
						lengths.length
					);
			return 1;
		};
		for (let i = 0; i < numDashes; i++) {
			const a = i / numDashes;
			const b = (i + ratio) / numDashes;
			const dash = new VMobject();
			dash.points = vm.getPartialPoints(toProp(a), toProp(b));
			this.add(dash);
		}
		this.setStyle(vm.getStyle());
		this.color = vm.color;
	}
}
