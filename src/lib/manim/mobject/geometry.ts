// Shapes built from cubic curves (after manimlib/mobject/geometry.py): lines, arrows, arcs,
// circles, dots, polygons and rectangles.

import {
	BLACK,
	DEFAULT_LIGHT_COLOR,
	DEFAULT_MOBJECT_COLOR,
	DOWN,
	LEFT,
	ORIGIN,
	RED,
	RIGHT,
	SMALL_BUFF,
	TAU,
	UP,
	YELLOW,
} from "../constants";
import {
	type Vec3,
	add,
	angleOfVector,
	copyVec,
	mul,
	norm,
	normalize,
	rotateVector,
	sub,
} from "../utils/vec";
import type { Mobject } from "./mobject";
import { DashedVMobject, VMobject, type VMobjectConfig } from "./vmobject";

// ---- Arcs and circles

export interface ArcConfig extends VMobjectConfig {
	startAngle?: number;
	angle?: number;
	radius?: number;
	arcCenter?: Vec3;
	/** Number of cubic pieces; 8 per full turn by default. */
	nComponents?: number;
}

/** Control points of a unit arc from startAngle through angle, as cubic pieces. */
export function arcPoints(
	startAngle: number,
	angle: number,
	nComponents: number,
): Vec3[] {
	const out: Vec3[] = [];
	const d = angle / nComponents;
	const h = (4 / 3) * Math.tan(d / 4);
	for (let i = 0; i < nComponents; i++) {
		const t0 = startAngle + i * d;
		const t1 = t0 + d;
		const a: Vec3 = [Math.cos(t0), Math.sin(t0), 0];
		const b: Vec3 = [Math.cos(t1), Math.sin(t1), 0];
		out.push(
			a,
			[a[0] - h * a[1], a[1] + h * a[0], 0],
			[b[0] + h * b[1], b[1] - h * b[0], 0],
			b,
		);
	}
	return out;
}

export class Arc extends VMobject {
	startAngle: number;
	angle: number;
	radius: number;
	arcCenter: Vec3;

	constructor(config: ArcConfig = {}) {
		super(config);
		this.startAngle = config.startAngle ?? 0;
		this.angle = config.angle ?? TAU / 4;
		this.radius = config.radius ?? 1;
		this.arcCenter = config.arcCenter ?? ORIGIN;
		const n =
			config.nComponents ??
			Math.max(2, Math.ceil((8 * Math.abs(this.angle)) / TAU));
		this.points = arcPoints(this.startAngle, this.angle, n);
		this.scale(this.radius, { aboutPoint: ORIGIN });
		this.shift(this.arcCenter);
	}

	/** Centre of the circle the arc lies on, recovered from its points. */
	getArcCenter(): Vec3 {
		const a = this.points[0];
		const h = this.points[1];
		const t = normalize(sub(h, a));
		const n: Vec3 = [-t[1], t[0], 0];
		const r =
			norm(sub(this.points[3], a)) === 0
				? this.radius
				: this.getCurrentRadius();
		return add(a, mul(n, Math.sign(this.angle || 1) * r));
	}

	private getCurrentRadius(): number {
		const a = this.points[0];
		const b = this.points[this.points.length - 1];
		const chord = norm(sub(b, a));
		const s = Math.abs(Math.sin(this.angle / 2));
		return s < 1e-9 ? this.getWidth() / 2 : chord / (2 * s);
	}
}

export class Circle extends Arc {
	constructor(config: ArcConfig = {}) {
		super({
			color: RED,
			...config,
			startAngle: config.startAngle ?? 0,
			angle: TAU,
			nComponents: config.nComponents ?? 8,
		});
	}

	/** Point on the circle at `angle` from its rightmost point. */
	pointAtAngle(angle: number): Vec3 {
		const c = this.getCenter();
		const r = this.getWidth() / 2;
		return add(c, [r * Math.cos(angle), r * Math.sin(angle), 0]);
	}

	/** Resize and move to surround `mob` with `buff` to spare. */
	surroundMobject(mob: Mobject, buff = 0.25): this {
		const w = mob.getWidth();
		const h = mob.getHeight();
		const r = Math.hypot(w, h) / 2 + buff;
		this.scale((2 * r) / (this.getWidth() || 1));
		return this.moveTo(mob);
	}
}

export class Dot extends Circle {
	constructor(point: Vec3 = ORIGIN, config: ArcConfig = {}) {
		super({
			radius: 0.08,
			color: DEFAULT_MOBJECT_COLOR,
			fillOpacity: 1,
			strokeWidth: 0,
			...config,
			arcCenter: point,
		});
	}
}

export class SmallDot extends Dot {
	constructor(point: Vec3 = ORIGIN, config: ArcConfig = {}) {
		super(point, { radius: 0.04, ...config });
	}
}

export class Ellipse extends Circle {
	constructor(config: ArcConfig & { width?: number; height?: number } = {}) {
		super(config);
		this.stretch((config.width ?? 2) / this.getWidth(), 0);
		this.stretch((config.height ?? 1) / this.getHeight(), 1);
	}
}

export class Annulus extends VMobject {
	constructor(
		config: VMobjectConfig & {
			innerRadius?: number;
			outerRadius?: number;
			arcCenter?: Vec3;
		} = {},
	) {
		super({ fillOpacity: 1, strokeWidth: 0, ...config });
		const outer = arcPoints(0, TAU, 8).map((p) =>
			mul(p, config.outerRadius ?? 2),
		);
		const inner = arcPoints(0, -TAU, 8).map((p) =>
			mul(p, config.innerRadius ?? 1),
		);
		this.points = [...outer, ...inner];
		this.shift(config.arcCenter ?? ORIGIN);
	}
}

// ---- Lines and arrows

export interface LineConfig extends VMobjectConfig {
	/** Space left free at each end. */
	buff?: number;
	/** Bend the line into an arc turning by this angle. */
	pathArc?: number;
}

export class Line extends VMobject {
	buff: number;
	pathArc: number;

	constructor(
		start: Vec3 | Mobject = LEFT,
		end: Vec3 | Mobject = RIGHT,
		config: LineConfig = {},
	) {
		super(config);
		this.buff = config.buff ?? 0;
		this.pathArc = config.pathArc ?? 0;
		this.setStartAndEnd(start, end);
	}

	protected setStartAndEnd(start: Vec3 | Mobject, end: Vec3 | Mobject): void {
		const s0 = pointOf(start);
		const e0 = pointOf(end);
		const dir = normalize(sub(e0, s0));
		// Start from the boundary of a mobject end, as manim does.
		const s = isMob(start) ? start.getCriticalPoint(dir) : s0;
		const e = isMob(end) ? end.getCriticalPoint(mul(dir, -1)) : e0;
		this.setPointsByEnds(s, e);
	}

	setPointsByEnds(start: Vec3, end: Vec3): this {
		if (Math.abs(this.pathArc) > 1e-6) {
			const arc = new Arc({
				angle: this.pathArc,
				startAngle: -Math.PI / 2 - this.pathArc / 2,
			});
			const a = arc.points[0];
			const b = arc.points[arc.points.length - 1];
			// Map the arc's chord onto start-end.
			const chord = sub(b, a);
			const target = sub(end, start);
			const scale = norm(target) / (norm(chord) || 1);
			const rot = angleOfVector(target) - angleOfVector(chord);
			this.points = arc.points.map((p) =>
				add(start, mul(rotateVector(sub(p, a), rot), scale)),
			);
		} else this.setPointsAsCorners([start, end]);
		if (this.buff > 0) {
			const len = this.getArcLength();
			if (len > 2 * this.buff) {
				const a = this.buff / len;
				this.points = this.getPartialPoints(a, 1 - a);
			}
		}
		return this;
	}

	putStartAndEndOn(start: Vec3, end: Vec3): this {
		const [s, e] = [this.getStart(), this.getEnd()];
		const v = sub(e, s);
		const w = sub(end, start);
		const nv = norm(v);
		if (nv === 0) return this.setPointsByEnds(start, end);
		this.scale(norm(w) / nv, { aboutPoint: s });
		this.rotate(angleOfVector(w) - angleOfVector(v), { aboutPoint: s });
		return this.shift(sub(start, s));
	}

	getVector(): Vec3 {
		return sub(this.getEnd(), this.getStart());
	}
	getUnitVector(): Vec3 {
		return normalize(this.getVector());
	}
	getAngle(): number {
		return angleOfVector(this.getVector());
	}
	getLength(): number {
		return norm(this.getVector());
	}
	getSlope(): number {
		const v = this.getVector();
		return v[1] / v[0];
	}

	setLength(length: number): this {
		return this.scale(length / (this.getLength() || 1));
	}
}

function isMob(x: Vec3 | Mobject): x is Mobject {
	return !Array.isArray(x);
}
function pointOf(x: Vec3 | Mobject): Vec3 {
	return isMob(x) ? x.getCenter() : copyVec(x);
}

export class DashedLine extends Line {
	constructor(
		start: Vec3 | Mobject = LEFT,
		end: Vec3 | Mobject = RIGHT,
		config: LineConfig & { dashLength?: number; dashedRatio?: number } = {},
	) {
		super(start, end, config);
		const dashLength = config.dashLength ?? 0.05;
		const ratio = config.dashedRatio ?? 0.5;
		const numDashes = Math.max(
			2,
			Math.ceil((this.getLength() * ratio) / dashLength),
		);
		const dashes = new DashedVMobject(this, { numDashes, dashedRatio: ratio });
		// Keep the ends as invisible points so getStart / getEnd still work.
		this.add(...dashes.submobjects);
		this.strokeOpacity = 0;
		this.strokeWidth = 0;
		for (const d of this.submobjects)
			(d as VMobject).setStyle({
				...this.getStyle(),
				strokeWidth: config.strokeWidth ?? 4,
				strokeOpacity: config.strokeOpacity ?? 1,
			});
	}
}

/** Filled triangle at the end of an arrow, pointing along +x before it is placed. */
export class ArrowTip extends VMobject {
	constructor(
		config: VMobjectConfig & { length?: number; width?: number } = {},
	) {
		super({ fillOpacity: 1, strokeWidth: 0, ...config });
		const l = config.length ?? 0.35;
		const w = config.width ?? 0.35;
		this.setPointsAsCorners([
			[0, 0, 0],
			[-l, w / 2, 0],
			[-l, -w / 2, 0],
			[0, 0, 0],
		]);
	}
}

export interface ArrowConfig extends LineConfig {
	tipLength?: number;
	tipWidthRatio?: number;
	/** Largest tip length as a fraction of the arrow's length. */
	maxTipLengthToLengthRatio?: number;
}

export class Arrow extends Line {
	tip: ArrowTip;

	constructor(
		start: Vec3 | Mobject = LEFT,
		end: Vec3 | Mobject = RIGHT,
		config: ArrowConfig = {},
	) {
		super(start, end, {
			buff: 0.25,
			strokeWidth: 6,
			color: DEFAULT_MOBJECT_COLOR,
			...config,
		});
		const len = this.getLength();
		const tipLength = Math.min(
			config.tipLength ?? 0.3,
			len * (config.maxTipLengthToLengthRatio ?? 0.25),
		);
		const tip = new ArrowTip({
			length: tipLength,
			width: tipLength * (config.tipWidthRatio ?? 1),
			color: this.strokeColor,
		});
		const end2 = this.getEnd();
		const angle = this.getAngle();
		tip.rotate(angle, { aboutPoint: ORIGIN }).shift(end2);
		// Shorten the shaft so its round cap hides under the tip.
		this.points = this.getPartialPoints(0, 1 - (tipLength * 0.6) / (len || 1));
		this.tip = tip;
		this.add(tip);
	}

	/** End of the arrow, at the tip's point. */
	override getEnd(): Vec3 {
		return this.tip ? copyVec(this.tip.points[0]) : super.getEnd();
	}
}

export class Vector extends Arrow {
	constructor(direction: Vec3 = RIGHT, config: ArrowConfig = {}) {
		super(ORIGIN, direction, { buff: 0, ...config });
	}
}

export class DoubleArrow extends Arrow {
	constructor(
		start: Vec3 | Mobject = LEFT,
		end: Vec3 | Mobject = RIGHT,
		config: ArrowConfig = {},
	) {
		super(start, end, config);
		const t2 = this.tip.copy();
		t2.rotate(Math.PI, { aboutPoint: this.getCenter() });
		this.add(t2);
	}
}

// ---- Polygons

export class Polygon extends VMobject {
	vertices: Vec3[];

	constructor(vertices: Vec3[], config: VMobjectConfig = {}) {
		super({ color: DEFAULT_MOBJECT_COLOR, ...config });
		this.vertices = vertices.map(copyVec);
		this.setPointsAsCorners([...vertices, vertices[0]]);
	}

	getVertices(): Vec3[] {
		return this.getAnchors().slice(0, -1);
	}
}

export class RegularPolygon extends Polygon {
	constructor(
		n = 6,
		config: VMobjectConfig & { startAngle?: number; radius?: number } = {},
	) {
		const start = config.startAngle ?? (n % 2 === 0 ? 0 : Math.PI / 2);
		const r = config.radius ?? 1;
		const verts: Vec3[] = Array.from({ length: n }, (_, i) => {
			const a = start + (TAU * i) / n;
			return [r * Math.cos(a), r * Math.sin(a), 0] as Vec3;
		});
		super(verts, config);
	}
}

export class Triangle extends RegularPolygon {
	constructor(
		config: VMobjectConfig & { startAngle?: number; radius?: number } = {},
	) {
		super(3, config);
	}
}

export class Rectangle extends Polygon {
	constructor(
		config: VMobjectConfig & { width?: number; height?: number } = {},
	) {
		const w = (config.width ?? 4) / 2;
		const h = (config.height ?? 2) / 2;
		super(
			[
				[-w, h, 0],
				[w, h, 0],
				[w, -h, 0],
				[-w, -h, 0],
			],
			config,
		);
	}
}

export class Square extends Rectangle {
	constructor(config: VMobjectConfig & { sideLength?: number } = {}) {
		const s = config.sideLength ?? 2;
		super({ ...config, width: s, height: s });
	}
}

/** Rectangle around a mobject, `buff` from it on every side. */
export class SurroundingRectangle extends Rectangle {
	constructor(mob: Mobject, config: VMobjectConfig & { buff?: number } = {}) {
		const buff = config.buff ?? SMALL_BUFF;
		super({
			color: YELLOW,
			...config,
			width: mob.getWidth() + 2 * buff,
			height: mob.getHeight() + 2 * buff,
		});
		this.moveTo(mob);
	}
}

/** Dark filled rectangle behind a mobject, to make it readable over busy figures. */
export class BackgroundRectangle extends SurroundingRectangle {
	constructor(mob: Mobject, config: VMobjectConfig & { buff?: number } = {}) {
		super(mob, {
			color: BLACK,
			fillOpacity: 0.75,
			strokeWidth: 0,
			buff: 0,
			...config,
		});
	}
}

/** Small right-angle mark. */
export class Elbow extends VMobject {
	constructor(
		config: VMobjectConfig & { width?: number; angle?: number } = {},
	) {
		super({ color: DEFAULT_LIGHT_COLOR, strokeWidth: 2, ...config });
		const w = config.width ?? 0.2;
		this.setPointsAsCorners([
			mul(UP, w),
			add(mul(UP, w), mul(RIGHT, w)),
			mul(RIGHT, w),
		]);
		this.rotate(config.angle ?? 0, { aboutPoint: ORIGIN });
	}
}

/** Curly brace under a mobject (pointing `direction`), drawn as one filled path. */
export class Brace extends VMobject {
	tipPoint: Vec3;
	direction: Vec3;

	constructor(
		mob: Mobject,
		direction: Vec3 = DOWN,
		config: VMobjectConfig & { buff?: number } = {},
	) {
		super({
			color: DEFAULT_MOBJECT_COLOR,
			fillOpacity: 1,
			strokeWidth: 0,
			...config,
		});
		const angle = angleOfVector(direction) + Math.PI / 2;
		const rotated = mob.copy().rotate(-angle, { aboutPoint: ORIGIN });
		const left = rotated.getCriticalPoint([-1, -1, 0]);
		const right = rotated.getCriticalPoint([1, -1, 0]);
		const w = right[0] - left[0];
		const h = Math.min(0.25, 0.1 + w * 0.05);
		const th = 0.035;
		const y0 = left[1] - (config.buff ?? 0.2);
		const x0 = left[0];
		const xm = x0 + w / 2;
		// Upper edge and lower edge of the brace, each as two S-curves meeting at the tip.
		const top = (x: number) => [x, y0, 0] as Vec3;
		this.startNewPath(top(x0));
		this.addCubicBezierCurveTo(
			[x0, y0 - h * 0.9, 0],
			[xm, y0 - h * 0.1, 0],
			[xm, y0 - h, 0],
		);
		this.addCubicBezierCurveTo(
			[xm, y0 - h * 0.1, 0],
			[x0 + w, y0 - h * 0.9, 0],
			top(x0 + w),
		);
		this.addCubicBezierCurveTo(
			[x0 + w, y0 - h * 0.9 - th, 0],
			[xm + th, y0 - h * 0.1 - th, 0],
			[xm, y0 - h - th, 0],
		);
		this.addCubicBezierCurveTo(
			[xm - th, y0 - h * 0.1 - th, 0],
			[x0, y0 - h * 0.9 - th, 0],
			top(x0),
		);
		this.rotate(angle, { aboutPoint: ORIGIN });
		this.tipPoint = rotateVector([xm, y0 - h - th, 0], angle);
		this.direction = normalize(direction);
	}

	/** Place `mob` just beyond the brace's tip. */
	putAtTip(mob: Mobject, buff = SMALL_BUFF): Mobject {
		return mob.nextTo(this.tipPoint, this.direction, { buff });
	}
}
