// Mobject: the base of everything drawn (after manimlib/mobject/mobject.py).
//
// A mobject holds a list of points and a list of submobjects; together they form its
// "family". Methods that move or restyle a mobject act on its whole family and return `this`
// so calls chain: `circle.shift(LEFT).scale(2).setColor(BLUE)`.
//
// Naming follows manim with camelCase (`next_to` -> `nextTo`, `get_center` -> `getCenter`);
// keyword arguments become an options object (`nextTo(m, UP, { buff: 0.5 })`).

import {
	DEFAULT_MOBJECT_COLOR,
	DEFAULT_MOBJECT_TO_EDGE_BUFF,
	DEFAULT_MOBJECT_TO_MOBJECT_BUFF,
	FRAME_HEIGHT,
	FRAME_WIDTH,
	ORIGIN,
	OUT,
	RIGHT,
	UP,
} from "../constants";
import { type Color, colorGradient, interpolateColor } from "../utils/color";
import { type PathFunc, straightPath } from "../utils/paths";
import {
	type Vec3,
	add,
	copyVec,
	lerp,
	mul,
	rotateVector,
	sub,
} from "../utils/vec";

/** Size of the visible frame in scene units; the Scene sets it from the canvas aspect ratio. */
export const frame = { width: FRAME_WIDTH, height: FRAME_HEIGHT };

export type Updater<T extends Mobject = Mobject> = (mob: T, dt: number) => void;
interface UpdaterEntry {
	fn: Updater<Mobject>;
	usesDt: boolean;
}

export interface MobjectConfig {
	color?: Color;
	opacity?: number;
	name?: string;
}

/** Options for the `.animate` builder, the same as an Animation's. */
export interface AnimateConfig {
	runTime?: number;
	rateFunc?: (t: number) => number;
	lagRatio?: number;
	pathArcAngle?: number;
}

/**
 * What `mob.animate` returns: every method of the mobject, recorded instead of run. Pass it to
 * `scene.play` to animate from the mobject's state at that moment to the state the recorded
 * calls produce (manim's `_AnimationBuilder`).
 */
export type AnimateBuilder<T> = {
	[K in Exclude<
		keyof T,
		"animate" | "target" | "savedState" | "submobjects"
	> as T[K] extends (...args: never[]) => unknown ? K : never]: T[K] extends (
		...args: infer A
	) => unknown
		? (...args: A) => AnimateBuilder<T>
		: never;
} & {
	readonly __animate: {
		mobject: Mobject;
		calls: [string, unknown[]][];
		config: AnimateConfig;
	};
	/** Set the run time, rate function or path of the animation. */
	withConfig(config: AnimateConfig): AnimateBuilder<T>;
};

export function isAnimateBuilder(x: unknown): x is AnimateBuilder<Mobject> {
	return typeof x === "object" && x !== null && "__animate" in x;
}

let nextId = 1;

export interface PointOpts {
	aboutPoint?: Vec3;
	aboutEdge?: Vec3;
}

export class Mobject {
	id = nextId++;
	name: string;
	points: Vec3[] = [];
	submobjects: Mobject[] = [];
	color: Color;
	opacity: number;
	updaters: UpdaterEntry[] = [];
	updatingSuspended = false;
	target?: Mobject;
	savedState?: Mobject;

	constructor(config: MobjectConfig = {}) {
		this.name = config.name ?? this.constructor.name;
		this.color = config.color ?? DEFAULT_MOBJECT_COLOR;
		this.opacity = config.opacity ?? 1;
	}

	// ---- Family

	add(...mobs: Mobject[]): this {
		for (const m of mobs) {
			if (m === this) throw new Error("Mobject cannot contain itself");
			const i = this.submobjects.indexOf(m);
			if (i >= 0) this.submobjects.splice(i, 1);
			this.submobjects.push(m);
		}
		return this;
	}

	addToBack(...mobs: Mobject[]): this {
		this.remove(...mobs);
		this.submobjects.unshift(...mobs);
		return this;
	}

	remove(...mobs: Mobject[]): this {
		this.submobjects = this.submobjects.filter((m) => !mobs.includes(m));
		return this;
	}

	/** This mobject followed by all its descendants, depth first. */
	getFamily(): Mobject[] {
		return [this, ...this.submobjects.flatMap((m) => m.getFamily())];
	}

	familyMembersWithPoints(): Mobject[] {
		return this.getFamily().filter((m) => m.points.length > 0);
	}

	get(i: number): Mobject {
		return this.submobjects[i < 0 ? this.submobjects.length + i : i];
	}

	get length(): number {
		return this.submobjects.length;
	}

	// ---- Points

	setPoints(points: Vec3[]): this {
		this.points = points.map(copyVec);
		return this;
	}

	appendPoints(points: Vec3[]): this {
		this.points.push(...points.map(copyVec));
		return this;
	}

	hasPoints(): boolean {
		return this.points.length > 0;
	}

	getAllPoints(): Vec3[] {
		return this.getFamily().flatMap((m) => m.points);
	}

	/** Apply `fn` to every point of the family, measured from `aboutPoint`. */
	applyPointsFunction(fn: (p: Vec3) => Vec3, opts: PointOpts = {}): this {
		let about = opts.aboutPoint;
		if (!about)
			about = opts.aboutEdge ? this.getCriticalPoint(opts.aboutEdge) : ORIGIN;
		for (const m of this.getFamily())
			m.points = m.points.map((p) => add(fn(sub(p, about)), about));
		return this;
	}

	shift(...vectors: Vec3[]): this {
		const v = vectors.reduce((a, b) => add(a, b), [0, 0, 0] as Vec3);
		for (const m of this.getFamily()) m.points = m.points.map((p) => add(p, v));
		return this;
	}

	/** Scale about the centre, or about `aboutPoint` / `aboutEdge`. */
	scale(factor: number | Vec3, opts: PointOpts = {}): this {
		const f: Vec3 =
			typeof factor === "number" ? [factor, factor, factor] : factor;
		return this.applyPointsFunction(
			(p) => [p[0] * f[0], p[1] * f[1], p[2] * f[2]],
			this.defaultAbout(opts),
		);
	}

	stretch(factor: number, dim: number, opts: PointOpts = {}): this {
		return this.applyPointsFunction((p) => {
			const q = copyVec(p);
			q[dim] *= factor;
			return q;
		}, this.defaultAbout(opts));
	}

	rotate(angle: number, opts: PointOpts & { axis?: Vec3 } = {}): this {
		const axis = opts.axis ?? OUT;
		return this.applyPointsFunction(
			(p) => rotateVector(p, angle, axis),
			this.defaultAbout(opts),
		);
	}

	flip(axis: Vec3 = UP, opts: PointOpts = {}): this {
		return this.rotate(Math.PI, { ...opts, axis });
	}

	/** Apply `fn` to every point, about the origin. */
	applyFunction(fn: (p: Vec3) => Vec3): this {
		return this.applyPointsFunction(fn, { aboutPoint: ORIGIN });
	}

	private defaultAbout(opts: PointOpts): PointOpts {
		if (opts.aboutPoint || opts.aboutEdge) return opts;
		return { aboutPoint: this.getCenter() };
	}

	// ---- Bounding box

	/** [min corner, centre, max corner] of the family's points. */
	getBoundingBox(): [Vec3, Vec3, Vec3] {
		const pts = this.getAllPoints();
		if (pts.length === 0)
			return [copyVec(ORIGIN), copyVec(ORIGIN), copyVec(ORIGIN)];
		const lo: Vec3 = [
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
		];
		const hi: Vec3 = [
			Number.NEGATIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
		];
		for (const p of pts)
			for (let d = 0; d < 3; d++) {
				if (p[d] < lo[d]) lo[d] = p[d];
				if (p[d] > hi[d]) hi[d] = p[d];
			}
		return [lo, mul(add(lo, hi), 0.5), hi];
	}

	/** Point of the bounding box in a direction, e.g. UR for the top-right corner. */
	getCriticalPoint(direction: Vec3): Vec3 {
		const [lo, mid, hi] = this.getBoundingBox();
		return [0, 1, 2].map((d) =>
			direction[d] < 0 ? lo[d] : direction[d] > 0 ? hi[d] : mid[d],
		) as Vec3;
	}

	getEdgeCenter(direction: Vec3): Vec3 {
		return this.getCriticalPoint(direction);
	}
	getCorner(direction: Vec3): Vec3 {
		return this.getCriticalPoint(direction);
	}
	getCenter(): Vec3 {
		return this.getBoundingBox()[1];
	}
	getTop(): Vec3 {
		return this.getCriticalPoint(UP);
	}
	getBottom(): Vec3 {
		return this.getCriticalPoint([0, -1, 0]);
	}
	getRight(): Vec3 {
		return this.getCriticalPoint(RIGHT);
	}
	getLeft(): Vec3 {
		return this.getCriticalPoint([-1, 0, 0]);
	}

	lengthOverDim(dim: number): number {
		const [lo, , hi] = this.getBoundingBox();
		return hi[dim] - lo[dim];
	}
	getWidth(): number {
		return this.lengthOverDim(0);
	}
	getHeight(): number {
		return this.lengthOverDim(1);
	}
	getX(): number {
		return this.getCenter()[0];
	}
	getY(): number {
		return this.getCenter()[1];
	}

	setX(x: number): this {
		return this.shift([x - this.getX(), 0, 0]);
	}
	setY(y: number): this {
		return this.shift([0, y - this.getY(), 0]);
	}

	/** First point of the mobject itself (not its family). */
	getStart(): Vec3 {
		return copyVec(this.points[0] ?? this.getCenter());
	}
	getEnd(): Vec3 {
		return copyVec(this.points[this.points.length - 1] ?? this.getCenter());
	}

	// ---- Positioning

	center(): this {
		return this.shift(mul(this.getCenter(), -1));
	}

	/** Move so that the centre (or `alignedEdge`) lands on a point or another mobject's. */
	moveTo(target: Vec3 | Mobject, opts: { alignedEdge?: Vec3 } = {}): this {
		const edge = opts.alignedEdge ?? ORIGIN;
		const point =
			target instanceof Mobject ? target.getCriticalPoint(edge) : target;
		return this.shift(sub(point, this.getCriticalPoint(edge)));
	}

	/** Place beside a point or mobject in `direction`, `buff` units away. */
	nextTo(
		target: Vec3 | Mobject,
		direction: Vec3 = RIGHT,
		opts: { buff?: number; alignedEdge?: Vec3 } = {},
	): this {
		const buff = opts.buff ?? DEFAULT_MOBJECT_TO_MOBJECT_BUFF;
		const edge = opts.alignedEdge ?? ORIGIN;
		const key = add(edge, direction);
		const targetPoint =
			target instanceof Mobject ? target.getCriticalPoint(key) : target;
		const keyToAlign = sub(edge, direction);
		return this.shift(
			add(
				sub(targetPoint, this.getCriticalPoint(keyToAlign)),
				mul(direction, buff),
			),
		);
	}

	toEdge(edge: Vec3, buff = DEFAULT_MOBJECT_TO_EDGE_BUFF): this {
		return this.alignOnBorder(edge, buff);
	}

	toCorner(
		corner: Vec3 = [-1, -1, 0],
		buff = DEFAULT_MOBJECT_TO_EDGE_BUFF,
	): this {
		return this.alignOnBorder(corner, buff);
	}

	private alignOnBorder(direction: Vec3, buff: number): this {
		const half: Vec3 = [frame.width / 2, frame.height / 2, 0];
		const targetPoint: Vec3 = [
			Math.sign(direction[0]) * half[0],
			Math.sign(direction[1]) * half[1],
			0,
		];
		const pointToAlign = this.getCriticalPoint(direction);
		const shift = sub(targetPoint, pointToAlign);
		const mask: Vec3 = [
			Math.abs(Math.sign(direction[0])),
			Math.abs(Math.sign(direction[1])),
			0,
		];
		return this.shift([
			(shift[0] - Math.sign(direction[0]) * buff) * mask[0],
			(shift[1] - Math.sign(direction[1]) * buff) * mask[1],
			0,
		]);
	}

	/** Shift so this lies inside the frame, `buff` from its edges. */
	shiftOntoScreen(buff = DEFAULT_MOBJECT_TO_EDGE_BUFF): this {
		const half = [frame.width / 2 - buff, frame.height / 2 - buff];
		for (const d of [0, 1]) {
			const [lo, , hi] = this.getBoundingBox();
			const v: Vec3 = [0, 0, 0];
			if (hi[d] > half[d]) v[d] = half[d] - hi[d];
			else if (lo[d] < -half[d]) v[d] = -half[d] - lo[d];
			this.shift(v);
		}
		return this;
	}

	/** Line up the `direction` edge with the same edge of another mobject or point. */
	alignTo(target: Vec3 | Mobject, direction: Vec3): this {
		const point =
			target instanceof Mobject ? target.getCriticalPoint(direction) : target;
		const own = this.getCriticalPoint(direction);
		const v: Vec3 = [0, 0, 0];
		for (let d = 0; d < 3; d++)
			if (direction[d] !== 0) v[d] = point[d] - own[d];
		return this.shift(v);
	}

	rescaleToFit(length: number, dim: number, stretch = false): this {
		const old = this.lengthOverDim(dim);
		if (old === 0) return this;
		return stretch ? this.stretch(length / old, dim) : this.scale(length / old);
	}
	setWidth(width: number, stretch = false): this {
		return this.rescaleToFit(width, 0, stretch);
	}
	setHeight(height: number, stretch = false): this {
		return this.rescaleToFit(height, 1, stretch);
	}
	/** Scale down (never up) so the width is at most `width`. */
	setMaxWidth(width: number): this {
		return this.getWidth() > width ? this.setWidth(width) : this;
	}

	/** Lay the submobjects out in a row (or column) `buff` apart. */
	arrange(
		direction: Vec3 = RIGHT,
		opts: { buff?: number; center?: boolean; alignedEdge?: Vec3 } = {},
	): this {
		const subs = this.submobjects;
		for (let i = 1; i < subs.length; i++)
			subs[i].nextTo(subs[i - 1], direction, {
				buff: opts.buff,
				alignedEdge: opts.alignedEdge,
			});
		if (opts.center ?? true) this.center();
		return this;
	}

	/** Scale and move so this covers `mob` in one dimension (0 = width, 1 = height). */
	replace(mob: Mobject, dimToMatch = 0, stretch = false): this {
		if (stretch) {
			this.stretch(mob.getWidth() / (this.getWidth() || 1), 0);
			this.stretch(mob.getHeight() / (this.getHeight() || 1), 1);
		} else this.rescaleToFit(mob.lengthOverDim(dimToMatch), dimToMatch);
		return this.moveTo(mob);
	}

	surround(mob: Mobject, buff = 0.25, dimToMatch = 0): this {
		this.replace(mob, dimToMatch);
		const len = this.lengthOverDim(dimToMatch);
		if (len > 0) this.scale((len + buff) / len);
		return this;
	}

	// ---- Style

	setColor(color: Color, family = true): this {
		for (const m of family ? this.getFamily() : [this]) m.color = color;
		return this;
	}

	getColor(): Color {
		return this.color;
	}

	setOpacity(opacity: number, family = true): this {
		for (const m of family ? this.getFamily() : [this]) m.opacity = opacity;
		return this;
	}

	/** Dim the mobject: 0 keeps it, 1 makes it invisible. */
	fade(darkness = 0.5): this {
		for (const m of this.getFamily())
			m.setOpacity(m.getOpacity() * (1 - darkness), false);
		return this;
	}

	getOpacity(): number {
		return this.opacity;
	}

	matchColor(mob: Mobject): this {
		return this.setColor(mob.getColor());
	}

	/** Colour the submobjects along a gradient through `colors`. */
	setColorByGradient(...colors: Color[]): this {
		const leaves = this.familyMembersWithPoints();
		const grad = colorGradient(colors, leaves.length);
		leaves.forEach((m, i) => m.setColor(grad[i], false));
		return this;
	}

	// ---- Updaters

	/**
	 * Run `fn(mob, dt)` every frame. An updater that takes one argument is called with the
	 * mobject only; one that takes `dt` also gets the seconds since the last frame.
	 */
	addUpdater(fn: Updater<this>, callUpdater = true): this {
		this.updaters.push({ fn: fn as Updater<Mobject>, usesDt: fn.length >= 2 });
		if (callUpdater) fn(this, 0);
		return this;
	}

	removeUpdater(fn: Updater<this>): this {
		this.updaters = this.updaters.filter((u) => u.fn !== fn);
		return this;
	}

	clearUpdaters(family = true): this {
		for (const m of family ? this.getFamily() : [this]) m.updaters = [];
		return this;
	}

	update(dt = 0, recursive = true): this {
		if (this.updatingSuspended) return this;
		for (const u of this.updaters) u.fn(this, dt);
		if (recursive) for (const m of this.submobjects) m.update(dt, true);
		return this;
	}

	hasUpdaters(): boolean {
		return this.getFamily().some((m) => m.updaters.length > 0);
	}

	suspendUpdating(): this {
		for (const m of this.getFamily()) m.updatingSuspended = true;
		return this;
	}

	resumeUpdating(): this {
		for (const m of this.getFamily()) m.updatingSuspended = false;
		return this;
	}

	// ---- Copies and states

	/** Deep copy: the family, points and style are copied, functions are shared. */
	copy(): this {
		return cloneMobject(this, new Map()) as this;
	}

	generateTarget(): Mobject {
		this.target = undefined;
		this.target = this.copy();
		return this.target;
	}

	saveState(): this {
		this.savedState = undefined;
		this.savedState = this.copy();
		return this;
	}

	restore(): this {
		if (!this.savedState)
			throw new Error("restore() called before saveState()");
		return this.become(this.savedState);
	}

	/** Take on the points, family and style of `mob`, keeping this object's updaters. */
	become(mob: Mobject): this {
		const c = mob.copy() as unknown as Record<string, unknown>;
		const self = this as unknown as Record<string, unknown>;
		for (const k of Object.keys(c)) {
			if (
				k === "id" ||
				k === "updaters" ||
				k === "savedState" ||
				k === "target" ||
				k === "updatingSuspended"
			)
				continue;
			self[k] = c[k];
		}
		return this;
	}

	// ---- Interpolation (used by Transform and friends)

	/** Set this to the blend of `m1` and `m2` at `alpha`; families must already be aligned. */
	interpolate(
		m1: Mobject,
		m2: Mobject,
		alpha: number,
		pathFunc: PathFunc = straightPath,
	): this {
		const n = Math.min(m1.points.length, m2.points.length);
		const pts: Vec3[] = new Array(n);
		for (let i = 0; i < n; i++)
			pts[i] = pathFunc(m1.points[i], m2.points[i], alpha);
		this.points = pts;
		this.interpolateStyle(m1, m2, alpha);
		return this;
	}

	interpolateStyle(m1: Mobject, m2: Mobject, alpha: number): void {
		this.color = interpolateColor(m1.color, m2.color, alpha);
		this.opacity = lerp(m1.opacity, m2.opacity, alpha);
	}

	/** Give this and `mob` matching families and point counts, so they can be interpolated. */
	alignData(mob: Mobject): void {
		this.alignSubmobjects(mob);
		const a = this.getFamily();
		const b = mob.getFamily();
		for (let i = 0; i < a.length; i++) a[i].alignPoints(b[i]);
	}

	alignSubmobjects(mob: Mobject): void {
		const n1 = this.submobjects.length;
		const n2 = mob.submobjects.length;
		if (n1 < n2) this.addNMoreSubmobjects(n2 - n1);
		else if (n2 < n1) mob.addNMoreSubmobjects(n1 - n2);
		for (let i = 0; i < this.submobjects.length; i++)
			this.submobjects[i].alignSubmobjects(mob.submobjects[i]);
	}

	/** Pad the submobject list by repeating members as invisible copies. */
	addNMoreSubmobjects(n: number): void {
		if (n <= 0) return;
		const curr = this.submobjects.length;
		if (curr === 0) {
			for (let i = 0; i < n; i++) this.submobjects.push(this.getPointMobject());
			return;
		}
		const target = curr + n;
		const counts = new Array<number>(curr).fill(0);
		for (let i = 0; i < target; i++) counts[Math.floor((i * curr) / target)]++;
		const out: Mobject[] = [];
		this.submobjects.forEach((m, k) => {
			out.push(m);
			for (let j = 1; j < counts[k]; j++) out.push(m.copy().fade(1));
		});
		this.submobjects = out;
	}

	/** A copy shrunk to a single point at the centre, with no submobjects. */
	getPointMobject(center?: Vec3): Mobject {
		const c = this.copy();
		c.submobjects = [];
		const p = center ?? this.getCenter();
		c.points = c.points.map(() => copyVec(p));
		c.setOpacity(0);
		return c;
	}

	/** Match point counts with `mob` by repeating points (subclasses do better). */
	alignPoints(mob: Mobject): void {
		const n = Math.max(this.points.length, mob.points.length);
		this.resizePoints(n);
		mob.resizePoints(n);
	}

	resizePoints(n: number): void {
		const m = this.points.length;
		if (m === n) return;
		if (m === 0) {
			const c = this.getCenter();
			this.points = Array.from({ length: n }, () => copyVec(c));
			return;
		}
		this.points = Array.from({ length: n }, (_, i) =>
			copyVec(this.points[Math.floor((i * m) / n)]),
		);
	}

	/** Become the part of `mob` between proportions a and b; drawn mobjects override this. */
	pointwiseBecomePartial(_mob: Mobject, _a: number, _b: number): this {
		return this;
	}

	// ---- Animation builder

	/** Record method calls to animate: `scene.play(square.animate.shift(RIGHT).rotate(PI / 4))`. */
	get animate(): AnimateBuilder<this> {
		const state = {
			mobject: this as Mobject,
			calls: [] as [string, unknown[]][],
			config: {} as AnimateConfig,
		};
		const builder: AnimateBuilder<this> = new Proxy(
			{} as AnimateBuilder<this>,
			{
				get(_t, prop) {
					if (prop === "__animate") return state;
					if (prop === "withConfig")
						return (config: AnimateConfig) => {
							Object.assign(state.config, config);
							return builder;
						};
					if (typeof prop !== "string") return undefined;
					return (...args: unknown[]) => {
						state.calls.push([prop, args]);
						return builder;
					};
				},
				has(_t, prop) {
					return prop === "__animate";
				},
			},
		);
		return builder;
	}
}

/** Group of mobjects of any kind. */
export class Group extends Mobject {
	constructor(...mobs: Mobject[]) {
		super();
		this.add(...mobs);
	}
}

// ---- Deep copy with a memo, so references inside a family (e.g. Axes.xAxis) stay shared.

function cloneValue(v: unknown, memo: Map<object, unknown>): unknown {
	if (v instanceof Mobject) return cloneMobject(v, memo);
	if (Array.isArray(v)) {
		if (memo.has(v)) return memo.get(v);
		const out: unknown[] = [];
		memo.set(v, out);
		for (const x of v)
			out.push(typeof x === "number" ? x : cloneValue(x, memo));
		return out;
	}
	if (
		v !== null &&
		typeof v === "object" &&
		Object.getPrototypeOf(v) === Object.prototype
	) {
		if (memo.has(v)) return memo.get(v);
		const out: Record<string, unknown> = {};
		memo.set(v, out);
		for (const [k, x] of Object.entries(v)) out[k] = cloneValue(x, memo);
		return out;
	}
	return v;
}

function cloneMobject(m: Mobject, memo: Map<object, unknown>): Mobject {
	const seen = memo.get(m);
	if (seen) return seen as Mobject;
	const c = Object.create(Object.getPrototypeOf(m)) as Record<string, unknown>;
	memo.set(m, c);
	for (const k of Object.keys(m)) {
		if (k === "target" || k === "savedState") {
			c[k] = undefined;
			continue;
		}
		c[k] = cloneValue((m as unknown as Record<string, unknown>)[k], memo);
	}
	c.id = nextId++;
	return c as unknown as Mobject;
}

/** Apply recorded `.animate` calls to a mobject (used when the animation begins). */
export function applyCalls(mob: Mobject, calls: [string, unknown[]][]): void {
	const rec = mob as unknown as Record<string, (...a: unknown[]) => unknown>;
	for (const [name, args] of calls) {
		if (typeof rec[name] !== "function")
			throw new Error(`.animate: ${mob.name} has no method ${name}`);
		rec[name](...args);
	}
}
