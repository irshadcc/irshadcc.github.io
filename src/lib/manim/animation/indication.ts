// Drawing attention to a mobject (after manimlib/animation/indication.py).

import { YELLOW } from "../constants";
import { Line } from "../mobject/geometry";
import type { Mobject } from "../mobject/mobject";
import { VGroup } from "../mobject/vmobject";
import type { Color } from "../utils/color";
import { linear, thereAndBack } from "../utils/rateFunctions";
import { type Vec3, add, clip, copyVec, mul } from "../utils/vec";
import type { AnimationConfig } from "./animation";
import { ShowCreation } from "./creation";
import { Transform, type TransformConfig } from "./transform";

/** Grow and turn yellow, then go back. */
export class Indicate extends Transform {
	scaleFactor: number;
	color: Color;
	constructor(
		mobject: Mobject,
		config: TransformConfig & { scaleFactor?: number; color?: Color } = {},
	) {
		super(mobject, null, { rateFunc: thereAndBack, ...config });
		this.scaleFactor = config.scaleFactor ?? 1.2;
		this.color = config.color ?? YELLOW;
	}
	override createTarget(): Mobject {
		return this.mobject.copy().scale(this.scaleFactor).setColor(this.color);
	}
}

/** A short piece of the path runs along it, like a spark. Removes the mobject when done. */
export class ShowPassingFlash extends ShowCreation {
	timeWidth: number;
	constructor(
		mobject: Mobject,
		config: AnimationConfig & { timeWidth?: number } = {},
	) {
		super(mobject, { remover: true, lagRatio: 0, ...config });
		this.timeWidth = config.timeWidth ?? 0.1;
	}
	override getBounds(alpha: number): [number, number] {
		const upper = alpha * (1 + this.timeWidth);
		const lower = upper - this.timeWidth;
		return [clip(lower, 0, 1), clip(upper, 0, 1)];
	}
	override finish(): void {
		super.finish();
		this.mobject.become(this.startingMobject);
	}
}

/** Lines flash outward from a point. */
export class Flash extends ShowPassingFlash {
	constructor(
		point: Vec3 | Mobject,
		config: AnimationConfig & {
			color?: Color;
			lineLength?: number;
			numLines?: number;
			flashRadius?: number;
			lineStrokeWidth?: number;
			timeWidth?: number;
		} = {},
	) {
		const p = Array.isArray(point) ? copyVec(point) : point.getCenter();
		const n = config.numLines ?? 12;
		const r = config.flashRadius ?? 0.3;
		const len = config.lineLength ?? 0.2;
		const lines = new VGroup();
		for (let i = 0; i < n; i++) {
			const a = (2 * Math.PI * i) / n;
			const d: Vec3 = [Math.cos(a), Math.sin(a), 0];
			lines.add(
				new Line(add(p, mul(d, r)), add(p, mul(d, r + len)), {
					color: config.color ?? YELLOW,
					strokeWidth: config.lineStrokeWidth ?? 3,
				}),
			);
		}
		super(lines, {
			runTime: 1,
			rateFunc: linear,
			timeWidth: config.timeWidth ?? 1,
			...config,
		});
	}
}

/** Shake side to side and back (manim's WiggleOutThenIn, simplified). */
export class Wiggle extends Transform {
	constructor(
		mobject: Mobject,
		config: TransformConfig & {
			scaleValue?: number;
			rotationAngle?: number;
			nWiggles?: number;
		} = {},
	) {
		const n = config.nWiggles ?? 6;
		const angle = config.rotationAngle ?? 0.02 * Math.PI * 2;
		const sv = config.scaleValue ?? 1.1;
		super(mobject, null, config);
		this.wig = { n, angle, sv };
	}
	wig: { n: number; angle: number; sv: number };
	override createTarget(): Mobject {
		return this.mobject.copy();
	}
	override interpolateMobject(alpha: number): void {
		const fam = this.mobject.getFamily();
		const start = this.startingMobject.getFamily();
		for (let i = 0; i < Math.min(fam.length, start.length); i++)
			fam[i].points = start[i].points.map(copyVec);
		const a = this.rateFunc(alpha);
		const s = 1 + (this.wig.sv - 1) * thereAndBack(alpha);
		this.mobject.scale(s);
		this.mobject.rotate(
			Math.sin(this.wig.n * Math.PI * a) * this.wig.angle * thereAndBack(alpha),
		);
	}
}
