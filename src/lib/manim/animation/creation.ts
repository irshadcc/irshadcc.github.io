// Drawing mobjects onto the screen (after manimlib/animation/creation.py).

import type { Mobject } from "../mobject/mobject";
import { HtmlMobject } from "../mobject/tex";
import { VMobject } from "../mobject/vmobject";
import { integerInterpolate } from "../utils/bezier";
import type { Color } from "../utils/color";
import { doubleSmooth, linear, smooth } from "../utils/rateFunctions";
import { Animation, type AnimationConfig } from "./animation";

/** Trace the mobject's path from its start; members are drawn one after another. */
export class ShowCreation extends Animation {
	constructor(mobject: Mobject, config: AnimationConfig = {}) {
		super(mobject, { lagRatio: 1, ...config });
	}

	getBounds(alpha: number): [number, number] {
		return [0, alpha];
	}

	override interpolateSubmobject(mobs: Mobject[], alpha: number): void {
		const [sub, start] = mobs;
		const [a, b] = this.getBounds(alpha);
		sub.pointwiseBecomePartial(start, a, b);
	}
}

/** manim community's name for ShowCreation. */
export const Create = ShowCreation;

/** ShowCreation in reverse; removes the mobject at the end. */
export class Uncreate extends ShowCreation {
	constructor(mobject: Mobject, config: AnimationConfig = {}) {
		super(mobject, {
			rateFunc: (t) => smooth(1 - t),
			remover: true,
			...config,
		});
	}
	override finish(): void {
		super.finish();
		// Leave the mobject whole (it is removed from the scene anyway).
		this.mobject.become(this.startingMobject);
	}
}

/** Draw the outline, then fade the fill (and real stroke) in. */
export class DrawBorderThenFill extends Animation {
	outline!: Mobject;
	strokeWidth: number;
	strokeColor?: Color;

	constructor(
		mobject: Mobject,
		config: AnimationConfig & {
			strokeWidth?: number;
			strokeColor?: Color;
		} = {},
	) {
		super(mobject, { runTime: 2, rateFunc: doubleSmooth, ...config });
		this.strokeWidth = config.strokeWidth ?? 2;
		this.strokeColor = config.strokeColor;
	}

	override begin(): void {
		this.outline = this.getOutline();
		super.begin();
	}

	getOutline(): Mobject {
		const outline = this.mobject.copy();
		for (const m of outline.getFamily())
			if (m instanceof VMobject) {
				m.setFill(undefined, 0, false);
				m.setStroke(
					this.strokeColor ?? m.getColor(),
					this.strokeWidth,
					1,
					false,
				);
			}
		return outline;
	}

	override getAllMobjects(): Mobject[] {
		return [this.mobject, this.startingMobject, this.outline];
	}

	override interpolateSubmobject(mobs: Mobject[], alpha: number): void {
		const [sub, start, outline] = mobs;
		if (sub instanceof HtmlMobject) {
			// Formulas have no outline: reveal left to right over the first half, as text is written.
			sub.pointwiseBecomePartial(start, 0, Math.min(1, 2 * alpha));
			return;
		}
		const [index, subAlpha] = integerInterpolate(0, 2, alpha);
		if (index === 0) {
			sub.pointwiseBecomePartial(outline, 0, subAlpha);
			if (sub instanceof VMobject && outline instanceof VMobject)
				sub.setStyle(outline.getStyle(), false);
		} else sub.interpolate(outline, start, subAlpha);
	}
}

/** Write text or draw a shape: DrawBorderThenFill with a lag over the family. */
export class Write extends DrawBorderThenFill {
	constructor(
		mobject: Mobject,
		config: AnimationConfig & {
			strokeWidth?: number;
			strokeColor?: Color;
		} = {},
	) {
		const n = mobject.familyMembersWithPoints().length;
		super(mobject, {
			rateFunc: linear,
			runTime: config.runTime ?? (n < 15 ? 1 : 2),
			lagRatio: config.lagRatio ?? Math.min(4 / (n + 1), 0.2),
			...config,
		});
	}
}

/** Show the submobjects one more at a time. */
export class ShowIncreasingSubsets extends Animation {
	all: Mobject[];
	constructor(group: Mobject, config: AnimationConfig = {}) {
		super(group, { rateFunc: linear, ...config });
		this.all = [...group.submobjects];
	}
	override interpolateMobject(alpha: number): void {
		const k = Math.floor(this.rateFunc(alpha) * this.all.length + 1e-9);
		this.mobject.submobjects = this.all.slice(0, k);
	}
}

/** Show the submobjects one at a time. */
export class ShowSubmobjectsOneByOne extends ShowIncreasingSubsets {
	override interpolateMobject(alpha: number): void {
		const k = Math.min(
			this.all.length - 1,
			Math.floor(this.rateFunc(alpha) * this.all.length),
		);
		this.mobject.submobjects = k >= 0 ? [this.all[k]] : [];
	}
}
