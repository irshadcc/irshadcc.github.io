// Transform and its relatives (after manimlib/animation/transform.py).
//
// begin() makes the target, aligns the mobject's family and points with it, and from then on
// every frame is a blend of the starting copy and the target.

import {
	type AnimateBuilder,
	type AnimateConfig,
	type Mobject,
	applyCalls,
	isAnimateBuilder,
} from "../mobject/mobject";
import type { Color } from "../utils/color";
import { type PathFunc, pathAlongArc, straightPath } from "../utils/paths";
import type { Vec3 } from "../utils/vec";
import { Animation, type AnimationConfig, type SceneLike } from "./animation";

export interface TransformConfig extends AnimationConfig {
	/** Points travel along arcs turning by this angle instead of straight lines. */
	pathArcAngle?: number;
	pathFunc?: PathFunc;
	/** When done, swap the mobject for the target in the scene (ReplacementTransform). */
	replaceMobjectWithTargetInScene?: boolean;
}

export class Transform extends Animation {
	targetMobject?: Mobject | null;
	targetCopy!: Mobject;
	pathFunc: PathFunc;
	replace: boolean;

	constructor(
		mobject: Mobject,
		target: Mobject | null = null,
		config: TransformConfig = {},
	) {
		super(mobject, config);
		this.targetMobject = target;
		this.replace = config.replaceMobjectWithTargetInScene ?? false;
		this.pathFunc =
			config.pathFunc ??
			(config.pathArcAngle ? pathAlongArc(config.pathArcAngle) : straightPath);
	}

	/** The state to end in; subclasses build it here, when the animation begins. */
	createTarget(): Mobject {
		if (!this.targetMobject) throw new Error(`${this.name}: no target mobject`);
		return this.targetMobject;
	}

	override begin(): void {
		this.targetMobject = this.createTarget();
		this.targetCopy = this.targetMobject.copy();
		this.mobject.alignData(this.targetCopy);
		super.begin();
	}

	override getAllMobjects(): Mobject[] {
		return [this.mobject, this.startingMobject, this.targetCopy];
	}

	override interpolateSubmobject(mobs: Mobject[], alpha: number): void {
		const [sub, start, target] = mobs;
		sub.interpolate(start, target, alpha, this.pathFunc);
	}

	override cleanUpFromScene(scene: SceneLike): void {
		super.cleanUpFromScene(scene);
		if (this.replace && this.targetMobject) {
			scene.remove(this.mobject);
			scene.add(this.targetMobject);
		}
	}
}

/** Transform, then put the target in the scene in place of the mobject. */
export class ReplacementTransform extends Transform {
	constructor(mobject: Mobject, target: Mobject, config: TransformConfig = {}) {
		super(mobject, target, {
			...config,
			replaceMobjectWithTargetInScene: true,
		});
	}
}

/** Transform a copy of the mobject into the target, leaving the original in place. */
export class TransformFromCopy extends Transform {
	constructor(mobject: Mobject, target: Mobject, config: TransformConfig = {}) {
		super(mobject.copy(), target, {
			...config,
			replaceMobjectWithTargetInScene: true,
		});
	}
}

/** Transform into `mobject.target`, made earlier with generateTarget(). */
export class MoveToTarget extends Transform {
	override createTarget(): Mobject {
		if (!this.mobject.target)
			throw new Error("MoveToTarget: call generateTarget() first");
		return this.mobject.target;
	}
}

/** What `mob.animate.method(...)` turns into: the calls run on a copy when the animation begins. */
export class MethodAnimation extends Transform {
	calls: [string, unknown[]][];

	constructor(
		mobject: Mobject,
		calls: [string, unknown[]][],
		config: TransformConfig & AnimateConfig = {},
	) {
		super(mobject, null, config);
		this.calls = calls;
	}

	override createTarget(): Mobject {
		const t = this.mobject.copy();
		applyCalls(t, this.calls);
		return t;
	}
}

/** Transform into `fn(copy of mobject)`. */
export class ApplyFunction extends Transform {
	fn: (m: Mobject) => Mobject;

	constructor(
		fn: (m: Mobject) => Mobject,
		mobject: Mobject,
		config: TransformConfig = {},
	) {
		super(mobject, null, config);
		this.fn = fn;
	}

	override createTarget(): Mobject {
		return this.fn(this.mobject.copy());
	}
}

/** Move every point by `fn`. */
export class ApplyPointwiseFunction extends Transform {
	fn: (p: Vec3) => Vec3;

	constructor(
		fn: (p: Vec3) => Vec3,
		mobject: Mobject,
		config: TransformConfig = {},
	) {
		super(mobject, null, { runTime: 3, ...config });
		this.fn = fn;
	}

	override createTarget(): Mobject {
		return this.mobject.copy().applyFunction(this.fn);
	}
}

/** Return to the state stored by saveState(). */
export class Restore extends Transform {
	override createTarget(): Mobject {
		if (!this.mobject.savedState)
			throw new Error("Restore: call saveState() first");
		return this.mobject.savedState;
	}
}

export class FadeToColor extends Transform {
	color: Color;
	constructor(mobject: Mobject, color: Color, config: TransformConfig = {}) {
		super(mobject, null, config);
		this.color = color;
	}
	override createTarget(): Mobject {
		return this.mobject.copy().setColor(this.color);
	}
}

export class ScaleInPlace extends Transform {
	factor: number;
	constructor(mobject: Mobject, factor: number, config: TransformConfig = {}) {
		super(mobject, null, config);
		this.factor = factor;
	}
	override createTarget(): Mobject {
		return this.mobject.copy().scale(this.factor);
	}
}

export class ShrinkToCenter extends ScaleInPlace {
	constructor(mobject: Mobject, config: TransformConfig = {}) {
		super(mobject, 0, config);
	}
}

/** Swap the positions of mobjects along arcs, each to the next one's place. */
export class CyclicReplace extends Transform {
	mobs: Mobject[];
	constructor(mobs: Mobject[], group: Mobject, config: TransformConfig = {}) {
		super(group, null, { pathArcAngle: Math.PI / 2, ...config });
		this.mobs = mobs;
	}
	override createTarget(): Mobject {
		const t = this.mobject.copy();
		const fam = t.submobjects;
		const centers = this.mobs.map((m) => m.getCenter());
		fam.forEach((m, i) => m.moveTo(centers[(i + 1) % centers.length]));
		return t;
	}
}

/** An animation, or a `mob.animate...` builder that becomes one. */
export type Playable = Animation | AnimateBuilder<Mobject>;

/** Turn a `.animate` builder into its animation; pass animations through. */
export function toAnimation(x: Playable): Animation {
	if (x instanceof Animation) return x;
	if (isAnimateBuilder(x)) {
		const { mobject, calls, config } = x.__animate;
		return new MethodAnimation(mobject, calls, config);
	}
	throw new Error("expected an Animation or mob.animate...");
}
