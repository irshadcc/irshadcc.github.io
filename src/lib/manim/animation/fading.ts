// Fading and growing (after manimlib/animation/fading.py and growing.py).

import { ORIGIN } from "../constants";
import type { Mobject } from "../mobject/mobject";
import { type Vec3, copyVec, mul } from "../utils/vec";
import { Animation, type AnimationConfig, type SceneLike } from "./animation";
import { Transform, type TransformConfig } from "./transform";

export interface FadeConfig extends TransformConfig {
	/** Move by this vector while fading. */
	shift?: Vec3;
	/** Grow from (FadeIn) or shrink to (FadeOut) this scale. */
	scale?: number;
}

export class FadeIn extends Transform {
	shiftVect: Vec3;
	scaleFactor: number;

	constructor(mobject: Mobject, config: FadeConfig = {}) {
		super(mobject, null, config);
		this.shiftVect = config.shift ?? ORIGIN;
		this.scaleFactor = config.scale ?? 1;
	}

	override createTarget(): Mobject {
		return this.mobject.copy();
	}

	override createStartingMobject(): Mobject {
		const start = this.mobject.copy();
		start.setOpacity(0);
		start.scale(1 / this.scaleFactor);
		start.shift(mul(this.shiftVect, -1));
		return start;
	}
}

/** Fade out and remove; the mobject itself is left as it was, ready to be re-added. */
export class FadeOut extends Transform {
	shiftVect: Vec3;
	scaleFactor: number;

	constructor(mobject: Mobject, config: FadeConfig = {}) {
		super(mobject, null, { remover: true, finalAlphaValue: 0, ...config });
		this.shiftVect = config.shift ?? ORIGIN;
		this.scaleFactor = config.scale ?? 1;
	}

	override createTarget(): Mobject {
		const t = this.mobject.copy();
		t.setOpacity(0);
		t.shift(this.shiftVect);
		t.scale(this.scaleFactor);
		return t;
	}
}

export class FadeInFromPoint extends FadeIn {
	point: Vec3;
	constructor(mobject: Mobject, point: Vec3, config: FadeConfig = {}) {
		super(mobject, config);
		this.point = copyVec(point);
	}
	override createStartingMobject(): Mobject {
		const start = this.mobject.copy();
		start.setOpacity(0);
		start.scale(0).moveTo(this.point);
		return start;
	}
}

/**
 * Fade one mobject out while another fades in, each moving and stretching to the other's place
 * (manim's FadeTransform). Use it between mobjects that cannot morph, such as two formulas of
 * different shapes or a formula and a shape.
 */
export class FadeTransform extends Animation {
	source: Mobject;
	target: Mobject;
	private srcStart!: Mobject;
	private srcEnd!: Mobject;
	private tgtStart!: Mobject;
	private tgtEnd!: Mobject;

	constructor(source: Mobject, target: Mobject, config: AnimationConfig = {}) {
		super(source, config);
		this.source = source;
		this.target = target;
	}

	override introducedMobjects(): Mobject[] {
		return [this.source, this.target];
	}

	override begin(): void {
		this.srcStart = this.source.copy();
		this.tgtEnd = this.target.copy();
		this.srcEnd = this.source
			.copy()
			.replace(this.target, 0, true)
			.setOpacity(0);
		this.tgtStart = this.target
			.copy()
			.replace(this.source, 0, true)
			.setOpacity(0);
		this.startingMobject = this.srcStart;
		this.interpolate(0);
	}

	override interpolateMobject(alpha: number): void {
		const a = this.rateFunc(alpha);
		blend(this.source, this.srcStart, this.srcEnd, a);
		blend(this.target, this.tgtStart, this.tgtEnd, a);
	}

	override finish(): void {
		this.interpolate(1);
		this.source.become(this.srcStart);
	}

	override cleanUpFromScene(scene: SceneLike): void {
		scene.remove(this.source);
		if (!scene.hasMobject(this.target)) scene.add(this.target);
	}
}

function blend(mob: Mobject, a: Mobject, b: Mobject, alpha: number): void {
	const fm = mob.getFamily();
	const fa = a.getFamily();
	const fb = b.getFamily();
	for (let i = 0; i < Math.min(fm.length, fa.length, fb.length); i++)
		fm[i].interpolate(fa[i], fb[i], alpha);
}

// ---- Growing

export class GrowFromPoint extends Transform {
	point: Vec3;
	constructor(mobject: Mobject, point: Vec3, config: TransformConfig = {}) {
		super(mobject, null, config);
		this.point = copyVec(point);
	}
	override createTarget(): Mobject {
		return this.mobject.copy();
	}
	override createStartingMobject(): Mobject {
		return this.mobject.copy().scale(0).moveTo(this.point);
	}
}

export class GrowFromCenter extends GrowFromPoint {
	constructor(mobject: Mobject, config: TransformConfig = {}) {
		super(mobject, mobject.getCenter(), config);
	}
}

export class GrowFromEdge extends GrowFromPoint {
	constructor(mobject: Mobject, edge: Vec3, config: TransformConfig = {}) {
		super(mobject, mobject.getCriticalPoint(edge), config);
	}
}

/** Grow an arrow (or line) out of its start. */
export class GrowArrow extends GrowFromPoint {
	constructor(arrow: Mobject, config: TransformConfig = {}) {
		super(arrow, arrow.getStart(), config);
	}
}

export class SpinInFromNothing extends GrowFromCenter {
	constructor(mobject: Mobject, config: TransformConfig = {}) {
		super(mobject, { pathArcAngle: Math.PI, ...config });
	}
}
