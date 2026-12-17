// Animation: changes a mobject as alpha goes from 0 to 1 (after manimlib/animation/animation.py).
//
// begin() copies the mobject's starting state, interpolate(alpha) sets the mobject for a
// moment of the animation, finish() sets the final state. With lagRatio > 0 the members of
// the mobject's family start one after another: each starts lagRatio of a member's run later.

import { Mobject } from "../mobject/mobject";
import { type RateFunc, smooth } from "../utils/rateFunctions";
import { clip } from "../utils/vec";

export interface AnimationConfig {
	runTime?: number;
	rateFunc?: RateFunc;
	lagRatio?: number;
	/** Remove the mobject from the scene when done (FadeOut, Uncreate). */
	remover?: boolean;
	/** Stop the mobject's updaters while it is being animated. */
	suspendMobjectUpdating?: boolean;
	/** alpha set by finish(); FadeOut uses 0 to leave the mobject as it was. */
	finalAlphaValue?: number;
	name?: string;
}

/** The part of a Scene an animation may touch when it ends. */
export interface SceneLike {
	add(...mobs: Mobject[]): unknown;
	remove(...mobs: Mobject[]): unknown;
	hasMobject(mob: Mobject): boolean;
}

export class Animation {
	mobject: Mobject;
	runTime: number;
	rateFunc: RateFunc;
	lagRatio: number;
	remover: boolean;
	suspendMobjectUpdating: boolean;
	finalAlphaValue: number;
	name: string;
	startingMobject!: Mobject;
	families: Mobject[][] = [];

	constructor(mobject: Mobject, config: AnimationConfig = {}) {
		this.mobject = mobject;
		this.runTime = config.runTime ?? 1;
		this.rateFunc = config.rateFunc ?? smooth;
		this.lagRatio = config.lagRatio ?? 0;
		this.remover = config.remover ?? false;
		this.suspendMobjectUpdating = config.suspendMobjectUpdating ?? true;
		this.finalAlphaValue = config.finalAlphaValue ?? 1;
		this.name = config.name ?? `${this.constructor.name}(${mobject.name})`;
	}

	/** Mobjects the scene should show while this runs (added if not there yet). */
	introducedMobjects(): Mobject[] {
		return [this.mobject];
	}

	begin(): void {
		this.startingMobject = this.createStartingMobject();
		if (this.suspendMobjectUpdating) this.mobject.suspendUpdating();
		this.families = this.getAllFamiliesZipped();
		this.interpolate(0);
	}

	finish(): void {
		this.interpolate(this.finalAlphaValue);
		if (this.suspendMobjectUpdating) this.mobject.resumeUpdating();
	}

	cleanUpFromScene(scene: SceneLike): void {
		if (this.remover) scene.remove(this.mobject);
	}

	createStartingMobject(): Mobject {
		return this.mobject.copy();
	}

	getAllMobjects(): Mobject[] {
		return [this.mobject, this.startingMobject];
	}

	/** Family members of every mobject in getAllMobjects, zipped: one row per member. */
	getAllFamiliesZipped(): Mobject[][] {
		const fams = this.getAllMobjects().map((m) => m.getFamily());
		const n = Math.min(...fams.map((f) => f.length));
		return Array.from({ length: n }, (_, i) => fams.map((f) => f[i]));
	}

	/** Set the mobject for progress alpha in [0, 1], before the rate function. */
	interpolate(alpha: number): void {
		this.interpolateMobject(clip(alpha, 0, 1));
	}

	interpolateMobject(alpha: number): void {
		const n = this.families.length;
		this.families.forEach((mobs, i) =>
			this.interpolateSubmobject(mobs, this.getSubAlpha(alpha, i, n)),
		);
	}

	/** Set one family member; `mobs` is [member, its starting copy, ...]. */
	interpolateSubmobject(_mobs: Mobject[], _alpha: number): void {}

	/** Progress of member `index` of `n`, after the lag and the rate function. */
	getSubAlpha(alpha: number, index: number, n: number): number {
		const fullLength = (n - 1) * this.lagRatio + 1;
		const value = alpha * fullLength;
		const lower = index * this.lagRatio;
		return this.rateFunc(clip(value - lower, 0, 1));
	}

	setRunTime(t: number): this {
		this.runTime = t;
		return this;
	}
}

/** Nothing moves; time passes (Scene.wait uses this). */
export class Wait extends Animation {
	constructor(runTime = 1) {
		super(new Mobject(), { runTime });
	}
	override introducedMobjects(): Mobject[] {
		return [];
	}
}
