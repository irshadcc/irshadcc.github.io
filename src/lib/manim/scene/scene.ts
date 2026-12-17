// Scene: runs a `construct` function that adds mobjects and plays animations
// (after manimlib/scene/scene.py).
//
// In manim, construct() runs once and every frame is rendered as it goes. Here a page must be
// able to jump to any moment, so construct() is a plain function that is re-run: to show time
// t, runScene builds a fresh scene and runs construct; every play() or wait() that ends before
// t finishes instantly, and the one that contains t is set to its alpha at t and construct is
// stopped there. This is how manim itself skips ahead (`-n`), so code between plays (adding,
// moving or creating mobjects) happens in order. construct() must therefore be deterministic:
// use scene.random() rather than Math.random().
//
//   const construct = (scene: Scene) => {
//     const c = new Circle();
//     scene.play(new ShowCreation(c));
//     scene.play(c.animate.shift(RIGHT), { label: "Move it" });
//     scene.wait();
//   };

import { Animation, type SceneLike, Wait } from "../animation/animation";
import { type Playable, toAnimation } from "../animation/transform";
export type { Playable };
import { FRAME_HEIGHT } from "../constants";
import {
	type AnimateBuilder,
	type Mobject,
	frame,
	isAnimateBuilder,
} from "../mobject/mobject";
import type { RateFunc } from "../utils/rateFunctions";

export interface PlayConfig {
	runTime?: number;
	rateFunc?: RateFunc;
	lagRatio?: number;
	/** Caption shown by the player while this step runs and after it. */
	label?: string;
}

export interface Segment {
	start: number;
	end: number;
	kind: "play" | "wait";
	label?: string;
}

export interface SceneConfig {
	/** Width over height of the frame. */
	aspect?: number;
	frameHeight?: number;
	seed?: number;
}

/** Thrown to stop construct() once the requested time is reached. */
class StopConstruct extends Error {}

export class Scene implements SceneLike {
	mobjects: Mobject[] = [];
	time = 0;
	segments: Segment[] = [];
	/** Time to stop at; null runs construct to the end. */
	targetTime: number | null = null;
	frameWidth: number;
	frameHeight: number;
	private rngState: number;

	constructor(config: SceneConfig = {}) {
		this.frameHeight = config.frameHeight ?? FRAME_HEIGHT;
		this.frameWidth = this.frameHeight * (config.aspect ?? 16 / 9);
		this.rngState = (config.seed ?? 1) >>> 0;
	}

	/** Seeded random number in [0, 1) (mulberry32), the same on every run. */
	random(): number {
		this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
		let t = this.rngState;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	}

	// ---- Mobjects

	add(...mobs: Mobject[]): this {
		for (const m of mobs) {
			this.mobjects = this.mobjects.filter((x) => x !== m);
			this.mobjects.push(m);
		}
		return this;
	}

	remove(...mobs: Mobject[]): this {
		this.mobjects = this.mobjects.filter((x) => !mobs.includes(x));
		// Also take them out of groups that were added whole.
		for (const top of this.mobjects)
			for (const m of top.getFamily())
				m.submobjects = m.submobjects.filter((s) => !mobs.includes(s));
		return this;
	}

	bringToFront(...mobs: Mobject[]): this {
		return this.add(...mobs);
	}

	bringToBack(...mobs: Mobject[]): this {
		this.mobjects = [
			...mobs,
			...this.mobjects.filter((x) => !mobs.includes(x)),
		];
		return this;
	}

	clear(): this {
		this.mobjects = [];
		return this;
	}

	hasMobject(mob: Mobject): boolean {
		return this.mobjects.some((top) => top.getFamily().includes(mob));
	}

	getMobjectFamilyMembers(): Mobject[] {
		return this.mobjects.flatMap((m) => m.getFamily());
	}

	updateMobjects(dt: number): void {
		for (const m of this.mobjects) m.update(dt);
	}

	// ---- Time

	/**
	 * Play animations together. A trailing plain object sets runTime / rateFunc / lagRatio for
	 * all of them and an optional label for the player's caption.
	 */
	play(...args: (Playable | PlayConfig)[]): void {
		let config: PlayConfig = {};
		const last = args[args.length - 1];
		if (last && !(last instanceof Animation) && !isAnimateBuilder(last)) {
			config = last as PlayConfig;
			args = args.slice(0, -1);
		}
		const anims = (args as Playable[]).map((a) => toAnimation(a));
		if (anims.length === 0) return;
		for (const a of anims) {
			if (config.runTime !== undefined) a.runTime = config.runTime;
			if (config.rateFunc) a.rateFunc = config.rateFunc;
			if (config.lagRatio !== undefined) a.lagRatio = config.lagRatio;
		}
		const runTime = Math.max(...anims.map((a) => a.runTime));
		this.runSegment(anims, runTime, "play", config.label);
	}

	wait(duration = 1, config: { label?: string } = {}): void {
		this.runSegment([new Wait(duration)], duration, "wait", config.label);
	}

	private runSegment(
		anims: Animation[],
		runTime: number,
		kind: Segment["kind"],
		label?: string,
	): void {
		const start = this.time;
		const end = start + runTime;
		this.segments.push({ start, end, kind, label });
		for (const a of anims) {
			for (const m of a.introducedMobjects())
				if (!this.hasMobject(m)) this.add(m);
			a.begin();
		}
		const target = this.targetTime;
		if (target !== null && end > target + 1e-9) {
			const t = Math.max(0, target - start);
			for (const a of anims) a.interpolate(a.runTime > 0 ? t / a.runTime : 1);
			this.updateMobjects(t);
			this.time = target;
			throw new StopConstruct();
		}
		for (const a of anims) {
			a.finish();
			a.cleanUpFromScene(this);
		}
		this.updateMobjects(runTime);
		this.time = end;
	}
}

export type Construct = (scene: Scene) => void;

/** Run construct up to time t (or to the end when t is null) and return the scene there. */
export function runScene(
	construct: Construct,
	t: number | null,
	config: SceneConfig = {},
): Scene {
	const scene = new Scene(config);
	scene.targetTime = t;
	frame.width = scene.frameWidth;
	frame.height = scene.frameHeight;
	try {
		construct(scene);
	} catch (e) {
		if (!(e instanceof StopConstruct)) throw e;
	}
	return scene;
}

/** Total length and steps of a construct function. */
export function probeScene(
	construct: Construct,
	config: SceneConfig = {},
): { duration: number; segments: Segment[] } {
	const scene = runScene(construct, null, config);
	return { duration: scene.time, segments: scene.segments };
}
