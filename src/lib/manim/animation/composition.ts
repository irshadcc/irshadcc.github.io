// Several animations played together or in sequence (after manimlib/animation/composition.py).
//
// Each animation gets a start and end time inside the group: the next one starts lagRatio of
// the way through the previous one (0 = all together, 1 = one after another). An animation
// that touches a mobject an earlier member also touches begins only when its turn comes, so
// `Succession(a.animate.shift(UP), a.animate.shift(RIGHT))` chains instead of fighting.

import { Group, type Mobject } from "../mobject/mobject";
import { type RateFunc, linear } from "../utils/rateFunctions";
import { clip, lerp } from "../utils/vec";
import { Animation, type AnimationConfig, type SceneLike } from "./animation";
import { type Playable, toAnimation } from "./transform";

export interface GroupConfig extends AnimationConfig {
	lagRatio?: number;
	rateFunc?: RateFunc;
}

interface Timed {
	anim: Animation;
	start: number;
	end: number;
	begun: boolean;
	finished: boolean;
	lazy: boolean;
}

export class AnimationGroup extends Animation {
	animations: Animation[];
	timed: Timed[] = [];
	maxEnd = 0;
	private explicitRunTime?: number;

	constructor(playables: Playable[], config: GroupConfig = {}) {
		const animations = playables.map(toAnimation);
		super(new Group(...animations.map((a) => a.mobject)), {
			rateFunc: linear,
			lagRatio: 0,
			...config,
		});
		this.animations = animations;
		this.explicitRunTime = config.runTime;
		this.buildTimings();
	}

	private buildTimings(): void {
		let t = 0;
		const seen = new Set<Mobject>();
		this.timed = this.animations.map((anim) => {
			const start = t;
			const end = start + anim.runTime;
			t = lerp(start, end, this.lagRatio);
			const fam = anim.mobject.getFamily();
			const lazy = start > 0 && fam.some((m) => seen.has(m));
			for (const m of fam) seen.add(m);
			return { anim, start, end, begun: false, finished: false, lazy };
		});
		this.maxEnd = Math.max(0, ...this.timed.map((x) => x.end));
		this.runTime = this.explicitRunTime ?? this.maxEnd;
	}

	override introducedMobjects(): Mobject[] {
		return this.animations.flatMap((a) => a.introducedMobjects());
	}

	override begin(): void {
		for (const x of this.timed) {
			x.begun = false;
			x.finished = false;
			if (!x.lazy) {
				x.anim.begin();
				x.begun = true;
			}
		}
	}

	override finish(): void {
		this.interpolate(1);
		for (const x of this.timed) {
			if (!x.begun) {
				x.anim.begin();
				x.begun = true;
			}
			if (!x.finished) {
				x.anim.finish();
				x.finished = true;
			}
		}
	}

	override cleanUpFromScene(scene: SceneLike): void {
		for (const x of this.timed) x.anim.cleanUpFromScene(scene);
	}

	override interpolate(alpha: number): void {
		const time = this.rateFunc(clip(alpha, 0, 1)) * this.maxEnd;
		for (const x of this.timed) {
			if (time < x.start && !x.begun) continue;
			if (!x.begun) {
				x.anim.begin();
				x.begun = true;
			}
			const sub =
				x.end === x.start
					? 1
					: clip((time - x.start) / (x.end - x.start), 0, 1);
			if (sub >= 1 && !x.finished) {
				x.anim.finish();
				x.finished = true;
			} else if (!x.finished) x.anim.interpolate(sub);
		}
	}
}

/** One animation after another. */
export class Succession extends AnimationGroup {
	constructor(animations: Playable[], config: GroupConfig = {}) {
		super(animations, { lagRatio: 1, ...config });
	}
}

/** Animations that start one after another, overlapping (lagRatio 0.05 by default). */
export class LaggedStart extends AnimationGroup {
	constructor(animations: Playable[], config: GroupConfig = {}) {
		super(animations, { lagRatio: 0.05, ...config });
	}
}

/** LaggedStart of one animation per submobject: `LaggedStartMap((m) => new FadeIn(m), group)`. */
export class LaggedStartMap extends LaggedStart {
	constructor(
		make: (m: Mobject) => Playable,
		group: Mobject,
		config: GroupConfig = {},
	) {
		super(
			group.submobjects.map((m) => make(m)),
			config,
		);
	}
}
