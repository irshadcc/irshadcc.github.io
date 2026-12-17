// ValueTracker and always_redraw (after manimlib/mobject/value_tracker.py and
// mobject_update_utils.py).

import type { Vec3 } from "../utils/vec";
import { Mobject } from "./mobject";

/**
 * Holds a number that animations can change: `scene.play(t.animate.setValue(3))`. The value is
 * stored as the x-coordinate of its single point, so it interpolates like any mobject.
 */
export class ValueTracker extends Mobject {
	constructor(value = 0) {
		super();
		this.points = [[value, 0, 0]];
		this.opacity = 0;
	}

	getValue(): number {
		return this.points[0][0];
	}

	setValue(value: number): this {
		this.points = [[value, 0, 0]];
		return this;
	}

	incrementValue(d: number): this {
		return this.setValue(this.getValue() + d);
	}

	// A tracker is never drawn and has no size; keep layout from moving it.
	override getBoundingBox(): [Vec3, Vec3, Vec3] {
		return [
			[0, 0, 0],
			[0, 0, 0],
			[0, 0, 0],
		];
	}
	override shift(): this {
		return this;
	}
	override scale(): this {
		return this;
	}
}

/** A mobject rebuilt by `fn` on every frame, e.g. a dot that follows a tracker. */
export function alwaysRedraw<T extends Mobject>(fn: () => T): T {
	const mob = fn();
	mob.addUpdater((m) => {
		m.become(fn());
	});
	return mob;
}

/** Keep calling `method(...args())` on the mobject each frame (manim's always / f_always). */
export function always<T extends Mobject>(mob: T, fn: (m: T) => void): T {
	mob.addUpdater((m) => fn(m));
	return mob;
}
