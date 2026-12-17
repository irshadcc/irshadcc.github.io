// Moving, rotating, and animations driven by a function (after manimlib/animation/
// movement.py, rotation.py, update.py and numbers.py).

import { OUT } from "../constants";
import type { Mobject } from "../mobject/mobject";
import type { DecimalNumber } from "../mobject/tex";
import type { VMobject } from "../mobject/vmobject";
import { linear } from "../utils/rateFunctions";
import { type Vec3, copyVec, lerp } from "../utils/vec";
import { Animation, type AnimationConfig } from "./animation";

/** Move the mobject's centre along a path. */
export class MoveAlongPath extends Animation {
	path: VMobject;
	constructor(mobject: Mobject, path: VMobject, config: AnimationConfig = {}) {
		super(mobject, config);
		this.path = path;
	}
	override interpolateMobject(alpha: number): void {
		this.mobject.moveTo(this.path.pointFromProportion(this.rateFunc(alpha)));
	}
}

/** Rotate by `angle` about `aboutPoint` (default: the centre at the start). */
export class Rotate extends Animation {
	angle: number;
	axis: Vec3;
	aboutPoint?: Vec3;
	constructor(
		mobject: Mobject,
		angle = Math.PI,
		config: AnimationConfig & { axis?: Vec3; aboutPoint?: Vec3 } = {},
	) {
		super(mobject, config);
		this.angle = angle;
		this.axis = config.axis ?? OUT;
		this.aboutPoint = config.aboutPoint;
	}
	override interpolateMobject(alpha: number): void {
		const fam = this.mobject.getFamily();
		const start = this.startingMobject.getFamily();
		for (let i = 0; i < Math.min(fam.length, start.length); i++)
			fam[i].points = start[i].points.map(copyVec);
		this.mobject.rotate(this.rateFunc(alpha) * this.angle, {
			axis: this.axis,
			aboutPoint: this.aboutPoint ?? this.startingMobject.getCenter(),
		});
	}
}

/** Rotate at constant speed (linear rate). */
export class Rotating extends Rotate {
	constructor(
		mobject: Mobject,
		angle = 2 * Math.PI,
		config: AnimationConfig & { axis?: Vec3; aboutPoint?: Vec3 } = {},
	) {
		super(mobject, angle, { rateFunc: linear, runTime: 5, ...config });
	}
}

/** Call `fn(mobject)` every frame for the run time. */
export class UpdateFromFunc extends Animation {
	fn: (m: Mobject) => void;
	constructor(
		mobject: Mobject,
		fn: (m: Mobject) => void,
		config: AnimationConfig = {},
	) {
		super(mobject, { suspendMobjectUpdating: false, ...config });
		this.fn = fn;
	}
	override interpolateMobject(): void {
		this.fn(this.mobject);
	}
}

/** Call `fn(mobject, alpha)` every frame, alpha after the rate function. */
export class UpdateFromAlphaFunc extends Animation {
	fn: (m: Mobject, alpha: number) => void;
	constructor(
		mobject: Mobject,
		fn: (m: Mobject, alpha: number) => void,
		config: AnimationConfig = {},
	) {
		super(mobject, { suspendMobjectUpdating: false, ...config });
		this.fn = fn;
	}
	override interpolateMobject(alpha: number): void {
		this.fn(this.mobject, this.rateFunc(alpha));
	}
}

/** Count a DecimalNumber to a new value. */
export class ChangeDecimalToValue extends Animation {
	targetValue: number;
	startValue = 0;
	declare mobject: DecimalNumber;
	constructor(
		decimal: DecimalNumber,
		targetValue: number,
		config: AnimationConfig = {},
	) {
		super(decimal, config);
		this.targetValue = targetValue;
	}
	override begin(): void {
		this.startValue = this.mobject.getValue();
		super.begin();
	}
	override interpolateMobject(alpha: number): void {
		this.mobject.setValue(
			lerp(this.startValue, this.targetValue, this.rateFunc(alpha)),
		);
	}
}
