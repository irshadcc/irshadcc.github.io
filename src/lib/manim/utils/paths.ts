// Path functions say how points travel during a Transform (manimlib/utils/paths.py).

import { type Vec3, add, lerpVec, mul, rotateVector, sub } from "./vec";

export type PathFunc = (start: Vec3, end: Vec3, alpha: number) => Vec3;

export const straightPath: PathFunc = (a, b, t) => lerpVec(a, b, t);

/**
 * Points travel along circular arcs that turn by `arcAngle` about `axis`; at angle 0 this
 * is a straight path.
 */
export function pathAlongArc(
	arcAngle: number,
	axis: Vec3 = [0, 0, 1],
): PathFunc {
	if (Math.abs(arcAngle) < 1e-6) return straightPath;
	return (a, b, t) => {
		const v = sub(b, a);
		// Centre of the arc through a and b that subtends arcAngle.
		const mid = lerpVec(a, b, 0.5);
		const perp = rotateVector(v, Math.PI / 2, axis);
		const center = add(mid, mul(perp, 1 / (2 * Math.tan(arcAngle / 2))));
		return add(center, rotateVector(sub(a, center), t * arcAngle, axis));
	};
}

export const clockwisePath = (): PathFunc => pathAlongArc(-Math.PI);
export const counterclockwisePath = (): PathFunc => pathAlongArc(Math.PI);
