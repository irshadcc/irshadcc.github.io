// 3-vectors as plain [x, y, z] tuples, with the few operations numpy gave manim for free
// (manimlib/utils/space_ops.py).

export type Vec3 = [number, number, number];

export const vec = (x = 0, y = 0, z = 0): Vec3 => [x, y, z];
export const add = (a: Vec3, b: Vec3): Vec3 => [
	a[0] + b[0],
	a[1] + b[1],
	a[2] + b[2],
];
export const sub = (a: Vec3, b: Vec3): Vec3 => [
	a[0] - b[0],
	a[1] - b[1],
	a[2] - b[2],
];
export const mul = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const neg = (a: Vec3): Vec3 => [-a[0], -a[1], -a[2]];
export const dot = (a: Vec3, b: Vec3): number =>
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
	a[1] * b[2] - a[2] * b[1],
	a[2] * b[0] - a[0] * b[2],
	a[0] * b[1] - a[1] * b[0],
];
export const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => {
	const n = norm(a);
	return n === 0 ? [0, 0, 0] : mul(a, 1 / n);
};
export const lerp = (a: number, b: number, t: number): number =>
	a + (b - a) * t;
export const lerpVec = (a: Vec3, b: Vec3, t: number): Vec3 => [
	a[0] + (b[0] - a[0]) * t,
	a[1] + (b[1] - a[1]) * t,
	a[2] + (b[2] - a[2]) * t,
];
export const copyVec = (a: Vec3): Vec3 => [a[0], a[1], a[2]];
export const vecEq = (a: Vec3, b: Vec3, tol = 1e-6): boolean =>
	Math.abs(a[0] - b[0]) < tol &&
	Math.abs(a[1] - b[1]) < tol &&
	Math.abs(a[2] - b[2]) < tol;
export const clip = (x: number, lo: number, hi: number): number =>
	Math.min(hi, Math.max(lo, x));

/** Angle of the vector in the xy-plane, as atan2(y, x). */
export const angleOfVector = (a: Vec3): number => Math.atan2(a[1], a[0]);

/** Rotate `p` by `angle` about `axis` through the origin (Rodrigues' formula). */
export function rotateVector(
	p: Vec3,
	angle: number,
	axis: Vec3 = [0, 0, 1],
): Vec3 {
	const k = normalize(axis);
	const c = Math.cos(angle);
	const s = Math.sin(angle);
	const kxp = cross(k, p);
	const kdp = dot(k, p);
	return [
		p[0] * c + kxp[0] * s + k[0] * kdp * (1 - c),
		p[1] * c + kxp[1] * s + k[1] * kdp * (1 - c),
		p[2] * c + kxp[2] * s + k[2] * kdp * (1 - c),
	];
}

/** Evenly spaced numbers from `start` (inclusive) to `stop` (exclusive), like np.arange. */
export function arange(start: number, stop: number, step = 1): number[] {
	const out: number[] = [];
	const n = Math.ceil((stop - start) / step - 1e-9);
	for (let i = 0; i < n; i++) out.push(start + i * step);
	return out;
}

/** `n` evenly spaced numbers from `a` to `b` inclusive, like np.linspace. */
export function linspace(a: number, b: number, n: number): number[] {
	if (n === 1) return [a];
	return Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
}
