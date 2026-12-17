// Small vector and 4×4 matrix helpers for the 3D chart. Matrices are column-major
// Float32Arrays, as WebGL expects them.

export type Vec3 = [number, number, number];
export type Mat4 = Float32Array;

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
export const scale = (a: Vec3, s: number): Vec3 => [
	a[0] * s,
	a[1] * s,
	a[2] * s,
];
export const dot = (a: Vec3, b: Vec3): number =>
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
	a[1] * b[2] - a[2] * b[1],
	a[2] * b[0] - a[0] * b[2],
	a[0] * b[1] - a[1] * b[0],
];
export const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => {
	const l = length(a) || 1;
	return [a[0] / l, a[1] / l, a[2] / l];
};
export const lerp = (a: number, b: number, t: number): number =>
	a + (b - a) * t;
export const clamp = (v: number, lo: number, hi: number): number =>
	Math.min(hi, Math.max(lo, v));

/** Perspective projection; fovy in radians. */
export function perspective(
	fovy: number,
	aspect: number,
	near: number,
	far: number,
): Mat4 {
	const f = 1 / Math.tan(fovy / 2);
	const nf = 1 / (near - far);
	const m = new Float32Array(16);
	m[0] = f / aspect;
	m[5] = f;
	m[10] = (far + near) * nf;
	m[11] = -1;
	m[14] = 2 * far * near * nf;
	return m;
}

/** View matrix of a camera at `eye` looking at `target`. */
export function lookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
	const z = normalize(sub(eye, target));
	const x = normalize(cross(up, z));
	const y = cross(z, x);
	const m = new Float32Array(16);
	m[0] = x[0];
	m[4] = x[1];
	m[8] = x[2];
	m[1] = y[0];
	m[5] = y[1];
	m[9] = y[2];
	m[2] = z[0];
	m[6] = z[1];
	m[10] = z[2];
	m[12] = -dot(x, eye);
	m[13] = -dot(y, eye);
	m[14] = -dot(z, eye);
	m[15] = 1;
	return m;
}

/** a · b. */
export function multiply(a: Mat4, b: Mat4): Mat4 {
	const out = new Float32Array(16);
	for (let c = 0; c < 4; c++) {
		for (let r = 0; r < 4; r++) {
			let s = 0;
			for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
			out[c * 4 + r] = s;
		}
	}
	return out;
}

/** Inverse of a 4×4 matrix (cofactor expansion); returns null when singular. */
export function invert(m: Mat4): Mat4 | null {
	const [
		a00,
		a01,
		a02,
		a03,
		a10,
		a11,
		a12,
		a13,
		a20,
		a21,
		a22,
		a23,
		a30,
		a31,
		a32,
		a33,
	] = m;
	const b00 = a00 * a11 - a01 * a10;
	const b01 = a00 * a12 - a02 * a10;
	const b02 = a00 * a13 - a03 * a10;
	const b03 = a01 * a12 - a02 * a11;
	const b04 = a01 * a13 - a03 * a11;
	const b05 = a02 * a13 - a03 * a12;
	const b06 = a20 * a31 - a21 * a30;
	const b07 = a20 * a32 - a22 * a30;
	const b08 = a20 * a33 - a23 * a30;
	const b09 = a21 * a32 - a22 * a31;
	const b10 = a21 * a33 - a23 * a31;
	const b11 = a22 * a33 - a23 * a32;
	const det =
		b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
	if (!det) return null;
	const d = 1 / det;
	return new Float32Array([
		(a11 * b11 - a12 * b10 + a13 * b09) * d,
		(a02 * b10 - a01 * b11 - a03 * b09) * d,
		(a31 * b05 - a32 * b04 + a33 * b03) * d,
		(a22 * b04 - a21 * b05 - a23 * b03) * d,
		(a12 * b08 - a10 * b11 - a13 * b07) * d,
		(a00 * b11 - a02 * b08 + a03 * b07) * d,
		(a32 * b02 - a30 * b05 - a33 * b01) * d,
		(a20 * b05 - a22 * b02 + a23 * b01) * d,
		(a10 * b10 - a11 * b08 + a13 * b06) * d,
		(a01 * b08 - a00 * b10 - a03 * b06) * d,
		(a30 * b04 - a31 * b02 + a33 * b00) * d,
		(a21 * b02 - a20 * b04 - a23 * b00) * d,
		(a11 * b07 - a10 * b09 - a12 * b06) * d,
		(a00 * b09 - a01 * b07 + a02 * b06) * d,
		(a31 * b01 - a30 * b03 - a32 * b00) * d,
		(a20 * b03 - a21 * b01 + a22 * b00) * d,
	]);
}

/** m · (v, 1) with the perspective divide. */
export function transformPoint(m: Mat4, v: Vec3): Vec3 {
	const x = m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12];
	const y = m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13];
	const z = m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14];
	const w = m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] || 1;
	return [x / w, y / w, z / w];
}
