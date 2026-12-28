// Rigid transformations as 4 × 4 matrices, plus the frames used by the figures
// in scenes.ts. A transform named aTb maps coordinates in frame b to
// coordinates in frame a. Angles are in degrees, lengths in metres.

export type V3 = [number, number, number];
export type M4 = number[][];

const rad = (deg: number) => (deg * Math.PI) / 180;

export function rigid(r: number[][], t: V3 = [0, 0, 0]): M4 {
	return [...r.map((row, i) => [...row, t[i]]), [0, 0, 0, 1]];
}
export const move = (x: number, y: number, z = 0): M4 =>
	rigid(
		[
			[1, 0, 0],
			[0, 1, 0],
			[0, 0, 1],
		],
		[x, y, z],
	);
export function rotX(deg: number): M4 {
	const [c, s] = [Math.cos(rad(deg)), Math.sin(rad(deg))];
	return rigid([
		[1, 0, 0],
		[0, c, -s],
		[0, s, c],
	]);
}
export function rotY(deg: number): M4 {
	const [c, s] = [Math.cos(rad(deg)), Math.sin(rad(deg))];
	return rigid([
		[c, 0, s],
		[0, 1, 0],
		[-s, 0, c],
	]);
}
export function rotZ(deg: number): M4 {
	const [c, s] = [Math.cos(rad(deg)), Math.sin(rad(deg))];
	return rigid([
		[c, -s, 0],
		[s, c, 0],
		[0, 0, 1],
	]);
}

/** Matrix product, left to right as written on paper. */
export const mul = (...ms: M4[]): M4 =>
	ms.reduce((a, b) =>
		a.map((row) =>
			b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)),
		),
	);

/** Inverse of a rigid transform: transpose R, then rotate and negate t. */
export function inv(m: M4): M4 {
	const r = [0, 1, 2].map((i) => [0, 1, 2].map((j) => m[j][i]));
	const t = r.map(
		(row) => -row.reduce((sum, v, k) => sum + v * m[k][3], 0),
	) as V3;
	return rigid(r, t);
}

const affine = (m: M4, p: V3, w: number) =>
	[0, 1, 2].map(
		(i) => m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] * w,
	) as V3;
export const point = (m: M4, p: V3) => affine(m, p, 1);
export const direction = (m: M4, d: V3) => affine(m, d, 0);
export const origin = (m: M4): V3 => [m[0][3], m[1][3], m[2][3]];

/** Camera axes (x right, y down, z forward) seen from a body frame with x
 * forward, y left and z up. The columns are the camera axes. */
export const bodyTcv = rigid([
	[0, 0, 1],
	[-1, 0, 0],
	[0, -1, 0],
]);
/** The same camera with OpenGL axes: x right, y up, z backward. */
export const cvTgl = rigid([
	[1, 0, 0],
	[0, -1, 0],
	[0, 0, -1],
]);

// The car: a lidar whose y axis points forward, and a front camera.
export const carTlidar = mul(move(1, 0, 1.8), rotZ(-90));
export const carTcam = mul(move(1.7, 0, 1.5), bodyTcv);
export const lidarHit: V3 = [-1, 12, -1.3];
const mapTcar0 = mul(move(4, 2), rotZ(30));

/** Car pose after `ms` milliseconds at 10 m/s while turning left at 20°/s. */
export function mapTcar(ms: number): M4 {
	const turn = 20 * (ms / 1000);
	const radius = 10 / rad(20);
	return mul(
		mapTcar0,
		move(radius * Math.sin(rad(turn)), radius * (1 - Math.cos(rad(turn)))),
		rotZ(turn),
	);
}
/** Pinhole projection, f = 1000 px, principal point (800, 450). */
export const pixel = ([x, y, z]: V3): [number, number] => [
	800 + (1000 * x) / z,
	450 + (1000 * y) / z,
];

/** The lidar return expressed in every frame on the way to the image. */
export function lidarChain(ms: number) {
	const car0 = point(carTlidar, lidarHit);
	const map = point(mapTcar(0), car0);
	const car1 = point(inv(mapTcar(ms)), map);
	const cam = point(inv(carTcam), car1);
	const naive = point(inv(carTcam), car0);
	return {
		lidar: lidarHit,
		car0,
		map,
		car1,
		cam,
		pixel: pixel(cam),
		naive: pixel(naive),
	};
}

// The arm: a turntable, a shoulder and an elbow, with a camera on the wrist.
export const gripTcam = mul(move(0.05, 0, 0.06), bodyTcv);
export const cube: V3 = [0.7, 0.2, 0.05];
export function arm(yaw: number, shoulder: number, elbow: number) {
	const top = mul(rotZ(yaw), move(0, 0, 0.4), rotY(shoulder));
	const mid = mul(top, move(0.5, 0), rotY(elbow));
	const grip = mul(mid, move(0.4, 0));
	return { top, mid, grip, cam: mul(grip, gripTcam) };
}

// A transform tree. Each entry stores parentTchild, as tf2 does.
export const tree: Record<string, { parent: string; T: M4 }> = {
	odom: { parent: "map", T: mul(move(0.4, -0.2), rotZ(5)) },
	base_link: { parent: "odom", T: mul(move(3.8, 1.9), rotZ(25)) },
	lidar: { parent: "base_link", T: carTlidar },
	camera_link: { parent: "base_link", T: move(1.7, 0, 1.5) },
	camera_optical: { parent: "camera_link", T: bodyTcv },
};
export type Hop = { from: string; to: string; inverse: boolean };

/** Walk from the source up to the common ancestor, then down to the target.
 * An upward step uses the stored transform and a downward step its inverse. */
export function route(target: string, source: string) {
	const chain = (name: string) => {
		const out = [name];
		while (tree[out[out.length - 1]])
			out.push(tree[out[out.length - 1]].parent);
		return out;
	};
	const [up, down] = [chain(source), chain(target)];
	const top = up.find((n) => down.includes(n)) ?? "map";
	const hops: Hop[] = [
		...up
			.slice(0, up.indexOf(top))
			.map((n) => ({ from: n, to: tree[n].parent, inverse: false })),
		...down
			.slice(0, down.indexOf(top))
			.map((n) => ({ from: tree[n].parent, to: n, inverse: true }))
			.reverse(),
	];
	const T = hops.reduce(
		(acc, h) => mul(h.inverse ? inv(tree[h.to].T) : tree[h.from].T, acc),
		move(0, 0),
	);
	return { hops, T };
}
