// Logic of the lidar / autonomous-driving figures: a small synthetic street, a simulated spinning
// lidar (ray casting against the ground and oriented boxes), ego-motion compensation, PointPillars'
// pillar encoding, CenterPoint's training targets, Lift-Splat depth lifting and a sampling planner.
// Frames follow nuScenes: ego x forward, y left, z up, ground at z = 0. The scan, the targets and
// the pillar features are checked against NumPy and OpenPCDet's code (see the post's sidenotes).

export type Kind = "vehicle" | "person" | "static";

export interface Box3 {
	name: string;
	kind: Kind;
	x: number;
	y: number;
	/** Length (along heading), width, height in metres; the box stands on the ground. */
	l: number;
	w: number;
	h: number;
	yaw: number;
	vx: number;
	vy: number;
	/** Diffuse reflectivity at the laser wavelength, 0..1. */
	rho: number;
}

const b = (
	name: string,
	kind: Kind,
	p: [number, number, number],
	size: [number, number, number],
	v: [number, number] = [0, 0],
	rho = 0.4,
): Box3 => ({
	name,
	kind,
	x: p[0],
	y: p[1],
	yaw: p[2],
	l: size[0],
	w: size[1],
	h: size[2],
	vx: v[0],
	vy: v[1],
	rho,
});

/** The street used throughout the post. The ego car drives along +x in the lane at y = 0. */
export const street: Box3[] = [
	b("lead car", "vehicle", [14, 0.2, 0], [4.6, 1.9, 1.6], [9, 0], 0.5),
	b(
		"oncoming car",
		"vehicle",
		[24, 3.6, Math.PI],
		[4.6, 1.9, 1.6],
		[-12, 0],
		0.3,
	),
	b("parked van", "vehicle", [8, -4.2, 0], [5.4, 2.1, 2.3], [0, 0], 0.7),
	b("parked car", "vehicle", [-7, -4.1, 0], [4.4, 1.8, 1.5], [0, 0], 0.2),
	b("far truck", "vehicle", [40, 3.7, Math.PI], [9, 2.5, 3.3], [-10, 0], 0.6),
	b("turning car", "vehicle", [30, -7, 1.1], [4.6, 1.9, 1.6], [2, 4], 0.5),
	b(
		"pedestrian",
		"person",
		[13.5, -5.2, Math.PI / 2],
		[0.6, 0.7, 1.75],
		[0, 1.3],
		0.3,
	),
	b("cyclist", "person", [-14, 2.8, 0], [1.8, 0.6, 1.7], [5, 0], 0.3),
	b("building L", "static", [10, 13, 0], [44, 6, 9], [0, 0], 0.35),
	b("building R", "static", [2, -13, 0], [36, 7, 8], [0, 0], 0.35),
	b("pole", "static", [20, -5.6, 0], [0.3, 0.3, 6], [0, 0], 0.6),
];

export interface LidarSpec {
	beams: number;
	/** Firings per revolution. */
	azimuths: number;
	/** Lowest and highest beam elevation in degrees. */
	minElev: number;
	maxElev: number;
	maxRange: number;
	/** Sensor height above ground in metres. */
	height: number;
}

/** A 32-beam sensor with the field of view of the one on the nuScenes cars; azimuths scaled down. */
export const spec32: LidarSpec = {
	beams: 32,
	azimuths: 360,
	minElev: -30.67,
	maxElev: 10.67,
	maxRange: 70,
	height: 1.8,
};

export interface EgoMotion {
	/** Forward speed in m/s and yaw rate in rad/s, constant over the sweep. */
	v: number;
	omega: number;
	/** Duration of one revolution in seconds. */
	period: number;
}

export interface LidarPoint {
	x: number;
	y: number;
	z: number;
	range: number;
	intensity: number;
	ring: number;
	col: number;
	/** Seconds relative to the reference time (the end of the sweep); ≤ 0. */
	t: number;
	/** Index into the boxes, or -1 for the ground. */
	obj: number;
}

/** Ego pose at time t relative to the pose at t = 0, for constant speed and yaw rate. */
export function egoPose(m: { v: number; omega: number }, t: number) {
	const th = m.omega * t;
	if (Math.abs(m.omega) < 1e-9) return { x: m.v * t, y: 0, yaw: 0 };
	return {
		x: (m.v / m.omega) * Math.sin(th),
		y: (m.v / m.omega) * (1 - Math.cos(th)),
		yaw: th,
	};
}

/** Distance along a unit ray from o to a yawed box standing on the ground, or Infinity. */
export function rayBox(
	o: readonly number[],
	d: readonly number[],
	box: Box3,
	cx: number,
	cy: number,
): number {
	const c = Math.cos(box.yaw);
	const s = Math.sin(box.yaw);
	const px = o[0] - cx;
	const py = o[1] - cy;
	const oo = [c * px + s * py, -s * px + c * py, o[2] - box.h / 2];
	const dd = [c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]];
	const half = [box.l / 2, box.w / 2, box.h / 2];
	let near = Number.NEGATIVE_INFINITY;
	let far = Number.POSITIVE_INFINITY;
	for (let i = 0; i < 3; i++) {
		if (Math.abs(dd[i]) < 1e-12) {
			if (Math.abs(oo[i]) > half[i]) return Number.POSITIVE_INFINITY;
			continue;
		}
		const a = (-half[i] - oo[i]) / dd[i];
		const e = (half[i] - oo[i]) / dd[i];
		near = Math.max(near, Math.min(a, e));
		far = Math.min(far, Math.max(a, e));
	}
	return near <= far && near > 0 ? near : Number.POSITIVE_INFINITY;
}

/**
 * One revolution of the lidar, ending at `tEnd`. The scene is given in the ego frame at t = 0.
 * Points are returned in the sensor-on-ground frame of the instant they were measured, which is
 * what a driver hands over; `deskew` moves them into the ego frame at t = 0.
 */
export function scan(
	boxes: readonly Box3[],
	spec: LidarSpec,
	motion: EgoMotion = { v: 0, omega: 0, period: 0.05 },
	tEnd = 0,
): LidarPoint[] {
	const out: LidarPoint[] = [];
	const rad = Math.PI / 180;
	for (let col = 0; col < spec.azimuths; col++) {
		const t = tEnd - motion.period * (1 - col / spec.azimuths);
		const pose = egoPose(motion, t);
		// Clockwise from straight behind, so the seam of the sweep is behind the car.
		const az = Math.PI - ((col + 0.5) / spec.azimuths) * 2 * Math.PI;
		const o = [pose.x, pose.y, spec.height];
		const wa = az + pose.yaw;
		for (let ring = 0; ring < spec.beams; ring++) {
			const el =
				(spec.minElev +
					((spec.maxElev - spec.minElev) * ring) / (spec.beams - 1)) *
				rad;
			const ce = Math.cos(el);
			const d = [ce * Math.cos(wa), ce * Math.sin(wa), Math.sin(el)];
			let r = d[2] < 0 ? -o[2] / d[2] : Number.POSITIVE_INFINITY;
			let obj = -1;
			boxes.forEach((bx, i) => {
				const q = rayBox(o, d, bx, bx.x + bx.vx * t, bx.y + bx.vy * t);
				if (q < r) {
					r = q;
					obj = i;
				}
			});
			if (r > spec.maxRange) continue;
			out.push({
				x: r * ce * Math.cos(az),
				y: r * ce * Math.sin(az),
				z: spec.height + r * Math.sin(el),
				range: r,
				intensity: obj < 0 ? 0.15 : boxes[obj].rho,
				ring,
				col,
				t,
				obj,
			});
		}
	}
	return out;
}

/** Move a point measured at time p.t into the ego frame at t = 0. */
export function deskew(
	p: LidarPoint,
	m: { v: number; omega: number },
): LidarPoint {
	const q = egoPose(m, p.t);
	const c = Math.cos(q.yaw);
	const s = Math.sin(q.yaw);
	return { ...p, x: c * p.x - s * p.y + q.x, y: s * p.x + c * p.y + q.y };
}

/** Ground-plane corners of a box, optionally moved by its velocity for t seconds. */
export function corners(
	bx: Pick<Box3, "x" | "y" | "l" | "w" | "yaw"> & { vx?: number; vy?: number },
	t = 0,
): [number, number][] {
	const c = Math.cos(bx.yaw);
	const s = Math.sin(bx.yaw);
	const x = bx.x + (bx.vx ?? 0) * t;
	const y = bx.y + (bx.vy ?? 0) * t;
	return [
		[1, 1],
		[1, -1],
		[-1, -1],
		[-1, 1],
	].map(([a, e]) => {
		const u = (a * bx.l) / 2;
		const v = (e * bx.w) / 2;
		return [x + c * u - s * v, y + s * u + c * v];
	});
}

/** Expected lidar points on an upright w × h rectangle facing the sensor at range r. */
export function expectedPoints(
	r: number,
	w: number,
	h: number,
	dAzDeg: number,
	dElDeg: number,
): number {
	const rad = Math.PI / 180;
	return (w * h) / (r * r * dAzDeg * rad * dElDeg * rad);
}

// ---------------------------------------------------------------- pillars

export interface PillarGrid {
	x0: number;
	y0: number;
	nx: number;
	ny: number;
	size: number;
}

export interface Pillar {
	ix: number;
	iy: number;
	/** Points kept (at most the cap), in arrival order, and the total that fell in the pillar. */
	points: LidarPoint[];
	total: number;
}

// Decimal grid boundaries such as x = 13.6 m can land a few ulps below
// their exact integer index. Keep floor and the sub-cell offset consistent.
function cellCoordinate(position: number, origin: number, size: number) {
	const u = (position - origin) / size;
	const nearest = Math.round(u);
	return Math.abs(u - nearest) <= 4 * Number.EPSILON * Math.max(1, Math.abs(u))
		? nearest
		: u;
}

/** Group points into pillars, keeping at most `cap` points per pillar. */
export function pillarize(
	points: readonly LidarPoint[],
	g: PillarGrid,
	cap: number,
): Pillar[] {
	const map = new Map<number, Pillar>();
	for (const p of points) {
		const ix = Math.floor(cellCoordinate(p.x, g.x0, g.size));
		const iy = Math.floor(cellCoordinate(p.y, g.y0, g.size));
		if (ix < 0 || iy < 0 || ix >= g.nx || iy >= g.ny) continue;
		const key = iy * g.nx + ix;
		let q = map.get(key);
		if (!q) {
			q = { ix, iy, points: [], total: 0 };
			map.set(key, q);
		}
		q.total++;
		if (q.points.length < cap) q.points.push(p);
	}
	return [...map.values()];
}

/** x, y, z, intensity, offsets to the pillar's mean point (3) and to its centre (2). */
export function decorate(pl: Pillar, g: PillarGrid): number[][] {
	const n = pl.points.length;
	const mean = (k: "x" | "y" | "z") =>
		pl.points.reduce((s, p) => s + p[k], 0) / n;
	const m = [mean("x"), mean("y"), mean("z")];
	const cx = g.x0 + (pl.ix + 0.5) * g.size;
	const cy = g.y0 + (pl.iy + 0.5) * g.size;
	return pl.points.map((p) => [
		p.x,
		p.y,
		p.z,
		p.intensity,
		p.x - m[0],
		p.y - m[1],
		p.z - m[2],
		p.x - cx,
		p.y - cy,
	]);
}

/** Fixed illustrative weights (4 output channels × 9 inputs). A trained layer learns these. */
export const demoWeights: number[][] = [
	[0, 0, 1, 0, 0, 0, 0, 0, 0],
	[0, 0, 0, 1, 0, 0, 1, 0, 0],
	[0, 0, 0.2, 0, 0, 0, 1.5, 0, 0],
	[0, 0, 0, 0, 1, 1, 0, 1, 1],
];

/** One PointNet layer: linear, ReLU per point, then max over the points. */
export function pointNet(features: number[][], weights: number[][]) {
	const perPoint = features.map((f) =>
		weights.map((w) =>
			Math.max(
				0,
				w.reduce((s, wi, i) => s + wi * f[i], 0),
			),
		),
	);
	const pooled = weights.map((_, c) => Math.max(...perPoint.map((p) => p[c])));
	return { perPoint, pooled };
}

// ---------------------------------------------------------------- centre heads

/** OpenPCDet's gaussian_radius (centernet_utils.py), before truncation to an integer. */
export function gaussianRadius(l: number, w: number, minOverlap = 0.1): number {
	const sum = l + w;
	const area = l * w;
	const f = (a: number, bq: number, c: number) =>
		(bq + Math.sqrt(bq * bq - 4 * a * c)) / 2;
	return Math.min(
		f(1, sum, (area * (1 - minOverlap)) / (1 + minOverlap)),
		f(4, 2 * sum, (1 - minOverlap) * area),
		f(4 * minOverlap, -2 * minOverlap * sum, (minOverlap - 1) * area),
	);
}

export interface CenterTarget {
	/** Integer cell of the centre and the sub-cell offset to regress. */
	cell: [number, number];
	offset: [number, number];
	radius: number;
	sigma: number;
	/** Regression vector: offset (2), z, log l, log w, log h, cos yaw, sin yaw. */
	code: number[];
}

/** CenterPoint's target for one box on a grid of `cell`-metre cells starting at (x0, y0). */
export function centerTarget(
	bx: Pick<Box3, "x" | "y" | "l" | "w" | "h" | "yaw">,
	x0: number,
	y0: number,
	cell: number,
): CenterTarget {
	const fx = cellCoordinate(bx.x, x0, cell);
	const fy = cellCoordinate(bx.y, y0, cell);
	const ix = Math.floor(fx);
	const iy = Math.floor(fy);
	const radius = Math.max(
		2,
		Math.trunc(gaussianRadius(bx.l / cell, bx.w / cell)),
	);
	return {
		cell: [ix, iy],
		offset: [fx - ix, fy - iy],
		radius,
		sigma: (2 * radius + 1) / 6,
		code: [
			fx - ix,
			fy - iy,
			bx.h / 2,
			Math.log(bx.l),
			Math.log(bx.w),
			Math.log(bx.h),
			Math.cos(bx.yaw),
			Math.sin(bx.yaw),
		],
	};
}

/** Heatmap value at a cell for one target: a Gaussian cut off at the radius. */
export function heat(t: CenterTarget, ix: number, iy: number): number {
	const dx = ix - t.cell[0];
	const dy = iy - t.cell[1];
	if (Math.abs(dx) > t.radius || Math.abs(dy) > t.radius) return 0;
	return Math.exp(-(dx * dx + dy * dy) / (2 * t.sigma * t.sigma));
}

/** Inverse of centerTarget: from a peak cell and its regression vector back to a box. */
export function decodeCenter(
	cellIdx: [number, number],
	code: number[],
	x0: number,
	y0: number,
	cell: number,
) {
	return {
		x: (cellIdx[0] + code[0]) * cell + x0,
		y: (cellIdx[1] + code[1]) * cell + y0,
		z: code[2],
		l: Math.exp(code[3]),
		w: Math.exp(code[4]),
		h: Math.exp(code[5]),
		yaw: Math.atan2(code[7], code[6]),
	};
}

/** CenterPoint's penalty-reduced focal loss for one cell (before dividing by the object count). */
export const focalCell = (p: number, y: number) =>
	y === 1
		? -((1 - p) ** 2) * Math.log(p)
		: -((1 - y) ** 4) * p ** 2 * Math.log(1 - p);

// ---------------------------------------------------------------- lift, splat

/** Softmax over depth bins of -(d - depth)² / (2 s²): a stand-in for a predicted distribution. */
export function depthDistribution(
	bins: readonly number[],
	depth: number,
	s: number,
): number[] {
	const logits = bins.map((d) => -((d - depth) ** 2) / (2 * s * s));
	const top = Math.max(...logits);
	const e = logits.map((v) => Math.exp(v - top));
	const z = e.reduce((a, v) => a + v, 0);
	return e.map((v) => v / z);
}

// ---------------------------------------------------------------- planner

export interface PlanWeights {
	collision: number;
	progress: number;
	comfort: number;
}

export interface Candidate {
	lateral: number;
	accel: number;
	/** Positions every `dt` seconds, t = 0 included. */
	path: { t: number; x: number; y: number; v: number }[];
	collision: number;
	progress: number;
	comfort: number;
	cost: number;
}

export interface Mode {
	p: number;
	/** Pedestrian position at time t. */
	at: (t: number) => [number, number];
}

export const PLAN = { v0: 9, horizon: 4, dt: 0.25, egoL: 4.6, egoW: 1.9 };

/** Two forecasts for the pedestrian: walks into the road with probability p, or waits. */
export function pedestrianModes(p: number): Mode[] {
	return [
		{ p, at: (t) => [19, -4 + 1.8 * t] },
		{ p: 1 - p, at: () => [19, -4] },
	];
}

/** The oncoming car in the other lane, forecast with a single certain mode. */
export const oncoming = (t: number): [number, number] => [42 - 11 * t, 3.6];

/** Gap from the ego footprint at (x, y), heading along +x, to an l × w box at (px, py). */
function clearance(
	[px, py]: [number, number],
	x: number,
	y: number,
	l = 0.5,
	w = 0.5,
): number {
	const dx = Math.max(0, Math.abs(px - x) - (PLAN.egoL + l) / 2);
	const dy = Math.max(0, Math.abs(py - y) - (PLAN.egoW + w) / 2);
	return Math.hypot(dx, dy);
}

/** Score a grid of (lateral shift, acceleration) candidates; sorted by cost, best first. */
export function plan(modes: readonly Mode[], w: PlanWeights): Candidate[] {
	const out: Candidate[] = [];
	const n = Math.round(PLAN.horizon / PLAN.dt);
	for (const lateral of [-1, 0, 1, 2, 3])
		for (const accel of [-6, -4, -2, -1, 0, 1]) {
			const path: Candidate["path"] = [];
			for (let i = 0; i <= n; i++) {
				const t = i * PLAN.dt;
				const u = Math.min(1, t / 2.5);
				const stop = accel < 0 ? Math.min(t, PLAN.v0 / -accel) : t;
				path.push({
					t,
					x: PLAN.v0 * stop + 0.5 * accel * stop * stop,
					y: lateral * u * u * (3 - 2 * u),
					v: PLAN.v0 + accel * stop,
				});
			}
			// Soft overlap: 1 when the boxes touch, falling to 0 at 1 m of clearance. A stopped car
			// is not blamed for others walking up to it.
			const soft = (q: Candidate["path"][number], gap: number) =>
				q.v > 0.05 ? Math.max(0, 1 - gap) : 0;
			let collision = Math.max(
				...path.map((q) =>
					soft(q, clearance(oncoming(q.t), q.x, q.y, 4.6, 1.9)),
				),
			);
			for (const m of modes)
				collision +=
					m.p *
					Math.max(...path.map((q) => soft(q, clearance(m.at(q.t), q.x, q.y))));
			const progress = 1 - path[n].x / (PLAN.v0 * PLAN.horizon);
			const comfort = (accel / 6) ** 2 + (lateral / 3) ** 2;
			out.push({
				lateral,
				accel,
				path,
				collision,
				progress,
				comfort,
				cost:
					w.collision * collision + w.progress * progress + w.comfort * comfort,
			});
		}
	return out.sort((p, q) => p.cost - q.cost);
}
