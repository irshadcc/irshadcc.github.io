// Orbit camera around a target point, and ray picking against a height field.

import type { Heightfield } from "./heightfield";
import {
	type Mat4,
	type Vec3,
	add,
	invert,
	lookAt,
	multiply,
	normalize,
	perspective,
	sub,
	transformPoint,
} from "./math";
import type { WorldMap } from "./mesh";

export interface View {
	/** Rotation about the vertical axis, degrees. 0 looks along -Z (data +y). */
	yaw: number;
	/** Elevation above the ground plane, degrees (90 = top down). */
	pitch: number;
	/** Distance from the target, world units (the surface is about 2 wide). */
	distance: number;
	/** Point the camera orbits, world coordinates. */
	target: Vec3;
}

export class OrbitCamera {
	yaw: number;
	pitch: number;
	distance: number;
	target: Vec3;
	readonly fov = (35 * Math.PI) / 180;
	minPitch = -20;
	maxPitch = 89;
	minDistance = 0.4;
	maxDistance = 12;

	constructor(view: View) {
		this.yaw = view.yaw;
		this.pitch = view.pitch;
		this.distance = view.distance;
		this.target = [...view.target];
	}

	set(view: Partial<View>): void {
		if (view.yaw !== undefined) this.yaw = view.yaw;
		if (view.pitch !== undefined) this.pitch = view.pitch;
		if (view.distance !== undefined) this.distance = view.distance;
		if (view.target) this.target = [...view.target];
		this.clampView();
	}

	get(): View {
		return {
			yaw: this.yaw,
			pitch: this.pitch,
			distance: this.distance,
			target: [...this.target],
		};
	}

	clampView(): void {
		this.pitch = Math.min(this.maxPitch, Math.max(this.minPitch, this.pitch));
		this.distance = Math.min(
			this.maxDistance,
			Math.max(this.minDistance, this.distance),
		);
	}

	eye(): Vec3 {
		const y = (this.yaw * Math.PI) / 180;
		const p = (this.pitch * Math.PI) / 180;
		const d = this.distance;
		return add(this.target, [
			d * Math.cos(p) * Math.sin(y),
			d * Math.sin(p),
			d * Math.cos(p) * Math.cos(y),
		]);
	}

	/** Unit vectors on the ground: where "forward" and "right" point for the viewer. */
	groundAxes(): { forward: Vec3; right: Vec3 } {
		const y = (this.yaw * Math.PI) / 180;
		return {
			forward: [-Math.sin(y), 0, -Math.cos(y)],
			right: [Math.cos(y), 0, -Math.sin(y)],
		};
	}

	viewProj(aspect: number): Mat4 {
		const eye = this.eye();
		const far = this.distance + 8;
		const near = Math.max(0.01, this.distance / 100);
		return multiply(
			perspective(this.fov, aspect, near, far),
			lookAt(eye, this.target, [0, 1, 0]),
		);
	}
}

export interface Ray {
	origin: Vec3;
	dir: Vec3;
}

/** Ray through normalised device coordinates (ndcX, ndcY) ∈ [-1, 1]². */
export function rayFromNdc(
	viewProj: Mat4,
	ndcX: number,
	ndcY: number,
): Ray | null {
	const inv = invert(viewProj);
	if (!inv) return null;
	const near = transformPoint(inv, [ndcX, ndcY, -1]);
	const far = transformPoint(inv, [ndcX, ndcY, 1]);
	return { origin: near, dir: normalize(sub(far, near)) };
}

/** Where the ray enters and leaves an axis-aligned box, or null if it misses. */
function slab(ray: Ray, lo: Vec3, hi: Vec3): [number, number] | null {
	let t0 = 0;
	let t1 = Number.POSITIVE_INFINITY;
	for (let k = 0; k < 3; k++) {
		const o = ray.origin[k];
		const d = ray.dir[k];
		if (Math.abs(d) < 1e-12) {
			if (o < lo[k] || o > hi[k]) return null;
			continue;
		}
		let a = (lo[k] - o) / d;
		let b = (hi[k] - o) / d;
		if (a > b) [a, b] = [b, a];
		t0 = Math.max(t0, a);
		t1 = Math.min(t1, b);
		if (t0 > t1) return null;
	}
	return [t0, t1];
}

/**
 * First point where the ray meets the surface, in data coordinates, found by marching through
 * the bounding box in `steps` steps and bisecting the step where the ray crosses the surface.
 */
export function pickSurface(
	ray: Ray,
	hf: Heightfield,
	map: WorldMap,
	steps = 400,
): { x: number; y: number; z: number } | null {
	const span = slab(
		ray,
		[-map.ax, -0.01, -map.az],
		[map.ax, map.h + 0.01, map.az],
	);
	if (!span) return null;
	const [t0, t1] = span;
	const at = (t: number): number => {
		const X = ray.origin[0] + ray.dir[0] * t;
		const Z = ray.origin[2] + ray.dir[2] * t;
		const [x, y] = map.toData(X, Z);
		return ray.origin[1] + ray.dir[1] * t - map.heightToWorld(hf.sample(x, y));
	};
	let prevT = t0;
	let prev = at(t0);
	const dt = (t1 - t0) / steps;
	for (let k = 1; k <= steps; k++) {
		const t = t0 + dt * k;
		const f = at(t);
		if (prev > 0 !== f > 0 || f === 0) {
			let a = prevT;
			let b = t;
			let fa = prev;
			for (let i = 0; i < 24; i++) {
				const m = (a + b) / 2;
				const fm = at(m);
				if (fa > 0 === fm > 0) {
					a = m;
					fa = fm;
				} else b = m;
			}
			const tt = (a + b) / 2;
			const [x, y] = map.toData(
				ray.origin[0] + ray.dir[0] * tt,
				ray.origin[2] + ray.dir[2] * tt,
			);
			if (!hf.contains(x, y)) return null;
			return { x, y, z: hf.sample(x, y) };
		}
		prevT = t;
		prev = f;
	}
	return null;
}
