// Geometry in metres in a right-handed z-up frame. All UI angles are degrees.
// The two echoes have equal amplitude and width. Only their centres move.
import { nsToRange, rangeToNs } from "../waves/waves.ts";

export const WALL = 12;
export const HEIGHT = 1.6;
export const POST = 10;
export const HALF_WIDTH = 0.05;
export const RAD = Math.PI / 180;

export function flight(range: number, percent: number) {
	const path = (2 * range * percent) / 100;
	return {
		x: range - Math.abs(path - range),
		path,
		elapsed: rangeToNs(path / 2),
		roundTrip: rangeToNs(range),
		phase:
			percent === 100
				? "Received"
				: percent > 50
					? "Returning"
					: percent === 50
						? "At wall"
						: "Outbound",
	};
}

export function wallHit(azimuth: number, elevation: number) {
	const theta = azimuth * RAD;
	const phi = elevation * RAD;
	const horizontal = WALL / Math.cos(theta);
	const range = horizontal / Math.cos(phi);
	return {
		range,
		horizontal,
		x: WALL,
		y: horizontal * Math.sin(theta),
		z: range * Math.sin(phi),
		delay: rangeToNs(range),
	};
}

// Local maxima of the sum of two Gaussians. At a positive stationary
// point, u = (r - midpoint) / halfGap = tanh(u * halfGap² / sigma²).
// The RHS is strictly concave for u > 0. Bisect only for a slope > 1.
export function mixedEcho(gap: number, widthNs: number) {
	const sigma = nsToRange(widthNs) / Math.sqrt(8 * Math.log(2));
	const mid = WALL - gap / 2;
	const k = (gap / (2 * sigma)) ** 2;
	const peaks = [mid];
	if (k > 1) {
		let lo = 0;
		let hi = 1;
		for (let i = 0; i < 48; i++) {
			const u = (lo + hi) / 2;
			if (Math.tanh(k * u) > u) lo = u;
			else hi = u;
		}
		const delta = ((lo + hi) * gap) / 4;
		peaks.splice(0, 1, mid - delta, mid + delta);
	}
	const bell = (d: number) => Math.exp(-0.5 * (d / sigma) ** 2);
	const gate = (r: number) => bell(r - (WALL - gap));
	const wall = (r: number) => bell(r - WALL);
	const total = (r: number) => gate(r) + wall(r);
	return { sigma, peaks, gate, wall, total, delay: rangeToNs(gap) };
}

// Sweep a narrow rectangular patch. The post has a flat front at x = 10.
// Vertical rays stay within both faces. The post is a thin plate so there
// is no side surface, and the beam centres are ideal pencil rays.
export function scanPatch(step: number, phase: number) {
	const wall: number[] = [];
	const post: number[] = [];
	const rays: { x: number; y: number; hit: boolean }[] = [];
	for (let col = -Math.ceil(6 / step); col <= Math.ceil(6 / step); col++) {
		const angle = (col + phase / 100) * step;
		if (Math.abs(angle) > 6 + 1e-9) continue;
		const theta = angle * RAD;
		const hit = Math.abs(POST * Math.tan(theta)) <= HALF_WIDTH;
		const x = hit ? POST : WALL;
		const y = x * Math.tan(theta);
		rays.push({ x, y, hit });
		for (let row = -6; row <= 6; row++) {
			const z = HEIGHT + (x / Math.cos(theta)) * Math.tan(row * RAD);
			(hit ? post : wall).push(x, y, z);
		}
	}
	return {
		rays,
		post,
		wall,
		hits: post.length / (3 * 13),
		spacing: 2 * POST * Math.tan((step * RAD) / 2),
	};
}
