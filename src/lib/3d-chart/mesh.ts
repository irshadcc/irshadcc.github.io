// Turns a Heightfield into GPU-ready arrays, and maps between data coordinates (x, y, z) and
// world coordinates. World space is y-up: data x → world X, data y → world Z (so the x-y plane
// is the ground) and z → world Y. The longer of the x and y ranges spans [-1, 1]; heights span
// [0, heightScale].

import type { Heightfield } from "./heightfield";
import type { Vec3 } from "./math";

export interface WorldMap {
	/** Half extent of the ground in world X and Z. */
	ax: number;
	az: number;
	/** World height of the highest point. */
	h: number;
	toWorld(x: number, y: number, z: number): Vec3;
	/** World (X, Z) → data (x, y). */
	toData(X: number, Z: number): [number, number];
	/** z → world Y. */
	heightToWorld(z: number): number;
	/** World units per data unit along x and y. */
	s: number;
	/** World units per data unit along z. */
	sz: number;
}

export function worldMap(hf: Heightfield, heightScale: number): WorldMap {
	const [x0, x1] = hf.xRange;
	const [y0, y1] = hf.yRange;
	const span = Math.max(x1 - x0, y1 - y0);
	const ax = (x1 - x0) / span;
	const az = (y1 - y0) / span;
	const cx = (x0 + x1) / 2;
	const cy = (y0 + y1) / 2;
	const s = 2 / span;
	const zr = hf.zMax - hf.zMin;
	const heightToWorld = (z: number) => ((z - hf.zMin) / zr) * heightScale;
	return {
		ax,
		az,
		h: heightScale,
		s,
		sz: heightScale / zr,
		heightToWorld,
		// Data y runs away from the viewer at yaw 0 (world -Z), like a map seen from the south.
		toWorld: (x, y, z) => [(x - cx) * s, heightToWorld(z), -(y - cy) * s],
		toData: (X, Z) => [X / s + cx, -Z / s + cy],
	};
}

export interface SurfaceMesh {
	positions: Float32Array;
	normals: Float32Array;
	/** Height normalised to [0, 1], used to look up the colour map. */
	heights: Float32Array;
	triangles: Uint32Array;
	/** Pairs of vertex indices for the wireframe (every `stride`-th grid line). */
	lines: Uint32Array;
}

export function buildMesh(
	hf: Heightfield,
	map: WorldMap,
	wireStride = 2,
): SurfaceMesh {
	const { nx, ny } = hf;
	const n = nx * ny;
	const positions = new Float32Array(n * 3);
	const heights = new Float32Array(n);
	const zr = hf.zMax - hf.zMin;
	for (let j = 0; j < ny; j++) {
		const y = hf.yRange[0] + ((hf.yRange[1] - hf.yRange[0]) * j) / (ny - 1);
		for (let i = 0; i < nx; i++) {
			const x = hf.xRange[0] + ((hf.xRange[1] - hf.xRange[0]) * i) / (nx - 1);
			const z = hf.at(i, j);
			const p = map.toWorld(x, y, z);
			const k = j * nx + i;
			positions.set(p, k * 3);
			heights[k] = (z - hf.zMin) / zr;
		}
	}

	// Normals from central differences in world space (one-sided at the edges).
	const normals = new Float32Array(n * 3);
	const P = (i: number, j: number, c: number) =>
		positions[(j * nx + i) * 3 + c];
	for (let j = 0; j < ny; j++) {
		for (let i = 0; i < nx; i++) {
			const il = Math.max(0, i - 1);
			const ir = Math.min(nx - 1, i + 1);
			const jd = Math.max(0, j - 1);
			const ju = Math.min(ny - 1, j + 1);
			// Tangents along i (world X) and along j (world -Z).
			const tx = [
				P(ir, j, 0) - P(il, j, 0),
				P(ir, j, 1) - P(il, j, 1),
				P(ir, j, 2) - P(il, j, 2),
			];
			const tz = [
				P(i, ju, 0) - P(i, jd, 0),
				P(i, ju, 1) - P(i, jd, 1),
				P(i, ju, 2) - P(i, jd, 2),
			];
			// n = tx × tz points up because tz runs towards -Z: (1, 0, 0) × (0, 0, -1) = (0, 1, 0).
			let nxv = tx[1] * tz[2] - tx[2] * tz[1];
			let nyv = tx[2] * tz[0] - tx[0] * tz[2];
			let nzv = tx[0] * tz[1] - tx[1] * tz[0];
			const l = Math.hypot(nxv, nyv, nzv) || 1;
			nxv /= l;
			nyv /= l;
			nzv /= l;
			normals.set([nxv, nyv, nzv], (j * nx + i) * 3);
		}
	}

	const triangles = new Uint32Array((nx - 1) * (ny - 1) * 6);
	let t = 0;
	for (let j = 0; j < ny - 1; j++) {
		for (let i = 0; i < nx - 1; i++) {
			const a = j * nx + i;
			const b = a + 1;
			const c = a + nx;
			const d = c + 1;
			triangles.set([a, b, d, a, d, c], t);
			t += 6;
		}
	}

	const stride = Math.max(1, Math.round(wireStride));
	const lineList: number[] = [];
	for (let j = 0; j < ny; j += stride) {
		for (let i = 0; i < nx - 1; i++) lineList.push(j * nx + i, j * nx + i + 1);
	}
	for (let i = 0; i < nx; i += stride) {
		for (let j = 0; j < ny - 1; j++)
			lineList.push(j * nx + i, (j + 1) * nx + i);
	}
	return {
		positions,
		normals,
		heights,
		triangles,
		lines: Uint32Array.from(lineList),
	};
}
