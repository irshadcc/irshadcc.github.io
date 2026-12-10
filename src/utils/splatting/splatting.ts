// Logic for the 3D Gaussian Splatting figures. Each function follows the reference
// implementation (graphdeco-inria/gaussian-splatting@54c035f and its rasteriser
// diff-gaussian-rasterization@9c5c202) closely enough to reproduce its numbers:
//   covariance3D   ~ computeCov3D / build_scaling_rotation (Σ = R S Sᵀ Rᵀ)
//   footprint      ~ preprocessCUDA + computeCov2D (EWA projection, +0.3 px² low-pass, 3σ radius, tile rect)
//   compositeSteps ~ the inner loop of renderCUDA (front-to-back alpha blending with its cut-offs)
//   renderSplats   ~ the whole forward pass, for the toy scene in toy3dgs.json
//   traceScene     ~ the ray tracer that made the toy scene's ground-truth frames
//   expLr          ~ get_expon_lr_func (the position learning-rate schedule)

export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];
export type Quat = [number, number, number, number]; // (w, x, y, z), as stored in the .ply

export const BLOCK = 16; // BLOCK_X = BLOCK_Y in config.h
export const SH_C0 = 0.28209479177387814;

export function matMul(a: Mat3, b: Mat3): Mat3 {
	const r = [0, 1, 2].map((i) =>
		[0, 1, 2].map(
			(j) => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j],
		),
	);
	return r as Mat3;
}

export function transpose(a: Mat3): Mat3 {
	return [0, 1, 2].map((i) => [a[0][i], a[1][i], a[2][i]]) as Mat3;
}

/** Rotation matrix of a quaternion (w, x, y, z), normalised first (as build_rotation does). */
export function quatToRot(q: Quat): Mat3 {
	const n = Math.hypot(...q) || 1;
	const [r, x, y, z] = q.map((v) => v / n);
	return [
		[1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y)],
		[2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x)],
		[2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)],
	];
}

/** Quaternion for a rotation of `deg` degrees about the z axis, then `tiltDeg` about x. */
export function quatZX(deg: number, tiltDeg = 0): Quat {
	const a = (deg * Math.PI) / 360;
	const b = (tiltDeg * Math.PI) / 360;
	// q = qz ⊗ qx
	const [w1, z1] = [Math.cos(a), Math.sin(a)];
	const [w2, x2] = [Math.cos(b), Math.sin(b)];
	return [w1 * w2, w1 * x2, z1 * x2, z1 * w2];
}

/** Σ = R S Sᵀ Rᵀ from per-axis standard deviations and a quaternion. */
export function covariance3D(scale: Vec3, q: Quat): Mat3 {
	const R = quatToRot(q);
	const L = R.map((row) => row.map((v, j) => v * scale[j])) as Mat3; // R S
	return matMul(L, transpose(L));
}

export interface Footprint {
	/** Pixel position of the mean (ndc2Pix). */
	pix: [number, number];
	/** Jacobian of the perspective projection at the mean (2 × 3). */
	J: [Vec3, Vec3];
	/** Projected covariance J W Σ Wᵀ Jᵀ, before the low-pass term. */
	cov2: [number, number, number];
	/** After adding 0.3 px² to the diagonal. */
	covH: [number, number, number];
	det: number;
	/** Inverse of covH, stored as (a, b, c) for [[a, b], [b, c]]. */
	conic: [number, number, number];
	lambda: [number, number];
	/** ceil(3 √λ_max), in pixels. */
	radius: number;
	/** Tile rectangle [min, max) in tile units. */
	rectMin: [number, number];
	rectMax: [number, number];
	tiles: number;
	depth: number;
}

/**
 * Screen-space footprint of one Gaussian, as preprocessCUDA computes it. The camera is a pinhole
 * with world-to-camera rotation `view` (rows = camera x right, y down, z forward) and translation
 * `t`; focal lengths in pixels.
 */
export function footprint(
	mean: Vec3,
	cov3: Mat3,
	view: Mat3,
	t: Vec3,
	W: number,
	H: number,
	fx: number,
	fy: number,
): Footprint | null {
	const p = [0, 1, 2].map(
		(i) =>
			view[i][0] * mean[0] + view[i][1] * mean[1] + view[i][2] * mean[2] + t[i],
	) as Vec3;
	if (p[2] <= 0.2) return null; // in_frustum near cut
	const tanx = W / (2 * fx);
	const tany = H / (2 * fy);
	const limx = 1.3 * tanx;
	const limy = 1.3 * tany;
	const tx = Math.min(limx, Math.max(-limx, p[0] / p[2])) * p[2];
	const ty = Math.min(limy, Math.max(-limy, p[1] / p[2])) * p[2];
	const J: [Vec3, Vec3] = [
		[fx / p[2], 0, -(fx * tx) / (p[2] * p[2])],
		[0, fy / p[2], -(fy * ty) / (p[2] * p[2])],
	];
	// T = J W (2 × 3); cov = T Σ Tᵀ
	const T = J.map((row) =>
		[0, 1, 2].map(
			(j) => row[0] * view[0][j] + row[1] * view[1][j] + row[2] * view[2][j],
		),
	);
	const TS = T.map((row) =>
		[0, 1, 2].map(
			(j) => row[0] * cov3[0][j] + row[1] * cov3[1][j] + row[2] * cov3[2][j],
		),
	);
	const c = (i: number, j: number) =>
		TS[i][0] * T[j][0] + TS[i][1] * T[j][1] + TS[i][2] * T[j][2];
	const cov2: [number, number, number] = [c(0, 0), c(0, 1), c(1, 1)];
	const covH: [number, number, number] = [
		cov2[0] + 0.3,
		cov2[1],
		cov2[2] + 0.3,
	];
	const det = covH[0] * covH[2] - covH[1] * covH[1];
	if (det === 0) return null;
	const conic: [number, number, number] = [
		covH[2] / det,
		-covH[1] / det,
		covH[0] / det,
	];
	const mid = 0.5 * (covH[0] + covH[2]);
	const s = Math.sqrt(Math.max(0.1, mid * mid - det));
	const lambda: [number, number] = [mid + s, mid - s];
	const radius = Math.ceil(3 * Math.sqrt(Math.max(...lambda)));
	const ndcx = p[0] / p[2] / tanx;
	const ndcy = p[1] / p[2] / tany;
	const pix: [number, number] = [
		((ndcx + 1) * W - 1) * 0.5,
		((ndcy + 1) * H - 1) * 0.5,
	];
	const gx = Math.ceil(W / BLOCK);
	const gy = Math.ceil(H / BLOCK);
	const clamp = (v: number, hi: number) =>
		Math.min(hi, Math.max(0, Math.trunc(v)));
	const rectMin: [number, number] = [
		clamp((pix[0] - radius) / BLOCK, gx),
		clamp((pix[1] - radius) / BLOCK, gy),
	];
	const rectMax: [number, number] = [
		clamp((pix[0] + radius + BLOCK - 1) / BLOCK, gx),
		clamp((pix[1] + radius + BLOCK - 1) / BLOCK, gy),
	];
	const tiles = (rectMax[0] - rectMin[0]) * (rectMax[1] - rectMin[1]);
	return {
		pix,
		J,
		cov2,
		covH,
		det,
		conic,
		lambda,
		radius,
		rectMin,
		rectMax,
		tiles,
		depth: p[2],
	};
}

/** The exponent of the Gaussian at pixel (x, y): -½ dᵀ Σ'⁻¹ d. */
export function power(
	f: Pick<Footprint, "pix" | "conic">,
	x: number,
	y: number,
): number {
	const dx = f.pix[0] - x;
	const dy = f.pix[1] - y;
	return (
		-0.5 * (f.conic[0] * dx * dx + f.conic[2] * dy * dy) - f.conic[1] * dx * dy
	);
}

/** α at a pixel, with renderCUDA's clamp at 0.99 and cut below 1/255 (returned as 0). */
export function alphaAt(opacity: number, pow: number): number {
	if (pow > 0) return 0;
	const a = Math.min(0.99, opacity * Math.exp(pow));
	return a < 1 / 255 ? 0 : a;
}

export interface CompositeInput {
	name: string;
	depth: number;
	opacity: number;
	/** Squared Mahalanobis distance dᵀ Σ'⁻¹ d of the pixel from the Gaussian's centre. */
	d2: number;
	color: Vec3;
}

export interface CompositeStep {
	name: string;
	depth: number;
	opacity: number;
	d2: number;
	color: Vec3;
	rawAlpha: number;
	alpha: number;
	status: "blend" | "skip" | "stop";
	tBefore: number;
	weight: number;
	tAfter: number;
	accum: Vec3;
}

/** Front-to-back blending of depth-sorted Gaussians at one pixel (renderCUDA's inner loop). */
export function compositeSteps(list: CompositeInput[]): CompositeStep[] {
	const sorted = [...list].sort((a, b) => a.depth - b.depth);
	let T = 1;
	let C: Vec3 = [0, 0, 0];
	const out: CompositeStep[] = [];
	let stopped = false;
	for (const g of sorted) {
		const raw = g.opacity * Math.exp(-0.5 * g.d2);
		const a = Math.min(0.99, raw);
		const base = { ...g, rawAlpha: raw, alpha: a, tBefore: T };
		if (stopped) {
			out.push({ ...base, status: "stop", weight: 0, tAfter: T, accum: C });
			continue;
		}
		if (a < 1 / 255) {
			out.push({ ...base, status: "skip", weight: 0, tAfter: T, accum: C });
			continue;
		}
		const testT = T * (1 - a);
		if (testT < 0.0001) {
			stopped = true;
			out.push({ ...base, status: "stop", weight: 0, tAfter: T, accum: C });
			continue;
		}
		const w = a * T;
		C = [C[0] + w * g.color[0], C[1] + w * g.color[1], C[2] + w * g.color[2]];
		T = testT;
		out.push({ ...base, status: "blend", weight: w, tAfter: T, accum: C });
	}
	return out;
}

/** get_expon_lr_func: log-linear decay from lrInit to lrFinal, with an optional sine warm-up. */
export function expLr(
	step: number,
	lrInit: number,
	lrFinal: number,
	maxSteps: number,
	delaySteps = 0,
	delayMult = 1,
): number {
	if (step < 0 || (lrInit === 0 && lrFinal === 0)) return 0;
	const delay =
		delaySteps > 0
			? delayMult +
				(1 - delayMult) *
					Math.sin(0.5 * Math.PI * Math.min(1, Math.max(0, step / delaySteps)))
			: 1;
	const t = Math.min(1, Math.max(0, step / maxSteps));
	return delay * Math.exp(Math.log(lrInit) * (1 - t) + Math.log(lrFinal) * t);
}

// ---------------------------------------------------------------- toy scene

export interface ToyCamera {
	R: Mat3;
	t: Vec3;
	test?: boolean;
}

/** Orbit camera of the toy scene (radius 2.9, height 1.3, looking at (0, 0.3, 0)). */
export function orbitCamera(
	angleDeg: number,
	radius = 2.9,
	height = 1.3,
): ToyCamera {
	const a = (angleDeg * Math.PI) / 180;
	const c: Vec3 = [radius * Math.sin(a), height, -radius * Math.cos(a)];
	const target: Vec3 = [0, 0.3, 0];
	const norm = (v: Vec3): Vec3 => {
		const n = Math.hypot(...v);
		return [v[0] / n, v[1] / n, v[2] / n];
	};
	const cross = (u: Vec3, v: Vec3): Vec3 => [
		u[1] * v[2] - u[2] * v[1],
		u[2] * v[0] - u[0] * v[2],
		u[0] * v[1] - u[1] * v[0],
	];
	const z = norm([target[0] - c[0], target[1] - c[1], target[2] - c[2]]);
	const x = norm(cross([0, -1, 0], z));
	const y = cross(z, x);
	const R: Mat3 = [x, y, z];
	const t = R.map((r) => -(r[0] * c[0] + r[1] * c[1] + r[2] * c[2])) as Vec3;
	return { R, t };
}

/** Floats per Gaussian in a toy snapshot: xyz, scale (3), quaternion (4), rgb, opacity. */
export const TOY_STRIDE = 14;

/**
 * Render a toy snapshot into an RGBA buffer, the way renderCUDA does: project every Gaussian,
 * sort by depth, then blend front to back per pixel, with the α clamp, the 1/255 cut and the
 * early stop once transmittance falls below 10⁻⁴. `points` draws each Gaussian as a 1-pixel dot
 * of its colour instead, to show where the Gaussians are.
 */
export function renderSplats(
	g: number[],
	cam: ToyCamera,
	W: number,
	H: number,
	focal: number,
	out: Uint8ClampedArray,
	points = false,
	scaleMod = 1,
): void {
	const n = g.length / TOY_STRIDE;
	const items: { f: Footprint; c: Vec3; o: number }[] = [];
	for (let i = 0; i < n; i++) {
		const o = i * TOY_STRIDE;
		const mean: Vec3 = [g[o], g[o + 1], g[o + 2]];
		const scale: Vec3 = [
			g[o + 3] * scaleMod,
			g[o + 4] * scaleMod,
			g[o + 5] * scaleMod,
		];
		const q: Quat = [g[o + 6], g[o + 7], g[o + 8], g[o + 9]];
		const f = footprint(
			mean,
			covariance3D(scale, q),
			cam.R,
			cam.t,
			W,
			H,
			focal,
			focal,
		);
		if (!f) continue;
		items.push({ f, c: [g[o + 10], g[o + 11], g[o + 12]], o: g[o + 13] });
	}
	items.sort((a, b) => a.f.depth - b.f.depth);
	const acc = new Float32Array(W * H * 3);
	const T = new Float32Array(W * H).fill(1);
	const done = new Uint8Array(W * H);
	for (const { f, c, o } of items) {
		if (points) {
			const x = Math.round(f.pix[0]);
			const y = Math.round(f.pix[1]);
			if (x < 0 || y < 0 || x >= W || y >= H) continue;
			const p = y * W + x;
			if (done[p]) continue;
			done[p] = 1;
			T[p] = 0;
			acc.set(c, p * 3);
			continue;
		}
		const r = f.radius;
		const x0 = Math.max(0, Math.floor(f.pix[0] - r));
		const x1 = Math.min(W - 1, Math.ceil(f.pix[0] + r));
		const y0 = Math.max(0, Math.floor(f.pix[1] - r));
		const y1 = Math.min(H - 1, Math.ceil(f.pix[1] + r));
		for (let y = y0; y <= y1; y++)
			for (let x = x0; x <= x1; x++) {
				const p = y * W + x;
				if (done[p]) continue;
				const a = alphaAt(o, power(f, x, y));
				if (!a) continue;
				const nt = T[p] * (1 - a);
				if (nt < 0.0001) {
					done[p] = 1;
					continue;
				}
				const w = a * T[p];
				acc[p * 3] += w * c[0];
				acc[p * 3 + 1] += w * c[1];
				acc[p * 3 + 2] += w * c[2];
				T[p] = nt;
			}
	}
	for (let p = 0; p < W * H; p++) {
		// black background, as in train.py's default
		out[p * 4] = Math.round(Math.min(1, acc[p * 3]) * 255);
		out[p * 4 + 1] = Math.round(Math.min(1, acc[p * 3 + 1]) * 255);
		out[p * 4 + 2] = Math.round(Math.min(1, acc[p * 3 + 2]) * 255);
		out[p * 4 + 3] = 255;
	}
}

// Ground-truth ray tracer of the toy scene (a port of render_gt in toy3dgs.py).
const LIGHT: Vec3 = (() => {
	const v: Vec3 = [0.4, 1, 0.3];
	const n = Math.hypot(...v);
	return [v[0] / n, v[1] / n, v[2] / n];
})();
const SPHERES: { c: Vec3; r: number; col: Vec3 }[] = [
	{ c: [0.55, 0.45, 0.25], r: 0.45, col: [0.25, 0.45, 0.9] },
	{ c: [0.05, 0.2, -0.85], r: 0.2, col: [0.95, 0.8, 0.2] },
];
const BOX_LO: Vec3 = [-0.9, 0, -0.5];
const BOX_HI: Vec3 = [-0.1, 0.7, 0.3];
const BOX_COL: Vec3 = [0.85, 0.25, 0.2];
const DISC_R = 1.8;

function shade(n: Vec3, base: Vec3): Vec3 {
	const k =
		0.35 +
		0.65 * Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
	return [base[0] * k, base[1] * k, base[2] * k];
}

function trace(o: Vec3, d: Vec3): Vec3 {
	let best = 1e9;
	let col: Vec3 = [0, 0, 0];
	if (d[1] < 0) {
		const t = -o[1] / d[1];
		const px = o[0] + t * d[0];
		const pz = o[2] + t * d[2];
		if (px * px + pz * pz < DISC_R * DISC_R && t < best) {
			best = t;
			const k = (((Math.floor(px / 0.5) + Math.floor(pz / 0.5)) % 2) + 2) % 2;
			col = shade([0, 1, 0], k === 0 ? [0.78, 0.78, 0.74] : [0.3, 0.55, 0.5]);
		}
	}
	for (const s of SPHERES) {
		const oc: Vec3 = [o[0] - s.c[0], o[1] - s.c[1], o[2] - s.c[2]];
		const b = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
		const disc =
			b * b - (oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - s.r * s.r);
		if (disc > 0) {
			const t = -b - Math.sqrt(disc);
			if (t > 0 && t < best) {
				best = t;
				const p = [0, 1, 2].map(
					(i) => (o[i] + t * d[i] - s.c[i]) / s.r,
				) as Vec3;
				col = shade(p, s.col);
			}
		}
	}
	const tmin: number[] = [];
	const tmax: number[] = [];
	for (let i = 0; i < 3; i++) {
		const inv = 1 / (Math.abs(d[i]) < 1e-9 ? 1e-9 : d[i]);
		const t0 = (BOX_LO[i] - o[i]) * inv;
		const t1 = (BOX_HI[i] - o[i]) * inv;
		tmin.push(Math.min(t0, t1));
		tmax.push(Math.max(t0, t1));
	}
	const tn = Math.max(...tmin);
	const tf = Math.min(...tmax);
	if (tn < tf && tn > 0 && tn < best) {
		const ax = tmin.indexOf(tn);
		const n: Vec3 = [0, 0, 0];
		n[ax] = -Math.sign(d[ax]);
		col = shade(n, BOX_COL);
	}
	return col;
}

/** Ground-truth image of the toy scene from `cam` into an RGBA buffer. */
export function traceScene(
	cam: ToyCamera,
	W: number,
	H: number,
	focal: number,
	out: Uint8ClampedArray,
): void {
	const R = cam.R;
	const c = [0, 1, 2].map(
		(j) => -(R[0][j] * cam.t[0] + R[1][j] * cam.t[1] + R[2][j] * cam.t[2]),
	) as Vec3;
	for (let v = 0; v < H; v++)
		for (let u = 0; u < W; u++) {
			const dc: Vec3 = [
				(u - (W - 1) / 2) / focal,
				(v - (H - 1) / 2) / focal,
				1,
			];
			const d = [0, 1, 2].map(
				(j) => R[0][j] * dc[0] + R[1][j] * dc[1] + R[2][j] * dc[2],
			) as Vec3;
			const n = Math.hypot(...d);
			const col = trace(c, [d[0] / n, d[1] / n, d[2] / n]);
			const p = (v * W + u) * 4;
			for (let k = 0; k < 3; k++)
				out[p + k] = Math.round(Math.min(1, Math.max(0, col[k])) * 255);
			out[p + 3] = 255;
		}
}

/** PSNR in dB between two RGBA buffers (RGB channels only, values in [0, 1]). */
export function psnr(a: Uint8ClampedArray, b: Uint8ClampedArray): number {
	let s = 0;
	let n = 0;
	for (let i = 0; i < a.length; i += 4)
		for (let k = 0; k < 3; k++) {
			const d = (a[i + k] - b[i + k]) / 255;
			s += d * d;
			n++;
		}
	return 20 * Math.log10(1 / Math.sqrt(s / n));
}

/** Decode one base64 snapshot of toySplatData.ts into the flat layout renderSplats expects. */
export function decodeSnapshot(
	b64: string,
	lo: number[],
	hi: number[],
): number[] {
	const bin =
		typeof atob === "function"
			? atob(b64)
			: Buffer.from(b64, "base64").toString("binary");
	const n = bin.length / 2;
	const out = new Array<number>(n);
	for (let i = 0; i < n; i++) {
		const u = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
		const f = i % TOY_STRIDE;
		const v = lo[f] + (u / 65535) * (hi[f] - lo[f]);
		out[i] = f >= 3 && f < 6 ? Math.exp(v) : v;
	}
	return out;
}

// ---------------------------------------------------------------- camera geometry figures

/** Pinhole projection of a point at height y and depth z: v = f · y / z (pixels from the centre). */
export function pinholeV(f: number, y: number, z: number): number {
	return (f * y) / z;
}

export interface Triangulation {
	/** Measured pixel columns (from each image centre) in camera 1 and camera 2. */
	u1: number;
	u2: number;
	/** Disparity d = u1 − u2 (with noise on u2). */
	disparity: number;
	/** Triangulated point; null when the rays are parallel or meet behind the cameras. */
	x: number | null;
	z: number | null;
	error: number | null;
}

/**
 * Two parallel cameras (both looking along +z, centres at x = 0 and x = baseline) see a point at
 * (x, z). Camera 2's pixel is off by `noise` pixels. The rays back-projected from the two pixels
 * meet at depth z' = f · B / d, the classic stereo formula.
 */
export function triangulateRectified(
	f: number,
	baseline: number,
	x: number,
	z: number,
	noise: number,
): Triangulation {
	const u1 = (f * x) / z;
	const u2 = (f * (x - baseline)) / z + noise;
	const d = u1 - u2;
	if (d <= 1e-9) return { u1, u2, disparity: d, x: null, z: null, error: null };
	const zh = (f * baseline) / d;
	const xh = (u1 * zh) / f;
	return {
		u1,
		u2,
		disparity: d,
		x: xh,
		z: zh,
		error: Math.hypot(xh - x, zh - z),
	};
}
