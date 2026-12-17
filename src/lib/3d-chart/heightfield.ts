// A height field z = f(x, y) sampled on a regular nx × ny grid over [x0, x1] × [y0, y1].
// values[j * nx + i] is z at x = x0 + i·dx, y = y0 + j·dy. Between grid points the surface is
// bilinear, so sample() agrees with what the mesh draws along grid lines; gradient() uses the
// exact function when one was given, else central differences of the bilinear surface.

export type SurfaceFn = (x: number, y: number) => number;

export class Heightfield {
	readonly nx: number;
	readonly ny: number;
	readonly values: Float32Array;
	readonly xRange: [number, number];
	readonly yRange: [number, number];
	readonly zMin: number;
	readonly zMax: number;
	/** The function the grid was sampled from, if any. */
	readonly fn?: SurfaceFn;

	constructor(
		values: ArrayLike<number>,
		nx: number,
		ny: number,
		xRange: [number, number],
		yRange: [number, number],
		fn?: SurfaceFn,
	) {
		if (nx < 2 || ny < 2)
			throw new Error("Heightfield needs at least 2 × 2 samples");
		if (values.length !== nx * ny)
			throw new Error(`Expected ${nx * ny} values, got ${values.length}`);
		this.nx = nx;
		this.ny = ny;
		this.values = Float32Array.from(values);
		this.xRange = xRange;
		this.yRange = yRange;
		this.fn = fn;
		let lo = Number.POSITIVE_INFINITY;
		let hi = Number.NEGATIVE_INFINITY;
		for (const v of this.values) {
			if (!Number.isFinite(v)) continue;
			if (v < lo) lo = v;
			if (v > hi) hi = v;
		}
		if (!Number.isFinite(lo))
			throw new Error("Heightfield has no finite values");
		this.zMin = lo;
		this.zMax = hi > lo ? hi : lo + 1;
	}

	/** Sample `fn` on an nx × ny grid (samples = n or [nx, ny]). */
	static fromFunction(
		fn: SurfaceFn,
		xRange: [number, number],
		yRange: [number, number],
		samples: number | [number, number] = 160,
	): Heightfield {
		const [nx, ny] = typeof samples === "number" ? [samples, samples] : samples;
		const values = new Float32Array(nx * ny);
		for (let j = 0; j < ny; j++) {
			const y = yRange[0] + ((yRange[1] - yRange[0]) * j) / (ny - 1);
			for (let i = 0; i < nx; i++) {
				const x = xRange[0] + ((xRange[1] - xRange[0]) * i) / (nx - 1);
				values[j * nx + i] = fn(x, y);
			}
		}
		return new Heightfield(values, nx, ny, xRange, yRange, fn);
	}

	/** From rows: rows[j][i] is z at the j-th y and i-th x. */
	static fromRows(
		rows: number[][],
		xRange: [number, number],
		yRange: [number, number],
	): Heightfield {
		const ny = rows.length;
		const nx = rows[0]?.length ?? 0;
		return new Heightfield(rows.flat(), nx, ny, xRange, yRange);
	}

	at(i: number, j: number): number {
		const v = this.values[j * this.nx + i];
		return Number.isFinite(v) ? v : this.zMin;
	}

	/** Bilinear z at (x, y); points outside the domain are clamped to its edge. */
	sample(x: number, y: number): number {
		const [x0, x1] = this.xRange;
		const [y0, y1] = this.yRange;
		const u = Math.min(1, Math.max(0, (x - x0) / (x1 - x0))) * (this.nx - 1);
		const v = Math.min(1, Math.max(0, (y - y0) / (y1 - y0))) * (this.ny - 1);
		const i = Math.min(this.nx - 2, Math.floor(u));
		const j = Math.min(this.ny - 2, Math.floor(v));
		const fu = u - i;
		const fv = v - j;
		const a = this.at(i, j) * (1 - fu) + this.at(i + 1, j) * fu;
		const b = this.at(i, j + 1) * (1 - fu) + this.at(i + 1, j + 1) * fu;
		return a * (1 - fv) + b * fv;
	}

	/** (∂z/∂x, ∂z/∂y) at (x, y), by central differences of `fn` or of the bilinear surface. */
	gradient(x: number, y: number): [number, number] {
		const f = this.fn ?? ((a: number, b: number) => this.sample(a, b));
		const hx = this.fn
			? (this.xRange[1] - this.xRange[0]) * 1e-4
			: (this.xRange[1] - this.xRange[0]) / (this.nx - 1);
		const hy = this.fn
			? (this.yRange[1] - this.yRange[0]) * 1e-4
			: (this.yRange[1] - this.yRange[0]) / (this.ny - 1);
		return [
			(f(x + hx, y) - f(x - hx, y)) / (2 * hx),
			(f(x, y + hy) - f(x, y - hy)) / (2 * hy),
		];
	}

	/** True when (x, y) is inside the domain. */
	contains(x: number, y: number): boolean {
		return (
			x >= this.xRange[0] &&
			x <= this.xRange[1] &&
			y >= this.yRange[0] &&
			y <= this.yRange[1]
		);
	}
}
