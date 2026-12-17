// Curves from functions (after manimlib/mobject/functions.py).

import { YELLOW } from "../constants";
import type { Vec3 } from "../utils/vec";
import { VMobject, type VMobjectConfig } from "./vmobject";

export interface ParametricConfig extends VMobjectConfig {
	/** [tMin, tMax, step]; the curve is sampled every `step` and drawn smoothly. */
	tRange?: [number, number, number?];
	/** Parameter values where the curve breaks; it is drawn as separate pieces. */
	discontinuities?: number[];
	/** How far either side of a discontinuity to stop. */
	dt?: number;
	/** Draw straight segments between samples instead of a smooth curve. */
	useSmoothing?: boolean;
}

export class ParametricCurve extends VMobject {
	tFunc: (t: number) => Vec3;
	tRange: [number, number, number];

	constructor(tFunc: (t: number) => Vec3, config: ParametricConfig = {}) {
		super({ color: YELLOW, ...config });
		this.tFunc = tFunc;
		const [t0, t1, step] = config.tRange ?? [0, 1, 0.1];
		this.tRange = [t0, t1, step ?? (t1 - t0) / 100];
		const dt = config.dt ?? 1e-8;
		const cuts = (config.discontinuities ?? [])
			.filter((d) => d > t0 && d < t1)
			.sort((a, b) => a - b);
		const pieces: [number, number][] = [];
		let lo = t0;
		for (const d of cuts) {
			pieces.push([lo, d - dt]);
			lo = d + dt;
		}
		pieces.push([lo, t1]);
		const smooth = config.useSmoothing ?? true;
		this.points = [];
		for (const [a, b] of pieces) {
			const n = Math.max(2, Math.ceil((b - a) / this.tRange[2]) + 1);
			const samples: Vec3[] = [];
			for (let i = 0; i < n; i++) {
				const p = tFunc(a + ((b - a) * i) / (n - 1));
				if (p.every(Number.isFinite)) samples.push(p);
			}
			if (samples.length < 2) continue;
			const piece = new VMobject();
			if (smooth) piece.setPointsSmoothly(samples);
			else piece.setPointsAsCorners(samples);
			this.points.push(...piece.points);
		}
	}

	getPointFromFunction(t: number): Vec3 {
		return this.tFunc(t);
	}
}

/** Graph of y = f(x) in raw scene coordinates; use Axes.getGraph for graphs on axes. */
export class FunctionGraph extends ParametricCurve {
	func: (x: number) => number;

	constructor(
		func: (x: number) => number,
		config: ParametricConfig & { xRange?: [number, number, number?] } = {},
	) {
		const xr = config.xRange ?? [-7, 7, 0.05];
		super((t) => [t, func(t), 0], { ...config, tRange: xr });
		this.func = func;
	}
}
