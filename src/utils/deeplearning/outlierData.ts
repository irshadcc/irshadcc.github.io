// Data and fits of OutlierBoundary.astro: two Gaussian clusters of 30 points (seeded) and extra
// points at a distance from them, separated by least squares, logistic and probit regression.

import { mulberry32, normals } from "../probtheory/probTheory";
import { type Data, fitGlm, leastSquares } from "./classification";

export type ExtraKind = "far" | "wrong";

export interface OutlierPoint {
	x: number;
	y: number;
	/** 1 = blue, 0 = orange. */
	t: 0 | 1;
	extra?: boolean;
}

/** Blue around (1.5, −0.6) and orange around (−0.6, 1.2), long axes along the diagonal. */
export const basePoints: OutlierPoint[] = (() => {
	const z = normals(mulberry32(2));
	return Array.from({ length: 60 }, (_, i) => {
		const t = i < 30 ? 1 : 0;
		const [along, across] = [1.1 * z(), 0.8 * z()];
		const [mx, my] = t ? [1.5, -0.6] : [-0.6, 1.2];
		return {
			x: mx + (along - across) / Math.SQRT2,
			y: my + (along + across) / Math.SQRT2,
			t,
		} as OutlierPoint;
	});
})();

/** Extra points: a tight group below the blue cluster, or one blue point among the orange. */
export function extraPoints(kind: ExtraKind, distance: number): OutlierPoint[] {
	if (kind === "wrong") {
		// Starts in the blue cluster and moves across the boundary into the orange region.
		return [{ x: 1 - 0.6 * distance, y: 0.2, t: 1, extra: true }];
	}
	return Array.from({ length: 8 }, (_, i) => ({
		x: 1.9 + 0.66 * distance + 0.35 * ((i % 4) - 1.5),
		y: -1 - 0.8 * distance + (i < 4 ? 0.25 : -0.25),
		t: 1,
		extra: true,
	}));
}

export interface OutlierFits {
	points: OutlierPoint[];
	/** Decision lines [c, a, b] with a x₁ + b x₂ + c > 0 for blue: LS, logistic, probit. */
	lines: { w: number[]; mistakes: number }[];
}

export function outlierFits(kind: ExtraKind, distance: number): OutlierFits {
	const points = [...basePoints, ...extraPoints(kind, distance)];
	const data: Data = {
		phi: points.map((p) => [1, p.x, p.y]),
		t: points.map((p) => p.t),
	};
	const ls = leastSquares(data);
	const ws = [
		[ls[0] - 0.5, ls[1], ls[2]],
		fitGlm(data, "logistic").w,
		fitGlm(data, "probit").w,
	];
	return {
		points,
		lines: ws.map((w) => ({
			w,
			mistakes: basePoints.filter(
				(p) => w[0] + w[1] * p.x + w[2] * p.y > 0 !== (p.t === 1),
			).length,
		})),
	};
}
