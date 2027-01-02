// Plot specs and readouts for ScalingLab.astro, shared by the build and the browser.
import type { DataSeries, PlotSpec } from "../charts/dataPlot";
import {
	FITS,
	type FitName,
	WORKED_BUDGET,
	bestSplit,
	cheapestModel,
	dataPenalty,
	lifetime,
	loss,
	sizePenalty,
	smallestModel,
	tokensFor,
	tokensToReach,
} from "./scaling";

export interface LabState {
	mode: "budget" | "lifetime";
	fit: FitName;
	/** log10 of the training budget in FLOPs (budget mode). */
	logC: number;
	/** log10 of the parameters picked by the reader (budget mode). */
	logN: number;
	/** log10 of the tokens served (lifetime mode); below LOG_S_MIN + 0.01 means none. */
	logS: number;
}

export const HEIGHT = 300;
export const LOG_S_MIN = 10;

const UNITS: [number, string][] = [
	[1e12, "T"],
	[1e9, "B"],
	[1e6, "M"],
];
/** 6.81e9 → "6.8B". */
export function short(v: number): string {
	for (const [u, s] of UNITS)
		if (v >= u) return `${Number((v / u).toPrecision(v / u < 10 ? 2 : 3))}${s}`;
	return String(Math.round(v));
}
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
/** 5.74e21 → "5.7 × 10²¹". */
export function sci(v: number): string {
	let e = Math.floor(Math.log10(v));
	let m = (v / 10 ** e).toFixed(1);
	if (m === "10.0") {
		m = "1.0";
		e++;
	}
	const sup = [...String(e)].map((c) => SUP[Number(c)]).join("");
	return `${m} × 10${sup}`;
}

const grid = (from: number, to: number, count: number) =>
	Array.from(
		{ length: count + 1 },
		(_, i) => 10 ** (from + ((to - from) * i) / count),
	);
const sizes = {
	min: 0.1,
	max: 1000,
	log: true,
	ticks: [0.1, 1, 10, 100, 1000],
	label: "parameters N (billions)",
	short: "billion parameters",
};

export const servedTokens = (s: LabState) =>
	s.logS < LOG_S_MIN + 0.01 ? 0 : 10 ** s.logS;

/** The loss that lifetime mode holds fixed: the best the worked example's budget can reach. */
export function targetLoss(fit: FitName): number {
	const { n, d } = bestSplit(FITS[fit], WORKED_BUDGET);
	return loss(FITS[fit], n, d);
}

export function labSpec(s: LabState): PlotSpec {
	const f = FITS[s.fit];
	if (s.mode === "budget") {
		const c = 10 ** s.logC;
		const ns = grid(8, 12, 120);
		const n = 10 ** s.logN;
		const best = bestSplit(f, c);
		const sum = (m: number) =>
			sizePenalty(f, m) + dataPenalty(f, tokensFor(c, m));
		const curve = (g: (m: number) => number): [number, number][] =>
			ns.filter((m) => g(m) <= 1.5).map((m) => [m / 1e9, g(m)]);
		return {
			x: sizes,
			y: {
				min: 0,
				max: 1.5,
				ticks: [0, 0.5, 1, 1.5],
				label: "avoidable loss",
			},
			series: [
				{
					name: "too few parameters",
					points: curve((m) => sizePenalty(f, m)),
					tone: 1,
				},
				{
					name: "too few tokens",
					points: curve((m) => dataPenalty(f, tokensFor(c, m))),
					tone: 2,
				},
				{ name: "sum", points: curve(sum), tone: 3 },
				{
					name: "pick",
					points: [[n / 1e9, Math.min(1.5, sum(n))]],
					tone: 3,
					dots: true,
					quiet: true,
				},
			],
			refs: [{ x: best.n / 1e9, text: `best: ${short(best.n)}` }],
			height: HEIGHT,
		};
	}
	const l = targetLoss(s.fit);
	const served = servedTokens(s);
	const lo = Math.log10(smallestModel(f, l));
	const unit = 1e21;
	const top = 1e4;
	const curve = (g: (m: number) => number): [number, number][] =>
		grid(lo + 0.005, 11, 160)
			.map((m): [number, number] => [m / 1e9, g(m) / unit])
			.filter(([, v]) => v >= 0.1 && v <= top);
	const series: DataSeries[] = [
		{
			name: "training",
			points: curve((m) => 6 * m * tokensToReach(f, l, m)),
			tone: 1,
		},
	];
	if (served)
		series.push({
			name: "serving",
			points: curve((m) => 2 * m * served),
			tone: 2,
		});
	series.push({
		name: "both",
		points: curve((m) => lifetime(f, l, m, served)),
		tone: 3,
	});
	const cheap = cheapestModel(f, l, served);
	return {
		x: { ...sizes, min: 0.3, max: 100, ticks: [1, 10, 100] },
		y: {
			min: 0.1,
			max: top,
			log: true,
			ticks: [0.1, 1, 10, 100, 1000, 10000],
			label: "FLOPs (× 10²¹)",
		},
		series,
		refs: [{ x: cheap.n / 1e9, text: `cheapest: ${short(cheap.n)}` }],
		height: HEIGHT,
	};
}

/** Name and value of each readout box. */
export function labReadout(s: LabState): [string, string][] {
	const f = FITS[s.fit];
	const ratio = (r: number) =>
		r.toLocaleString("en-US", { maximumSignificantDigits: 2 });
	if (s.mode === "budget") {
		const c = 10 ** s.logC;
		const n = 10 ** s.logN;
		const d = tokensFor(c, n);
		const best = bestSplit(f, c);
		const l = loss(f, n, d);
		return [
			["tokens you can afford", short(d)],
			["tokens per parameter", ratio(d / n)],
			["predicted loss", l.toFixed(3)],
			["above the best split", (l - loss(f, best.n, best.d)).toFixed(3)],
			["best split", `${short(best.n)} on ${short(best.d)}`],
		];
	}
	const l = targetLoss(s.fit);
	const served = servedTokens(s);
	const base = bestSplit(f, WORKED_BUDGET);
	const cheap = cheapestModel(f, l, served);
	const before = lifetime(f, l, base.n, served);
	return [
		["cheapest model", short(cheap.n)],
		["its training tokens", short(cheap.d)],
		["tokens per parameter", ratio(cheap.d / cheap.n)],
		[
			"training FLOPs, against the best split",
			`${((6 * cheap.n * cheap.d) / WORKED_BUDGET).toFixed(1)}×`,
		],
		[
			"lifetime FLOPs saved",
			`${Math.max(0, Math.round(100 * (1 - cheap.total / before)))}%`,
		],
	];
}
