// Taylor polynomials of sin, cos, exp and ln(1 + x) about a centre a, and a manim-port scene
// that builds them up one degree at a time (used by TaylorSeries.astro).
//
// P_n(x) = sum_{k=0..n} c_k (x - a)^k with c_k = f^(k)(a) / k!. The derivatives are closed
// forms: sin^(k)(a) = sin(a + k pi/2), cos^(k)(a) = cos(a + k pi/2), exp^(k)(a) = e^a and, for
// f = ln(1 + x), f^(k)(a) = (-1)^(k-1) (k-1)! / (1 + a)^k for k >= 1.

import katex from "katex";
import {
	Axes,
	BLUE,
	type Construct,
	Create,
	DOWN,
	DashedLine,
	DecimalNumber,
	Dot,
	FadeIn,
	FadeOut,
	GREY_B,
	Line,
	RED,
	RIGHT,
	ReplacementTransform,
	type Scene,
	Tex,
	UP,
	VGroup,
	ValueTracker,
	WHITE,
	Write,
	YELLOW,
	alwaysRedraw,
	linear,
} from "../../lib/manim";

export type TaylorFn = "sin" | "cos" | "exp" | "log1p";

export interface TaylorSpec {
	/** LaTeX of f(x). */
	tex: string;
	/** Name in the function picker. */
	title: string;
	f: (x: number) => number;
	/** k-th derivative at a. */
	deriv: (k: number, a: number) => number;
	xRange: [number, number, number];
	yRange: [number, number, number];
	xLabels: number[];
	yLabels: number[];
	/** Allowed centres and the default highest degree. */
	centerRange: [number, number];
	maxDegree: number;
	/** Lowest x where f is defined (ln(1 + x) needs x > -1). */
	domainMin?: number;
}

export const TAYLOR_FUNCTIONS: Record<TaylorFn, TaylorSpec> = {
	sin: {
		tex: "\\sin x",
		title: "sin x",
		f: Math.sin,
		deriv: (k, a) => Math.sin(a + (k * Math.PI) / 2),
		xRange: [-7, 7, 1],
		yRange: [-2, 2, 1],
		xLabels: [-6, -4, -2, 2, 4, 6],
		yLabels: [-2, -1, 1, 2],
		centerRange: [-3, 3],
		maxDegree: 11,
	},
	cos: {
		tex: "\\cos x",
		title: "cos x",
		f: Math.cos,
		deriv: (k, a) => Math.cos(a + (k * Math.PI) / 2),
		xRange: [-7, 7, 1],
		yRange: [-2, 2, 1],
		xLabels: [-6, -4, -2, 2, 4, 6],
		yLabels: [-2, -1, 1, 2],
		centerRange: [-3, 3],
		maxDegree: 10,
	},
	exp: {
		tex: "e^{x}",
		title: "eˣ",
		f: Math.exp,
		deriv: (_k, a) => Math.exp(a),
		xRange: [-4, 3, 1],
		yRange: [-2, 8, 2],
		xLabels: [-4, -3, -2, -1, 1, 2, 3],
		yLabels: [2, 4, 6, 8],
		centerRange: [-2, 2],
		maxDegree: 6,
	},
	log1p: {
		tex: "\\ln(1 + x)",
		title: "ln(1 + x)",
		f: Math.log1p,
		deriv: (k, a) =>
			k === 0
				? Math.log1p(a)
				: ((-1) ** (k - 1) * factorial(k - 1)) / (1 + a) ** k,
		xRange: [-1, 4, 1],
		yRange: [-3, 2, 1],
		xLabels: [-1, 1, 2, 3, 4],
		yLabels: [-3, -2, -1, 1, 2],
		centerRange: [-0.5, 2],
		maxDegree: 8,
		domainMin: -1,
	},
};

export function factorial(n: number): number {
	let r = 1;
	for (let i = 2; i <= n; i++) r *= i;
	return r;
}

/** Coefficients c_0 .. c_n of the Taylor polynomial, with tiny round-off zeros set to 0. */
export function taylorCoefficients(
	fn: TaylorFn,
	a: number,
	n: number,
): number[] {
	const spec = TAYLOR_FUNCTIONS[fn];
	return Array.from({ length: n + 1 }, (_, k) => {
		const c = spec.deriv(k, a) / factorial(k);
		return Math.abs(c) < 1e-12 ? 0 : c;
	});
}

/** Evaluate sum c_k (x - a)^k by Horner's rule. */
export function evalPoly(coeffs: number[], a: number, x: number): number {
	let y = 0;
	for (let k = coeffs.length - 1; k >= 0; k--) y = y * (x - a) + coeffs[k];
	return y;
}

/** Number to at most 3 significant figures, without trailing zeros. */
export function fmt(v: number): string {
	if (v === 0) return "0";
	const s = Number(v.toPrecision(3)).toString();
	return s.includes("e")
		? v.toExponential(2).replace(/e([+-]\d+)/, "\\times 10^{$1}")
		: s;
}

/** LaTeX of (x - a)^k, or of x^k when a = 0. */
function power(a: number, k: number): string {
	const base = a === 0 ? "x" : `(x ${a > 0 ? "-" : "+"} ${fmt(Math.abs(a))})`;
	if (k === 0) return "";
	return k === 1 ? base : `${base}^{${k}}`;
}

/**
 * LaTeX of P_n(x). About 0, sin, cos and exp show exact fractions x^k / k! and ln(1 + x)
 * shows x^k / k; elsewhere coefficients are rounded to 3 significant figures.
 */
export function polyTex(fn: TaylorFn, a: number, n: number, lines = 1): string {
	const coeffs = taylorCoefficients(fn, a, n);
	const exact = a === 0;
	const terms: string[] = [];
	coeffs.forEach((c, k) => {
		if (c === 0) return;
		const sign = c < 0 ? "-" : "+";
		let body: string;
		if (exact && fn !== "log1p") {
			// |f^(k)(0)| = 1 for sin, cos and exp.
			body = k === 0 ? "1" : k === 1 ? "x" : `\\frac{x^{${k}}}{${k}!}`;
		} else if (exact && fn === "log1p") {
			body = k === 1 ? "x" : `\\frac{x^{${k}}}{${k}}`;
		} else {
			const mag = fmt(Math.abs(c));
			const p = power(a, k);
			body = k === 0 ? mag : mag === "1" ? p : `${mag}\\,${p}`;
		}
		terms.push(
			terms.length === 0
				? sign === "-"
					? `-${body}`
					: body
				: `${sign} ${body}`,
		);
	});
	if (lines < 2 || terms.length < 4)
		return `P_{${n}}(x) = ${terms.length ? terms.join(" ") : "0"}`;
	// Two lines: break after half the terms; "{}" keeps the binary-operator spacing of the
	// sign that starts the second line.
	const cut = Math.ceil(terms.length / 2);
	return `\\begin{aligned} P_{${n}}(x) &= ${terms.slice(0, cut).join(" ")} \\\\ &\\quad {} ${terms.slice(cut).join(" ")} \\end{aligned}`;
}

/** Inline KaTeX for captions. */
const m = (tex: string) => katex.renderToString(tex, { throwOnError: false });

const ordinal = (k: number) =>
	k === 1 ? "first" : k === 2 ? "second" : k === 3 ? "third" : `${k}th`;

export interface TaylorOptions {
	fn: TaylorFn;
	center: number;
	maxDegree: number;
}

/** Degrees at which the polynomial changes (non-zero coefficient), after degree 0. */
export function stepDegrees(
	fn: TaylorFn,
	a: number,
	maxDegree: number,
): number[] {
	const c = taylorCoefficients(fn, a, maxDegree);
	return c.map((v, k) => (k > 0 && v !== 0 ? k : -1)).filter((k) => k > 0);
}

/**
 * Last x (moving right from a, in steps of 0.01) where both f and P_N stay inside the plot,
 * so the error sweep ends on screen.
 */
export function sweepEnd(fn: TaylorFn, a: number, n: number): number {
	const spec = TAYLOR_FUNCTIONS[fn];
	const coeffs = taylorCoefficients(fn, a, n);
	const [y0, y1] = spec.yRange;
	let x = a;
	const xmax = spec.xRange[1] - 0.2;
	while (x + 0.01 <= xmax) {
		const nx = x + 0.01;
		const p = evalPoly(coeffs, a, nx);
		const f = spec.f(nx);
		if (p < y0 || p > y1 || f < y0 || f > y1) break;
		x = nx;
	}
	return x;
}

export function taylorConstruct(opts: TaylorOptions): Construct {
	const spec = TAYLOR_FUNCTIONS[opts.fn];
	const a = opts.center;
	const N = opts.maxDegree;
	return (scene: Scene) => {
		const axes = new Axes({
			xRange: spec.xRange,
			yRange: spec.yRange,
			width: 12.4,
			height: 5.6,
			axisConfig: { strokeWidth: 2, tickSize: 0.06 },
		});
		axes.shift([0, -0.75, 0]);
		axes.addCoordinateLabels({
			xValues: spec.xLabels,
			yValues: spec.yLabels,
			fontSize: 22,
		});

		const [x0, x1] = spec.xRange;
		const graphStep = (x1 - x0) / 400;
		const fMin = spec.domainMin !== undefined ? spec.domainMin + 0.005 : x0;
		const fGraph = axes.getGraph(spec.f, {
			xRange: [fMin, x1, graphStep],
			color: BLUE,
			strokeWidth: 5,
			clipToAxes: true,
		});
		const fLabel = new Tex(`f(x) = ${spec.tex}`, { fontSize: 34, color: BLUE });
		fLabel.toCorner([1, 1, 0], 0.35);

		scene.play(new Create(axes, { runTime: 1.2 }), new FadeIn(fLabel), {
			label: `The function to approximate: ${m(`f(x) = ${spec.tex}`)}.`,
		});
		scene.play(new Create(fGraph, { runTime: 1.5 }));

		// The centre.
		const fa = spec.f(a);
		const centerDot = new Dot(axes.c2p(a, fa), { color: WHITE, radius: 0.09 });
		const centerLine = new DashedLine(axes.c2p(a, 0), axes.c2p(a, fa), {
			color: GREY_B,
			strokeWidth: 2,
		});
		const aLabel = new Tex(`a = ${fmt(a)}`, { fontSize: 28, color: WHITE });
		// Under the tick labels (above the axis when f(a) < 0), starting just right of a so it
		// clears the y axis.
		const below = fa >= 0;
		aLabel.nextTo(axes.c2p(a, 0), below ? DOWN : UP, {
			buff: below ? 0.6 : 0.15,
		});
		aLabel.shift([aLabel.getWidth() / 2 + 0.08, 0, 0]);
		scene.play(
			new Create(centerLine),
			new FadeIn(centerDot, { scale: 0.5 }),
			new FadeIn(aLabel),
			{
				label: `Expand about ${m(`a = ${fmt(a)}`)}: each polynomial will match ${m("f")} and its first ${m("n")} derivatives there.`,
			},
		);

		// Degree 0.
		const coeffs = taylorCoefficients(opts.fn, a, N);
		const polyGraph = (n: number) =>
			axes.getGraph((x) => evalPoly(coeffs.slice(0, n + 1), a, x), {
				xRange: [x0, x1, graphStep],
				color: YELLOW,
				strokeWidth: 4,
				clipToAxes: true,
			});
		const formula = (n: number) => {
			const maxWidth = scene.frameWidth - fLabel.getWidth() - 1.2;
			let t = new Tex(polyTex(opts.fn, a, n), { fontSize: 36, color: YELLOW });
			// Too wide for one line: wrap onto two rather than shrink it unreadably.
			if (t.getWidth() > maxWidth * 1.15)
				t = new Tex(polyTex(opts.fn, a, n, 2), { fontSize: 32, color: YELLOW });
			// Shrink first (scaling is about the centre), then place in the corner.
			t.setMaxWidth(maxWidth);
			t.toCorner([-1, 1, 0], 0.35);
			return t;
		};
		let poly = polyGraph(0);
		let tex = formula(0);
		scene.play(new Create(poly), new Write(tex), {
			label: `Degree 0: the constant ${m(`P_0(x) = f(a) = ${fmt(fa)}`)} matches the value at ${m("a")} and nothing else.`,
		});
		scene.bringToFront(centerDot);

		// Higher degrees, skipping the ones whose coefficient is zero.
		const degrees = stepDegrees(opts.fn, a, N);
		let prev = 0;
		for (const n of degrees) {
			const skipped = n - prev - 1;
			const note =
				skipped > 0
					? ` (the ${m(`x^{${prev + 1}}`)}${skipped > 1 ? " to " + m(`x^{${n - 1}}`) : ""} coefficient${skipped > 1 ? "s are" : " is"} 0)`
					: "";
			const nextPoly = polyGraph(n);
			const nextTex = formula(n);
			scene.play(
				new ReplacementTransform(poly, nextPoly),
				new ReplacementTransform(tex, nextTex),
				{
					runTime: 1.4,
					label: `Degree ${n}${note}: add ${m(`\\tfrac{f^{(${n})}(a)}{${n}!}(x-a)^{${n}} = ${fmt(coeffs[n])}\\,${power(a, n) || "1"}`)}, so the ${ordinal(n)} derivative matches too.`,
				},
			);
			scene.bringToFront(centerDot);
			poly = nextPoly;
			tex = nextTex;
			prev = n;
		}
		const last = prev;

		// Error sweep: move x away from a and read |f(x) - P_N(x)|.
		const pN = (x: number) => evalPoly(coeffs.slice(0, last + 1), a, x);
		const tracker = new ValueTracker(a);
		const end = sweepEnd(opts.fn, a, last);
		const errLine = alwaysRedraw(() => {
			const x = tracker.getValue();
			return new Line(axes.c2p(x, spec.f(x)), axes.c2p(x, pN(x)), {
				color: RED,
				strokeWidth: 6,
			});
		});
		const dots = alwaysRedraw(() => {
			const x = tracker.getValue();
			return new VGroup(
				new Dot(axes.c2p(x, spec.f(x)), { color: BLUE, radius: 0.07 }),
				new Dot(axes.c2p(x, pN(x)), { color: YELLOW, radius: 0.07 }),
			);
		});
		const errText = new Tex(`|f(x) - P_{${last}}(x)| =`, {
			fontSize: 30,
			color: RED,
		});
		errText.nextTo(fLabel, DOWN, { buff: 0.3, alignedEdge: RIGHT });
		errText.shift([-1.5, 0, 0]);
		const errValue = new DecimalNumber(0, {
			numDecimalPlaces: 4,
			fontSize: 30,
			color: RED,
		});
		errValue.addUpdater((d) => {
			const x = tracker.getValue();
			(d as DecimalNumber).setValue(Math.abs(spec.f(x) - pN(x)));
			d.nextTo(errText, RIGHT, { buff: 0.15 });
		});
		scene.add(tracker);
		scene.play(
			new FadeIn(errText),
			new FadeIn(errValue),
			new FadeIn(dots),
			new FadeIn(errLine),
			{
				runTime: 0.6,
				label: `How good is ${m(`P_{${last}}`)}? Measure the gap ${m(`|f(x) - P_{${last}}(x)|`)} at a moving ${m("x")}.`,
			},
		);
		const radiusNote =
			opts.fn === "log1p"
				? ` For ${m("\\ln(1+x)")} the series only converges for ${m(`|x - a| < 1 + a = ${fmt(1 + a)}`)}.`
				: "";
		scene.play(tracker.animate.setValue(end), {
			runTime: 3,
			rateFunc: linear,
			label: `Near ${m("a")} the gap is tiny; it grows like ${m(`|x-a|^{${last + 1}}`)} as ${m("x")} moves away.${radiusNote}`,
		});
		scene.wait(1);
	};
}
