// Number lines, axes and planes (after manimlib/mobject/number_line.py and
// coordinate_systems.py).

import {
	BLUE_D,
	DEFAULT_LIGHT_COLOR,
	DOWN,
	LEFT,
	MED_SMALL_BUFF,
	ORIGIN,
	RIGHT,
	SMALL_BUFF,
	UP,
	YELLOW,
} from "../constants";
import type { Color } from "../utils/color";
import {
	type Vec3,
	add,
	angleOfVector,
	arange,
	copyVec,
	lerp,
	lerpVec,
	mul,
	norm,
	rotateVector,
	sub,
} from "../utils/vec";
import { type ParametricConfig, ParametricCurve } from "./functions";
import { ArrowTip, DashedLine, Line, Polygon } from "./geometry";
import type { Mobject } from "./mobject";
import { DecimalNumber, Tex } from "./tex";
import { VGroup, type VMobject, type VMobjectConfig } from "./vmobject";

export type RangeSpec = [number, number, number?];

export interface NumberLineConfig extends VMobjectConfig {
	xRange?: RangeSpec;
	/** Length of the line; overrides unitSize. */
	width?: number;
	unitSize?: number;
	includeTicks?: boolean;
	tickSize?: number;
	longerTickMultiple?: number;
	numbersWithElongatedTicks?: number[];
	includeNumbers?: boolean;
	numbersToExclude?: number[];
	numDecimalPlaces?: number;
	fontSize?: number;
	lineToNumberDirection?: Vec3;
	lineToNumberBuff?: number;
	includeTip?: boolean;
	tipLength?: number;
}

export class NumberLine extends Line {
	xMin: number;
	xMax: number;
	xStep: number;
	ticks: VGroup;
	numbers: VGroup;
	tipMob?: ArrowTip;
	cfg: NumberLineConfig;

	constructor(config: NumberLineConfig = {}) {
		const [xMin, xMax, step] = config.xRange ?? [-8, 8, 1];
		const unit = config.width
			? config.width / (xMax - xMin)
			: (config.unitSize ?? 1);
		super([xMin * unit, 0, 0], [xMax * unit, 0, 0], {
			color: DEFAULT_LIGHT_COLOR,
			strokeWidth: 2,
			...config,
		});
		this.cfg = config;
		this.xMin = xMin;
		this.xMax = xMax;
		this.xStep = step ?? 1;
		this.center();
		this.ticks = new VGroup();
		this.numbers = new VGroup();
		if (config.includeTicks ?? true) {
			this.addTicks();
		}
		if (config.includeTip) {
			const l = config.tipLength ?? 0.25;
			this.tipMob = new ArrowTip({
				length: l,
				width: l,
				color: this.strokeColor,
			});
			this.tipMob.shift(this.getEnd());
			this.add(this.tipMob);
		}
		if (config.includeNumbers) this.addNumbers();
	}

	getTickRange(): number[] {
		// Ticks at multiples of the step from 0, as manim does when 0 is in range.
		const s = this.xStep;
		const first = Math.ceil(this.xMin / s - 1e-9) * s;
		return arange(first, this.xMax + s / 2, s).filter(
			(x) => x <= this.xMax + 1e-9,
		);
	}

	addTicks(): this {
		const size = this.cfg.tickSize ?? 0.1;
		const longer = this.cfg.longerTickMultiple ?? 1.5;
		const elongated = this.cfg.numbersWithElongatedTicks ?? [];
		for (const x of this.getTickRange()) {
			const s = elongated.some((e) => Math.abs(e - x) < 1e-9)
				? size * longer
				: size;
			this.ticks.add(this.getTick(x, s));
		}
		this.add(this.ticks);
		return this;
	}

	getTick(x: number, size = 0.1): Line {
		const p = this.n2p(x);
		const n = rotateVector(this.getUnitDirection(), Math.PI / 2);
		const tick = new Line(add(p, mul(n, size)), add(p, mul(n, -size)), {
			strokeWidth: this.strokeWidth,
			color: this.strokeColor,
		});
		return tick;
	}

	getUnitDirection(): Vec3 {
		const v = sub(this.points[this.points.length - 1], this.points[0]);
		const n = norm(v);
		return n === 0 ? RIGHT : mul(v, 1 / n);
	}

	/** Point on the line for the number x (manim's number_to_point). */
	n2p(x: number): Vec3 {
		const a = this.points[0];
		const b = this.points[this.points.length - 1];
		return lerpVec(a, b, (x - this.xMin) / (this.xMax - this.xMin));
	}
	numberToPoint(x: number): Vec3 {
		return this.n2p(x);
	}

	/** Number at the projection of `p` onto the line. */
	p2n(p: Vec3): number {
		const a = this.points[0];
		const b = this.points[this.points.length - 1];
		const v = sub(b, a);
		const t =
			((p[0] - a[0]) * v[0] + (p[1] - a[1]) * v[1] + (p[2] - a[2]) * v[2]) /
			(v[0] ** 2 + v[1] ** 2 + v[2] ** 2);
		return lerp(this.xMin, this.xMax, t);
	}
	pointToNumber(p: Vec3): number {
		return this.p2n(p);
	}

	getUnitSize(): number {
		return norm(sub(this.n2p(1), this.n2p(0)));
	}

	getNumberMobject(
		x: number,
		opts: {
			direction?: Vec3;
			buff?: number;
			fontSize?: number;
			numDecimalPlaces?: number;
		} = {},
	): DecimalNumber {
		const num = new DecimalNumber(x, {
			numDecimalPlaces: opts.numDecimalPlaces ?? this.cfg.numDecimalPlaces ?? 0,
			fontSize: opts.fontSize ?? this.cfg.fontSize ?? 30,
		});
		num.nextTo(
			this.n2p(x),
			opts.direction ?? this.cfg.lineToNumberDirection ?? DOWN,
			{
				buff: opts.buff ?? this.cfg.lineToNumberBuff ?? MED_SMALL_BUFF,
			},
		);
		return num;
	}

	addNumbers(
		xValues?: number[],
		opts: {
			excluding?: number[];
			fontSize?: number;
			numDecimalPlaces?: number;
			direction?: Vec3;
		} = {},
	): VGroup {
		const exclude = opts.excluding ?? this.cfg.numbersToExclude ?? [];
		const xs = (xValues ?? this.getTickRange()).filter(
			(x) => !exclude.some((e) => Math.abs(e - x) < 1e-9),
		);
		const nums = new VGroup();
		for (const x of xs) nums.add(this.getNumberMobject(x, opts));
		this.numbers = nums;
		this.add(nums);
		return nums;
	}
}

/** Number line with numbers, as manim's UnitInterval for [0, 1]. */
export class UnitInterval extends NumberLine {
	constructor(config: NumberLineConfig = {}) {
		super({
			xRange: [0, 1, 0.1],
			unitSize: 10,
			numbersWithElongatedTicks: [0, 1],
			numDecimalPlaces: 1,
			...config,
		});
	}
}

export interface AxesConfig extends VMobjectConfig {
	xRange?: RangeSpec;
	yRange?: RangeSpec;
	width?: number;
	height?: number;
	unitSize?: number;
	axisConfig?: NumberLineConfig;
	xAxisConfig?: NumberLineConfig;
	yAxisConfig?: NumberLineConfig;
}

export interface GraphConfig extends ParametricConfig {
	xRange?: RangeSpec;
	/** Clip the drawn curve to the axes' box (an extension: manim leaves this to the user). */
	clipToAxes?: boolean;
}

export class Axes extends VGroup {
	xAxis: NumberLine;
	yAxis: NumberLine;
	axes: VGroup;
	xRange: [number, number, number];
	yRange: [number, number, number];

	constructor(config: AxesConfig = {}) {
		super();
		const xr = config.xRange ?? [-8, 8, 1];
		const yr = config.yRange ?? [-4, 4, 1];
		this.xRange = [xr[0], xr[1], xr[2] ?? 1];
		this.yRange = [yr[0], yr[1], yr[2] ?? 1];
		const common = {
			...config.axisConfig,
			unitSize: config.unitSize ?? config.axisConfig?.unitSize,
		};
		this.xAxis = this.createAxis(
			this.xRange,
			{ ...common, ...config.xAxisConfig },
			config.width,
		);
		this.yAxis = this.createAxis(
			this.yRange,
			{ lineToNumberDirection: LEFT, ...common, ...config.yAxisConfig },
			config.height,
		);
		this.yAxis.rotate(Math.PI / 2, { aboutPoint: ORIGIN });
		// Rotating turned the y labels too; turn each back upright about its own centre.
		for (const n of this.yAxis.numbers.submobjects) {
			n.rotate(-Math.PI / 2);
			const x = this.yAxis.p2n(n.getCenter());
			n.nextTo(
				this.yAxis.n2p(x),
				this.yAxis.cfg.lineToNumberDirection ?? LEFT,
				{ buff: this.yAxis.cfg.lineToNumberBuff ?? MED_SMALL_BUFF },
			);
		}
		this.axes = new VGroup(this.xAxis, this.yAxis);
		this.add(...this.axes.submobjects);
		this.center();
	}

	protected createAxis(
		range: [number, number, number],
		config: NumberLineConfig,
		length?: number,
	): NumberLine {
		const axis = new NumberLine({ ...config, xRange: range, width: length });
		axis.shift(mul(axis.n2p(0), -1));
		return axis;
	}

	/** Scene point of coordinates (x, y) (manim's coords_to_point). */
	c2p(x: number, y: number): Vec3 {
		const o = this.getOrigin();
		const px = sub(this.xAxis.n2p(x), o);
		const py = sub(this.yAxis.n2p(y), o);
		return add(o, add(px, py));
	}
	coordsToPoint(x: number, y: number): Vec3 {
		return this.c2p(x, y);
	}

	/** Coordinates of a scene point (manim's point_to_coords). */
	p2c(p: Vec3): [number, number] {
		return [this.xAxis.p2n(p), this.yAxis.p2n(p)];
	}
	pointToCoords(p: Vec3): [number, number] {
		return this.p2c(p);
	}

	/** Scene point of the coordinates (0, 0), where the axes would cross. */
	getOrigin(): Vec3 {
		// x axis point for 0 has the right x; y axis point for 0 has the right y.
		const px = this.xAxis.n2p(0);
		const py = this.yAxis.n2p(0);
		return [py[0], px[1], 0];
	}

	getXUnitSize(): number {
		return this.xAxis.getUnitSize();
	}
	getYUnitSize(): number {
		return this.yAxis.getUnitSize();
	}

	/** Graph of y = f(x) on these axes. */
	getGraph(
		fn: (x: number) => number,
		config: GraphConfig = {},
	): ParametricCurve & { func: (x: number) => number; clipBox?: [Vec3, Vec3] } {
		const [x0, x1, step] = config.xRange ?? this.xRange;
		const graph = new ParametricCurve((t) => this.c2p(t, fn(t)), {
			color: YELLOW,
			...config,
			tRange: [x0, x1, step ?? (this.xRange[1] - this.xRange[0]) / 200],
		}) as ParametricCurve & {
			func: (x: number) => number;
			clipBox?: [Vec3, Vec3];
		};
		graph.func = fn;
		if (config.clipToAxes) {
			const lo = this.c2p(this.xRange[0], this.yRange[0]);
			const hi = this.c2p(this.xRange[1], this.yRange[1]);
			graph.clipBox = [lo, hi];
		}
		return graph;
	}
	/** manim community's name for getGraph. */
	plot(fn: (x: number) => number, config: GraphConfig = {}) {
		return this.getGraph(fn, config);
	}

	getParametricCurve(
		fn: (t: number) => [number, number],
		config: ParametricConfig = {},
	): ParametricCurve {
		return new ParametricCurve((t) => {
			const [x, y] = fn(t);
			return this.c2p(x, y);
		}, config);
	}

	/** Point on the graph above x (manim's input_to_graph_point, i2gp). */
	i2gp(x: number, graph: { func: (x: number) => number }): Vec3 {
		return this.c2p(x, graph.func(x));
	}
	inputToGraphPoint(x: number, graph: { func: (x: number) => number }): Vec3 {
		return this.i2gp(x, graph);
	}

	angleOfTangent(
		x: number,
		graph: { func: (x: number) => number },
		dx = 1e-4,
	): number {
		return angleOfVector(sub(this.i2gp(x + dx, graph), this.i2gp(x, graph)));
	}

	slopeOfTangent(x: number, graph: { func: (x: number) => number }): number {
		return Math.tan(this.angleOfTangent(x, graph));
	}

	/** Label next to the graph at x, on the side the curve's normal points up to. */
	getGraphLabel(
		graph: ParametricCurve & { func: (x: number) => number },
		label: string | Mobject = "f(x)",
		opts: { x?: number; direction?: Vec3; buff?: number; color?: Color } = {},
	): Mobject {
		const mob = typeof label === "string" ? new Tex(label) : label;
		mob.setColor(opts.color ?? graph.getColor());
		const x = opts.x ?? this.xRange[1];
		const point = this.i2gp(x, graph);
		let dir = opts.direction;
		if (!dir) {
			const angle = this.angleOfTangent(x, graph);
			dir = rotateVector(RIGHT, angle + Math.PI / 2);
			if (dir[1] < 0) dir = mul(dir, -1);
		}
		mob.nextTo(point, dir, { buff: opts.buff ?? MED_SMALL_BUFF });
		mob.shiftOntoScreen();
		return mob;
	}

	/** Vertical line from the x axis up to a point (manim's get_v_line). */
	getVLine(
		point: Vec3,
		config: VMobjectConfig & { dashed?: boolean } = {},
	): Line {
		const foot: Vec3 = [point[0], this.c2p(0, 0)[1], 0];
		const cfg = { color: DEFAULT_LIGHT_COLOR, strokeWidth: 2, ...config };
		return (config.dashed ?? true)
			? new DashedLine(foot, point, cfg)
			: new Line(foot, point, cfg);
	}

	getHLine(
		point: Vec3,
		config: VMobjectConfig & { dashed?: boolean } = {},
	): Line {
		const foot: Vec3 = [this.c2p(0, 0)[0], point[1], 0];
		const cfg = { color: DEFAULT_LIGHT_COLOR, strokeWidth: 2, ...config };
		return (config.dashed ?? true)
			? new DashedLine(foot, point, cfg)
			: new Line(foot, point, cfg);
	}

	getVLineToGraph(
		x: number,
		graph: { func: (x: number) => number },
		config: VMobjectConfig & { dashed?: boolean } = {},
	): Line {
		return this.getVLine(this.i2gp(x, graph), config);
	}

	/** Filled region between the graph and the x axis over xRange. */
	getAreaUnderGraph(
		graph: { func: (x: number) => number },
		xRange?: [number, number],
		config: VMobjectConfig = {},
	): Polygon {
		const [a, b] = xRange ?? [this.xRange[0], this.xRange[1]];
		const n = 100;
		const top: Vec3[] = [];
		for (let i = 0; i <= n; i++) {
			const x = a + ((b - a) * i) / n;
			top.push(this.i2gp(x, graph));
		}
		const verts = [this.c2p(a, 0), ...top, this.c2p(b, 0)];
		return new Polygon(verts, {
			fillColor: BLUE_D,
			fillOpacity: 0.5,
			strokeWidth: 0,
			...config,
		});
	}

	/** Riemann sum rectangles of width dx under the graph. */
	getRiemannRectangles(
		graph: { func: (x: number) => number },
		opts: {
			xRange?: [number, number];
			dx?: number;
			inputSampleType?: "left" | "right" | "center";
			colors?: Color[];
			fillOpacity?: number;
			strokeWidth?: number;
		} = {},
	): VGroup {
		const [a, b] = opts.xRange ?? [this.xRange[0], this.xRange[1]];
		const dx = opts.dx ?? 0.1;
		const colors = opts.colors ?? [BLUE_D, "#83C167"];
		const rects = new VGroup();
		for (const x of arange(a, b - 1e-9, dx)) {
			const s =
				opts.inputSampleType === "right"
					? x + dx
					: opts.inputSampleType === "center"
						? x + dx / 2
						: x;
			const y = graph.func(s);
			const r = new Polygon(
				[
					this.c2p(x, 0),
					this.c2p(x + dx, 0),
					this.c2p(x + dx, y),
					this.c2p(x, y),
				],
				{
					fillOpacity: opts.fillOpacity ?? 0.7,
					strokeWidth: opts.strokeWidth ?? 1,
					strokeColor: "#000000",
				},
			);
			rects.add(r);
		}
		rects.setColorByGradient(...colors);
		for (const r of rects.submobjects) (r as VMobject).setStroke("#000000");
		return rects;
	}

	getAxisLabels(xLabel = "x", yLabel = "y"): VGroup {
		const xl = new Tex(xLabel);
		xl.nextTo(this.xAxis.getEnd(), RIGHT, { buff: SMALL_BUFF });
		const yl = new Tex(yLabel);
		yl.nextTo(this.yAxis.getEnd(), UP, { buff: SMALL_BUFF });
		return new VGroup(xl, yl);
	}

	/** Numbers along both axes. */
	addCoordinateLabels(
		opts: {
			xValues?: number[];
			yValues?: number[];
			excluding?: number[];
			fontSize?: number;
			numDecimalPlaces?: number;
		} = {},
	): VGroup {
		const excluding = opts.excluding ?? [0];
		const xn = this.xAxis.addNumbers(opts.xValues, {
			excluding,
			fontSize: opts.fontSize,
			numDecimalPlaces: opts.numDecimalPlaces,
		});
		const yn = new VGroup();
		const yAxis = this.yAxis;
		const ys = (opts.yValues ?? yAxis.getTickRange()).filter(
			(y) => !excluding.some((e) => Math.abs(e - y) < 1e-9),
		);
		for (const y of ys) {
			const num = new DecimalNumber(y, {
				numDecimalPlaces: opts.numDecimalPlaces ?? 0,
				fontSize: opts.fontSize ?? 30,
			});
			num.nextTo(yAxis.n2p(y), LEFT, { buff: MED_SMALL_BUFF });
			yn.add(num);
		}
		yAxis.numbers = yn;
		yAxis.add(yn);
		return new VGroup(xn, yn);
	}
}

/** Axes with a background grid of faint lines. */
export class NumberPlane extends Axes {
	backgroundLines: VGroup;

	constructor(
		config: AxesConfig & {
			backgroundLineStyle?: VMobjectConfig;
			fadedLineRatio?: number;
		} = {},
	) {
		super({
			xRange: [-8, 8, 1],
			yRange: [-4, 4, 1],
			axisConfig: {
				strokeColor: "#FFFFFF",
				strokeWidth: 2,
				includeTicks: false,
				...config.axisConfig,
			},
			...config,
		});
		const style = {
			strokeColor: BLUE_D,
			strokeWidth: 2,
			strokeOpacity: 1,
			...config.backgroundLineStyle,
		};
		const faded = { ...style, strokeWidth: 1, strokeOpacity: 0.5 };
		const ratio = config.fadedLineRatio ?? 4;
		this.backgroundLines = new VGroup();
		const [x0, x1, xs] = this.xRange;
		const [y0, y1, ys] = this.yRange;
		const addLines = (
			vals: number[],
			make: (v: number) => [Vec3, Vec3],
			step: number,
		) => {
			for (const v of vals) {
				const [a, b] = make(v);
				this.backgroundLines.add(new Line(a, b, style));
				for (let k = 1; k < ratio; k++) {
					const w = v + (k * step) / ratio;
					if (w > vals[vals.length - 1] + 1e-9) break;
					const [c, d] = make(w);
					this.backgroundLines.add(new Line(c, d, faded));
				}
			}
		};
		addLines(
			arange(x0, x1 + xs / 2, xs),
			(x) => [this.c2p(x, y0), this.c2p(x, y1)],
			xs,
		);
		addLines(
			arange(y0, y1 + ys / 2, ys),
			(y) => [this.c2p(x0, y), this.c2p(x1, y)],
			ys,
		);
		this.addToBack(this.backgroundLines);
	}
}
