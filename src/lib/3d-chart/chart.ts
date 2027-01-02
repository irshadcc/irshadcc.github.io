// SurfaceChart: an interactive WebGL2 surface plot of a Heightfield.
//
// Drawing: the surface is shaded by a colour map of its height with diffuse + specular light,
// a wireframe of every `stride`-th grid line is drawn over it in a lighter tint, and optional
// iso-height contours and a bounding box are added. A walker (a ball sitting on the surface)
// can be moved along the surface, leaving a trail, or rolled downhill by gradient descent with
// momentum.
//
// Interaction (all can be driven from code too):
//   drag                  orbit          shift / right drag   pan
//   ctrl + wheel, pinch   zoom           wheel when focused   zoom
//   hover                 read a point   click                drop the walker there
//   W A S D / arrows      walk           Q / E                turn the camera
//   + / -                 zoom           F                    camera follows the walker
//   G                     roll downhill  C                    clear the trail
//   R / double-click      reset the view
// A plain wheel scrolls the page unless the chart has focus (click it first), so a figure in
// a long post does not trap the scroll.

import {
	OrbitCamera,
	type Ray,
	type View,
	pickSurface,
	rayFromNdc,
} from "./camera";
import { type ColormapName, colormapTexels, hexToRgb } from "./colormap";
import type { Heightfield } from "./heightfield";
import { type Mat4, type Vec3, clamp, length } from "./math";
import { type SurfaceMesh, type WorldMap, buildMesh, worldMap } from "./mesh";
import {
	FLAT_FS,
	FLAT_VS,
	LINES_FS,
	LINES_VS,
	POINTS_FS,
	POINTS_VS,
	SURFACE_FS,
	SURFACE_VS,
} from "./shaders";

export interface SurfacePoint {
	x: number;
	y: number;
	z: number;
}

export interface WalkerState extends SurfacePoint {
	/** (∂z/∂x, ∂z/∂y) at the walker. */
	gradient: [number, number];
	/** Gradient-descent iterations run since the last descend(), or 0. */
	iterations: number;
	descending: boolean;
}

export interface WireframeOptions {
	/** Draw every stride-th grid line. */
	stride?: number;
	/** Line opacity. */
	alpha?: number;
	/** How far the line colour is pushed from the colour map towards `tint` (0–1). */
	mix?: number;
	/** CSS hex colour the lines are tinted towards. */
	tint?: string;
}

export interface DescentOptions {
	/** Step size, in world units per unit of world slope. */
	lr?: number;
	/** Momentum coefficient μ in v ← μ v − lr ∇. */
	momentum?: number;
	/** Largest step per iteration, world units. */
	maxStep?: number;
	/** Stop after this many iterations. */
	maxIterations?: number;
	/** Iterations per animation frame. */
	perFrame?: number;
}

export interface SurfaceChartOptions {
	colormap?: ColormapName | string[];
	/** World height of the highest point; the ground spans 2 along its longer side. */
	heightScale?: number;
	/** Wireframe over the surface; false to hide. */
	wireframe?: boolean | WireframeOptions;
	/** Number of iso-height contour lines (0 = none). */
	contours?: number;
	/** Surface opacity (1 = opaque). */
	opacity?: number;
	/** CSS hex background, or null for transparent. */
	background?: string | null;
	/** Draw the bounding box. */
	box?: boolean;
	boxColor?: string;
	/** Initial view; angles in degrees. */
	view?: Partial<Omit<View, "target">>;
	/** Spin the camera at this many degrees per second until the reader touches it. */
	autoRotate?: number;
	/** Initial walker position in data coordinates, or false for none until a click. */
	walker?: { x: number; y: number } | false;
	walkerColor?: string;
	/** Trail colour (default red #e0201b), drawn as a solid line. */
	trailColor?: string;
	/** A line drawn on the surface through these (x, y) points, e.g. a constraint. */
	path?: [number, number][];
	pathColor?: string;
	/** Balls fixed to the surface at these (x, y) points. */
	marks?: { x: number; y: number; color?: string }[];
	/** Walking speed, world units per second. */
	walkSpeed?: number;
	/** Camera target follows the walker. */
	follow?: boolean;
	/** Ring on the surface under the pointer. */
	hoverRing?: boolean;
	ringColor?: string;
	keyboard?: boolean;
	/** Largest device-pixel ratio to render at. */
	maxPixelRatio?: number;
	descent?: DescentOptions;
	onHover?: (p: SurfacePoint | null) => void;
	onWalk?: (w: WalkerState) => void;
	onDescentEnd?: (w: WalkerState) => void;
	/** Called after follow mode is turned on or off (also by the F key). */
	onFollowChange?: (follow: boolean) => void;
}

const DEFAULT_VIEW = { yaw: -30, pitch: 34, distance: 4.2 };
const DEFAULT_DESCENT: Required<DescentOptions> = {
	lr: 0.03,
	momentum: 0.9,
	maxStep: 0.02,
	maxIterations: 3000,
	perFrame: 3,
};

interface Prog {
	program: WebGLProgram;
	u: Record<string, WebGLUniformLocation | null>;
}

const WALKER_RADIUS = 0.04;
// The trail is a run of flat, overlapping discs spaced well under their radius, so it reads
// as one solid line of even width.
const TRAIL_RADIUS = 0.008;
const TRAIL_SPACING = 0.003;
const PATH_RADIUS = 0.011;
const MAX_TRAIL = 12000;

export class SurfaceChart {
	readonly canvas: HTMLCanvasElement;
	private gl: WebGL2RenderingContext;
	private opts: SurfaceChartOptions;
	private hf!: Heightfield;
	private map!: WorldMap;
	private mesh!: SurfaceMesh;
	private camera: OrbitCamera;
	private initialView: View;

	private surfaceProg: Prog;
	private linesProg: Prog;
	private flatProg: Prog;
	private pointsProg: Prog;
	private surfaceVao: WebGLVertexArrayObject;
	private linesVao: WebGLVertexArrayObject;
	private boxVao: WebGLVertexArrayObject;
	private pointsVao: WebGLVertexArrayObject;
	private buffers: Record<string, WebGLBuffer> = {};
	private cmapTex: WebGLTexture;
	private triCount = 0;
	private lineCount = 0;

	private viewProj: Mat4 = new Float32Array(16);
	private frameReq = 0;
	private lastTime = 0;
	private hover: SurfacePoint | null = null;
	private walker: { x: number; y: number } | null = null;
	private trail: Vec3[] = [];
	private follow: boolean;
	private autoRotate: number;
	private keys = new Set<string>();
	private descent: {
		vx: number;
		vz: number;
		it: number;
		best: number;
		sinceBest: number;
		opts: Required<DescentOptions>;
	} | null = null;
	private iterations = 0;
	private pointers = new Map<number, { x: number; y: number }>();
	private drag: {
		x: number;
		y: number;
		moved: number;
		pan: boolean;
		t: number;
	} | null = null;
	private pinch = 0;
	private resizeObs: ResizeObserver;
	private visible = true;
	private intersectObs: IntersectionObserver | null = null;
	private disposers: (() => void)[] = [];

	constructor(
		canvas: HTMLCanvasElement,
		data: Heightfield,
		opts: SurfaceChartOptions = {},
	) {
		this.canvas = canvas;
		this.opts = opts;
		const gl = canvas.getContext("webgl2", {
			antialias: true,
			premultipliedAlpha: false,
		});
		if (!gl) throw new Error("WebGL2 is not available");
		this.gl = gl;

		this.surfaceProg = this.makeProgram(SURFACE_VS, SURFACE_FS, [
			"aPos",
			"aNormal",
			"aT",
		]);
		this.linesProg = this.makeProgram(LINES_VS, LINES_FS, [
			"aPos",
			"aNormal",
			"aT",
		]);
		this.flatProg = this.makeProgram(FLAT_VS, FLAT_FS, ["aPos"]);
		this.pointsProg = this.makeProgram(POINTS_VS, POINTS_FS, ["aPos", "aFade"]);

		this.surfaceVao = this.must(gl.createVertexArray());
		this.linesVao = this.must(gl.createVertexArray());
		this.boxVao = this.must(gl.createVertexArray());
		this.pointsVao = this.must(gl.createVertexArray());
		for (const name of ["pos", "normal", "t", "tri", "line", "box", "points"]) {
			this.buffers[name] = this.must(gl.createBuffer());
		}
		this.setupVaos();

		this.cmapTex = this.must(gl.createTexture());
		this.setColormap(opts.colormap ?? "viridis");

		const view = { ...DEFAULT_VIEW, ...opts.view };
		this.initialView = { ...view, target: [0, 0, 0] };
		this.camera = new OrbitCamera(this.initialView);
		this.follow = opts.follow ?? false;
		this.autoRotate = opts.autoRotate ?? 0;

		this.setData(data);
		if (opts.walker) this.setWalker(opts.walker.x, opts.walker.y);

		this.bindEvents();
		this.resizeObs = new ResizeObserver(() => this.requestRender());
		this.resizeObs.observe(canvas);
		if (typeof IntersectionObserver !== "undefined") {
			this.intersectObs = new IntersectionObserver((entries) => {
				this.visible = entries.some((e) => e.isIntersecting);
				if (this.visible) this.requestRender();
			});
			this.intersectObs.observe(canvas);
		}
		this.requestRender();
	}

	// ---------------------------------------------------------------- public API

	/** Replace the surface. The walker keeps its data coordinates, clamped to the new domain. */
	setData(hf: Heightfield): void {
		const gl = this.gl;
		this.hf = hf;
		this.map = worldMap(hf, this.opts.heightScale ?? 0.7);
		this.mesh = buildMesh(hf, this.map, this.wireOpts().stride);
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.pos);
		gl.bufferData(gl.ARRAY_BUFFER, this.mesh.positions, gl.STATIC_DRAW);
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.normal);
		gl.bufferData(gl.ARRAY_BUFFER, this.mesh.normals, gl.STATIC_DRAW);
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.t);
		gl.bufferData(gl.ARRAY_BUFFER, this.mesh.heights, gl.STATIC_DRAW);
		gl.bindVertexArray(this.surfaceVao);
		gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers.tri);
		gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.mesh.triangles, gl.STATIC_DRAW);
		gl.bindVertexArray(this.linesVao);
		gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers.line);
		gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.mesh.lines, gl.STATIC_DRAW);
		gl.bindVertexArray(null);
		this.triCount = this.mesh.triangles.length;
		this.lineCount = this.mesh.lines.length;

		const { ax, az, h } = this.map;
		const c = [
			[-ax, 0, -az],
			[ax, 0, -az],
			[ax, 0, az],
			[-ax, 0, az],
			[-ax, h, -az],
			[ax, h, -az],
			[ax, h, az],
			[-ax, h, az],
		];
		const edges = [
			0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7,
		];
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.box);
		gl.bufferData(
			gl.ARRAY_BUFFER,
			new Float32Array(edges.flatMap((i) => c[i])),
			gl.STATIC_DRAW,
		);

		this.initialView.target = [0, h * 0.35, 0];
		if (!this.follow) this.camera.target = [...this.initialView.target];
		this.trail = [];
		this.descent = null;
		if (this.walker) this.setWalker(this.walker.x, this.walker.y);
		this.requestRender();
	}

	setColormap(map: ColormapName | string[]): void {
		const gl = this.gl;
		gl.bindTexture(gl.TEXTURE_2D, this.cmapTex);
		gl.texImage2D(
			gl.TEXTURE_2D,
			0,
			gl.RGBA,
			256,
			1,
			0,
			gl.RGBA,
			gl.UNSIGNED_BYTE,
			colormapTexels(map),
		);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
		this.requestRender();
	}

	/** Change drawing options (colour map, wireframe, contours, opacity, box, background...). */
	setOptions(opts: Partial<SurfaceChartOptions>): void {
		const oldStride = this.wireOpts().stride;
		this.opts = { ...this.opts, ...opts };
		if (opts.colormap) this.setColormap(opts.colormap);
		if (opts.autoRotate !== undefined) this.autoRotate = opts.autoRotate;
		if (opts.heightScale !== undefined || this.wireOpts().stride !== oldStride)
			this.setData(this.hf);
		this.requestRender();
	}

	setView(view: Partial<View>): void {
		this.camera.set(view);
		this.requestRender();
	}

	getView(): View {
		return this.camera.get();
	}

	resetView(): void {
		this.camera.set({
			...this.initialView,
			target: [...this.initialView.target],
		});
		this.requestRender();
	}

	/** Place the walker at data (x, y), clamped to the domain. */
	setWalker(x: number, y: number): void {
		const [x0, x1] = this.hf.xRange;
		const [y0, y1] = this.hf.yRange;
		this.walker = { x: clamp(x, x0, x1), y: clamp(y, y0, y1) };
		this.pushTrail(true);
		this.emitWalk();
		this.requestRender();
	}

	getWalker(): WalkerState | null {
		if (!this.walker) return null;
		const { x, y } = this.walker;
		return {
			x,
			y,
			z: this.hf.sample(x, y),
			gradient: this.hf.gradient(x, y),
			iterations: this.iterations,
			descending: this.descent !== null,
		};
	}

	clearTrail(): void {
		this.trail = [];
		this.requestRender();
	}

	setFollow(on: boolean): void {
		this.follow = on;
		this.opts.onFollowChange?.(on);
		this.requestRender();
	}

	isFollowing(): boolean {
		return this.follow;
	}

	/** Roll the walker downhill with gradient descent + momentum, animated. */
	descend(opts: DescentOptions = {}): void {
		if (!this.walker)
			this.setWalker(
				(this.hf.xRange[0] + this.hf.xRange[1]) / 2,
				this.hf.yRange[1],
			);
		this.descent = {
			vx: 0,
			vz: 0,
			it: 0,
			best: Number.POSITIVE_INFINITY,
			sinceBest: 0,
			opts: { ...DEFAULT_DESCENT, ...this.opts.descent, ...opts },
		};
		this.iterations = 0;
		this.requestRender();
	}

	stopDescent(): void {
		if (!this.descent) return;
		this.descent = null;
		const w = this.getWalker();
		if (w) this.opts.onDescentEnd?.(w);
	}

	/** Pick the surface point under canvas pixel (px, py) in CSS pixels. */
	pick(px: number, py: number): SurfacePoint | null {
		const ray = this.rayAt(px, py);
		return ray ? pickSurface(ray, this.hf, this.map) : null;
	}

	/** Screen position (CSS pixels) of a data point, e.g. to place an HTML label. */
	project(
		x: number,
		y: number,
		z = this.hf.sample(x, y),
	): { x: number; y: number; visible: boolean } {
		const p = this.map.toWorld(x, y, z);
		const m = this.viewProj;
		const cx = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
		const cy = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
		const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
		const r = this.canvas.getBoundingClientRect();
		return {
			x: ((cx / w + 1) / 2) * r.width,
			y: ((1 - cy / w) / 2) * r.height,
			visible: w > 0,
		};
	}

	get data(): Heightfield {
		return this.hf;
	}

	requestRender(): void {
		if (this.frameReq) return;
		this.frameReq = requestAnimationFrame((t) => this.frame(t));
	}

	dispose(): void {
		cancelAnimationFrame(this.frameReq);
		this.resizeObs.disconnect();
		this.intersectObs?.disconnect();
		for (const d of this.disposers) d();
		const gl = this.gl;
		for (const b of Object.values(this.buffers)) gl.deleteBuffer(b);
		for (const v of [
			this.surfaceVao,
			this.linesVao,
			this.boxVao,
			this.pointsVao,
		])
			gl.deleteVertexArray(v);
		for (const p of [
			this.surfaceProg,
			this.linesProg,
			this.flatProg,
			this.pointsProg,
		])
			gl.deleteProgram(p.program);
		gl.deleteTexture(this.cmapTex);
	}

	// ---------------------------------------------------------------- GL setup

	private must<T>(x: T | null): T {
		if (x === null) throw new Error("WebGL resource allocation failed");
		return x;
	}

	private makeProgram(vs: string, fs: string, attribs: string[]): Prog {
		const gl = this.gl;
		const compile = (type: number, src: string) => {
			const s = this.must(gl.createShader(type));
			gl.shaderSource(s, src);
			gl.compileShader(s);
			if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
				throw new Error(gl.getShaderInfoLog(s) ?? "shader error");
			return s;
		};
		const program = this.must(gl.createProgram());
		const v = compile(gl.VERTEX_SHADER, vs);
		const f = compile(gl.FRAGMENT_SHADER, fs);
		gl.attachShader(program, v);
		gl.attachShader(program, f);
		attribs.forEach((a, i) => gl.bindAttribLocation(program, i, a));
		gl.linkProgram(program);
		if (!gl.getProgramParameter(program, gl.LINK_STATUS))
			throw new Error(gl.getProgramInfoLog(program) ?? "link error");
		gl.deleteShader(v);
		gl.deleteShader(f);
		const u: Prog["u"] = {};
		const n = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) as number;
		for (let i = 0; i < n; i++) {
			const info = gl.getActiveUniform(program, i);
			if (info) u[info.name] = gl.getUniformLocation(program, info.name);
		}
		return { program, u };
	}

	private setupVaos(): void {
		const gl = this.gl;
		const attr = (
			buf: WebGLBuffer,
			loc: number,
			size: number,
			stride = 0,
			offset = 0,
		) => {
			gl.bindBuffer(gl.ARRAY_BUFFER, buf);
			gl.enableVertexAttribArray(loc);
			gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
		};
		for (const vao of [this.surfaceVao, this.linesVao]) {
			gl.bindVertexArray(vao);
			attr(this.buffers.pos, 0, 3);
			attr(this.buffers.normal, 1, 3);
			attr(this.buffers.t, 2, 1);
		}
		gl.bindVertexArray(this.boxVao);
		attr(this.buffers.box, 0, 3);
		gl.bindVertexArray(this.pointsVao);
		attr(this.buffers.points, 0, 3, 16, 0);
		attr(this.buffers.points, 1, 1, 16, 12);
		gl.bindVertexArray(null);
	}

	private wireOpts(): Required<WireframeOptions> & { on: boolean } {
		const w = this.opts.wireframe ?? true;
		const o = typeof w === "object" ? w : {};
		return {
			on: w !== false,
			stride: o.stride ?? 2,
			alpha: o.alpha ?? 0.3,
			mix: o.mix ?? 0.55,
			tint: o.tint ?? "#ffffff",
		};
	}

	// ---------------------------------------------------------------- frame loop

	private frame(now: number): void {
		this.frameReq = 0;
		const dt = this.lastTime ? Math.min(0.05, (now - this.lastTime) / 1000) : 0;
		this.lastTime = now;
		let animating = false;

		if (this.autoRotate && this.visible) {
			this.camera.yaw += this.autoRotate * dt;
			animating = true;
		}
		if (this.keys.size) animating = this.applyKeys(dt) || animating;
		if (this.descent) {
			this.stepDescent();
			animating = true;
		}
		if (this.follow && this.walker) {
			const p = this.walkerWorld();
			const t = this.camera.target;
			const k = 1 - Math.exp(-dt * 6);
			const next: Vec3 = [
				t[0] + (p[0] - t[0]) * k,
				t[1] + (p[1] - t[1]) * k,
				t[2] + (p[2] - t[2]) * k,
			];
			if (length([next[0] - p[0], next[1] - p[1], next[2] - p[2]]) > 1e-4)
				animating = true;
			this.camera.target = dt ? next : p;
		}

		this.draw();
		if (animating) {
			this.requestRender();
		} else {
			this.lastTime = 0;
		}
	}

	private resize(): [number, number] {
		const dpr = Math.min(
			window.devicePixelRatio || 1,
			this.opts.maxPixelRatio ?? 2,
		);
		const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
		const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
		if (this.canvas.width !== w || this.canvas.height !== h) {
			this.canvas.width = w;
			this.canvas.height = h;
		}
		return [w, h];
	}

	private draw(): void {
		const gl = this.gl;
		const [w, h] = this.resize();
		gl.viewport(0, 0, w, h);
		this.viewProj = this.camera.viewProj(w / h);
		const eye = this.camera.eye();

		const bg = this.opts.background;
		if (bg) {
			const [r, g, b] = hexToRgb(bg);
			gl.clearColor(r / 255, g / 255, b / 255, 1);
		} else gl.clearColor(0, 0, 0, 0);
		gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
		gl.enable(gl.DEPTH_TEST);
		gl.depthFunc(gl.LEQUAL);
		gl.enable(gl.BLEND);
		gl.blendFuncSeparate(
			gl.SRC_ALPHA,
			gl.ONE_MINUS_SRC_ALPHA,
			gl.ONE,
			gl.ONE_MINUS_SRC_ALPHA,
		);

		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, this.cmapTex);

		// Surface, pushed back a little so the wireframe and trail win the depth test.
		const sp = this.surfaceProg;
		gl.useProgram(sp.program);
		gl.uniformMatrix4fv(sp.u.uViewProj, false, this.viewProj);
		gl.uniform1i(sp.u.uCmap, 0);
		gl.uniform3fv(sp.u.uEye, eye);
		gl.uniform3fv(sp.u.uLight, [-0.5, 1.0, 0.6]);
		gl.uniform1f(sp.u.uOpacity, this.opts.opacity ?? 1);
		gl.uniform1f(sp.u.uContours, this.opts.contours ?? 0);
		const ring = this.opts.hoverRing !== false && this.hover;
		const hp =
			ring && this.hover
				? this.map.toWorld(this.hover.x, this.hover.y, this.hover.z)
				: [0, 0, 0];
		gl.uniform4f(sp.u.uHover, hp[0], hp[1], hp[2], ring ? 0.035 : 0);
		gl.uniform3fv(sp.u.uRingColor, rgb01(this.opts.ringColor ?? "#ffffff"));
		gl.enable(gl.POLYGON_OFFSET_FILL);
		gl.polygonOffset(1, 1);
		gl.bindVertexArray(this.surfaceVao);
		gl.drawElements(gl.TRIANGLES, this.triCount, gl.UNSIGNED_INT, 0);
		gl.disable(gl.POLYGON_OFFSET_FILL);

		const wire = this.wireOpts();
		if (wire.on) {
			const lp = this.linesProg;
			gl.useProgram(lp.program);
			gl.uniformMatrix4fv(lp.u.uViewProj, false, this.viewProj);
			gl.uniform1i(lp.u.uCmap, 0);
			gl.uniform1f(lp.u.uLift, 0.0015);
			gl.uniform3fv(lp.u.uTint, rgb01(wire.tint));
			gl.uniform1f(lp.u.uMix, wire.mix);
			gl.uniform1f(lp.u.uAlpha, wire.alpha);
			gl.depthMask(false);
			gl.bindVertexArray(this.linesVao);
			gl.drawElements(gl.LINES, this.lineCount, gl.UNSIGNED_INT, 0);
			gl.depthMask(true);
		}

		if (this.opts.box) {
			const fp = this.flatProg;
			gl.useProgram(fp.program);
			gl.uniformMatrix4fv(fp.u.uViewProj, false, this.viewProj);
			const [r, g, b] = rgb01(this.opts.boxColor ?? "#9aa5a8");
			gl.uniform4f(fp.u.uColor, r, g, b, 0.45);
			gl.bindVertexArray(this.boxVao);
			gl.drawArrays(gl.LINES, 0, 24);
		}

		this.drawOverlay(h);
		this.drawPoints(h);
		gl.bindVertexArray(null);
	}

	/** The fixed path and marks, laid on the surface. */
	private drawOverlay(heightPx: number): void {
		const { path = [], marks = [], pathColor = "#ffffff" } = this.opts;
		const dots: number[] = [];
		const put = (x: number, y: number, lift: number) => {
			const p = this.map.toWorld(x, y, this.hf.sample(x, y));
			dots.push(p[0], p[1] + lift, p[2], 1);
		};
		for (let i = 1; i < path.length; i++) {
			const [x0, y0] = path[i - 1];
			const [x1, y1] = path[i];
			const a = this.map.toWorld(x0, y0, this.hf.sample(x0, y0));
			const b = this.map.toWorld(x1, y1, this.hf.sample(x1, y1));
			const d = length([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
			const steps = Math.max(1, Math.ceil(d / TRAIL_SPACING));
			for (let k = 0; k <= steps; k++) {
				const f = k / steps;
				put(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, PATH_RADIUS * 0.6);
			}
		}
		const n = dots.length / 4;
		for (const m of marks) put(m.x, m.y, WALKER_RADIUS * 0.85);
		if (!dots.length) return;
		const gl = this.gl;
		const pp = this.pointsProg;
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.points);
		gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dots), gl.DYNAMIC_DRAW);
		gl.useProgram(pp.program);
		gl.uniformMatrix4fv(pp.u.uViewProj, false, this.viewProj);
		gl.uniform1f(
			pp.u.uPixelsPerUnit,
			heightPx / (2 * Math.tan(this.camera.fov / 2)),
		);
		gl.bindVertexArray(this.pointsVao);
		if (n) {
			gl.uniform1f(pp.u.uRadius, PATH_RADIUS);
			gl.uniform3fv(pp.u.uColor, rgb01(pathColor));
			gl.uniform1f(pp.u.uShade, 0);
			gl.drawArrays(gl.POINTS, 0, n);
		}
		gl.uniform1f(pp.u.uRadius, WALKER_RADIUS);
		gl.uniform1f(pp.u.uShade, 1);
		marks.forEach((m, i) => {
			gl.uniform3fv(pp.u.uColor, rgb01(m.color ?? pathColor));
			gl.drawArrays(gl.POINTS, n + i, 1);
		});
	}

	private drawPoints(heightPx: number): void {
		const gl = this.gl;
		const pp = this.pointsProg;
		const ppu = heightPx / (2 * Math.tan(this.camera.fov / 2));
		const n = this.trail.length;
		const walker = this.walker ? this.walkerWorld() : null;
		const count = n + (walker ? 1 : 0);
		if (!count) return;
		const data = new Float32Array(count * 4);
		for (let i = 0; i < n; i++) {
			data.set(this.trail[i], i * 4);
			data[i * 4 + 3] = 1;
		}
		if (walker) data.set([...walker, 1], n * 4);
		gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.points);
		gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
		gl.useProgram(pp.program);
		gl.uniformMatrix4fv(pp.u.uViewProj, false, this.viewProj);
		gl.uniform1f(pp.u.uPixelsPerUnit, ppu);
		gl.bindVertexArray(this.pointsVao);
		if (n) {
			gl.uniform1f(pp.u.uRadius, TRAIL_RADIUS);
			gl.uniform3fv(pp.u.uColor, rgb01(this.opts.trailColor ?? "#e0201b"));
			// Flat colour: no sphere shading, so the discs merge into a line.
			gl.uniform1f(pp.u.uShade, 0);
			gl.drawArrays(gl.POINTS, 0, n);
		}
		if (walker) {
			gl.uniform1f(pp.u.uRadius, WALKER_RADIUS);
			gl.uniform3fv(pp.u.uColor, rgb01(this.opts.walkerColor ?? "#e8913a"));
			gl.uniform1f(pp.u.uShade, 1);
			gl.drawArrays(gl.POINTS, n, 1);
		}
	}

	// ---------------------------------------------------------------- walker

	private walkerWorld(): Vec3 {
		if (!this.walker) return [0, 0, 0];
		const { x, y } = this.walker;
		const p = this.map.toWorld(x, y, this.hf.sample(x, y));
		return [p[0], p[1] + WALKER_RADIUS * 0.85, p[2]];
	}

	/** Add the walker's position to the trail if it moved far enough (or `force`). */
	private pushTrail(force = false): void {
		if (!this.walker) return;
		const { x, y } = this.walker;
		const p = this.map.toWorld(x, y, this.hf.sample(x, y));
		p[1] += TRAIL_RADIUS * 0.6;
		const last = this.trail[this.trail.length - 1];
		if (
			!force &&
			last &&
			length([p[0] - last[0], p[1] - last[1], p[2] - last[2]]) < TRAIL_SPACING
		)
			return;
		// Fill gaps so the trail reads as a line, not dots.
		if (last && !force) {
			const d = length([p[0] - last[0], p[1] - last[1], p[2] - last[2]]);
			const steps = Math.min(200, Math.floor(d / TRAIL_SPACING));
			const [lx, ly] = this.map.toData(last[0], last[2]);
			for (let k = 1; k < steps; k++) {
				const f = k / steps;
				const ix = lx + (x - lx) * f;
				const iy = ly + (y - ly) * f;
				const q = this.map.toWorld(ix, iy, this.hf.sample(ix, iy));
				q[1] += TRAIL_RADIUS * 0.6;
				this.trail.push(q);
			}
		}
		this.trail.push(p);
		if (this.trail.length > MAX_TRAIL)
			this.trail.splice(0, this.trail.length - MAX_TRAIL);
	}

	private emitWalk(): void {
		const w = this.getWalker();
		if (w) this.opts.onWalk?.(w);
	}

	/** Move the walker by a world-space ground displacement; false if it could not move. */
	private moveWalker(dX: number, dZ: number): boolean {
		if (!this.walker) return false;
		const p = this.map.toWorld(this.walker.x, this.walker.y, 0);
		const [x, y] = this.map.toData(p[0] + dX, p[2] + dZ);
		const [x0, x1] = this.hf.xRange;
		const [y0, y1] = this.hf.yRange;
		const nx = clamp(x, x0, x1);
		const ny = clamp(y, y0, y1);
		const moved = nx !== this.walker.x || ny !== this.walker.y;
		this.walker = { x: nx, y: ny };
		if (moved) {
			this.pushTrail();
			this.emitWalk();
		}
		return moved;
	}

	private applyKeys(dt: number): boolean {
		const k = this.keys;
		const has = (...names: string[]) => names.some((n) => k.has(n));
		let active = false;
		if (has("q")) {
			this.camera.yaw += 70 * dt;
			active = true;
		}
		if (has("e")) {
			this.camera.yaw -= 70 * dt;
			active = true;
		}
		if (has("+", "=")) {
			this.camera.distance *= Math.exp(-1.2 * dt);
			active = true;
		}
		if (has("-", "_")) {
			this.camera.distance *= Math.exp(1.2 * dt);
			active = true;
		}
		this.camera.clampView();
		let f = 0;
		let r = 0;
		if (has("w", "arrowup")) f += 1;
		if (has("s", "arrowdown")) f -= 1;
		if (has("d", "arrowright")) r += 1;
		if (has("a", "arrowleft")) r -= 1;
		if (f || r) {
			if (!this.walker)
				this.setWalker(
					(this.hf.xRange[0] + this.hf.xRange[1]) / 2,
					(this.hf.yRange[0] + this.hf.yRange[1]) / 2,
				);
			this.stopDescent();
			const { forward, right } = this.camera.groundAxes();
			const speed = ((this.opts.walkSpeed ?? 0.5) * dt) / Math.hypot(f, r);
			this.moveWalker(
				(forward[0] * f + right[0] * r) * speed,
				(forward[2] * f + right[2] * r) * speed,
			);
			active = true;
		}
		return active;
	}

	private stepDescent(): void {
		const d = this.descent;
		if (!d || !this.walker) return;
		const { lr, momentum, maxStep, maxIterations, perFrame } = d.opts;
		for (let i = 0; i < perFrame; i++) {
			const [gx, gy] = this.hf.gradient(this.walker.x, this.walker.y);
			// World slope: dY/dX = (∂z/∂x)·sz/s, and dY/dZ = −(∂z/∂y)·sz/s because world Z = −y·s.
			const k = this.map.sz / this.map.s;
			const gX = gx * k;
			const gZ = -gy * k;
			d.vx = momentum * d.vx - lr * gX;
			d.vz = momentum * d.vz - lr * gZ;
			const sp = Math.hypot(d.vx, d.vz);
			if (sp > maxStep) {
				d.vx *= maxStep / sp;
				d.vz *= maxStep / sp;
			}
			const moved = this.moveWalker(d.vx, d.vz);
			d.it++;
			this.iterations = d.it;
			// Settled once the ball barely moves: momentum has died out near a minimum.
			const settled = d.it > 10 && Math.hypot(d.vx, d.vz) < 1e-4;
			// A step too large for the curvature bounces across a valley forever; stop once z has
			// not improved for 300 iterations.
			const z = this.hf.sample(this.walker.x, this.walker.y);
			if (z < d.best - 1e-9) {
				d.best = z;
				d.sinceBest = 0;
			} else d.sinceBest++;
			if (!moved || settled || d.sinceBest > 300 || d.it >= maxIterations) {
				this.stopDescent();
				this.emitWalk();
				return;
			}
		}
	}

	// ---------------------------------------------------------------- input

	private rayAt(px: number, py: number): Ray | null {
		const r = this.canvas.getBoundingClientRect();
		return rayFromNdc(
			this.viewProj,
			(px / r.width) * 2 - 1,
			1 - (py / r.height) * 2,
		);
	}

	private stopAuto(): void {
		this.autoRotate = 0;
	}

	private bindEvents(): void {
		const c = this.canvas;
		c.style.touchAction = "none";
		if (this.opts.keyboard !== false && !c.hasAttribute("tabindex"))
			c.tabIndex = 0;
		const on = <K extends keyof HTMLElementEventMap>(
			type: K,
			fn: (e: HTMLElementEventMap[K]) => void,
			o?: AddEventListenerOptions,
		) => {
			c.addEventListener(type, fn as EventListener, o);
			this.disposers.push(() =>
				c.removeEventListener(type, fn as EventListener, o),
			);
		};
		const local = (e: PointerEvent | MouseEvent) => {
			const r = c.getBoundingClientRect();
			return { x: e.clientX - r.left, y: e.clientY - r.top };
		};

		on("pointerdown", (e) => {
			try {
				c.setPointerCapture(e.pointerId);
			} catch {
				// Synthetic events have no active pointer to capture.
			}
			this.pointers.set(e.pointerId, local(e));
			this.stopAuto();
			if (this.pointers.size === 2) {
				const [a, b] = [...this.pointers.values()];
				this.pinch = Math.hypot(a.x - b.x, a.y - b.y);
				this.drag = null;
			} else {
				const p = local(e);
				this.drag = {
					...p,
					moved: 0,
					pan: e.button === 2 || e.shiftKey,
					t: performance.now(),
				};
			}
		});
		on("pointermove", (e) => {
			const p = local(e);
			if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, p);
			if (this.pointers.size === 2 && this.pinch) {
				const [a, b] = [...this.pointers.values()];
				const d = Math.hypot(a.x - b.x, a.y - b.y);
				if (d > 0) {
					this.camera.distance *= this.pinch / d;
					this.camera.clampView();
					this.pinch = d;
					this.requestRender();
				}
				return;
			}
			if (this.drag) {
				const dx = p.x - this.drag.x;
				const dy = p.y - this.drag.y;
				this.drag.moved += Math.abs(dx) + Math.abs(dy);
				this.drag.x = p.x;
				this.drag.y = p.y;
				if (this.drag.pan) this.pan(dx, dy);
				else {
					this.camera.yaw -= dx * 0.35;
					this.camera.pitch += dy * 0.3;
					this.camera.clampView();
				}
				if (this.hover) {
					this.hover = null;
					this.opts.onHover?.(null);
				}
				this.requestRender();
				return;
			}
			this.hover = this.pick(p.x, p.y);
			this.opts.onHover?.(this.hover);
			this.requestRender();
		});
		const end = (e: PointerEvent) => {
			const wasClick =
				this.drag &&
				this.drag.moved < 5 &&
				performance.now() - this.drag.t < 500 &&
				!this.drag.pan;
			this.pointers.delete(e.pointerId);
			if (this.pointers.size < 2) this.pinch = 0;
			if (wasClick && e.type === "pointerup") {
				const p = local(e);
				const hit = this.pick(p.x, p.y);
				if (hit) {
					this.stopDescent();
					this.iterations = 0;
					this.setWalker(hit.x, hit.y);
				}
			}
			this.drag = null;
		};
		on("pointerup", end);
		on("pointercancel", end);
		on("pointerleave", () => {
			if (this.hover) {
				this.hover = null;
				this.opts.onHover?.(null);
				this.requestRender();
			}
		});
		on("contextmenu", (e) => e.preventDefault());
		on("dblclick", () => this.resetView());
		on(
			"wheel",
			(e) => {
				// Trackpad pinch arrives as ctrl + wheel. A plain wheel scrolls the page unless focused.
				if (!e.ctrlKey && document.activeElement !== c) return;
				e.preventDefault();
				this.stopAuto();
				this.camera.distance *= Math.exp(
					e.deltaY * (e.ctrlKey ? 0.01 : 0.0015),
				);
				this.camera.clampView();
				this.requestRender();
			},
			{ passive: false },
		);
		if (this.opts.keyboard !== false) {
			const handled = new Set([
				"w",
				"a",
				"s",
				"d",
				"q",
				"e",
				"+",
				"=",
				"-",
				"_",
				"arrowup",
				"arrowdown",
				"arrowleft",
				"arrowright",
			]);
			on("keydown", (e) => {
				if (e.metaKey || e.ctrlKey || e.altKey) return;
				const k = e.key.toLowerCase();
				if (handled.has(k)) {
					e.preventDefault();
					this.stopAuto();
					this.keys.add(k);
					this.requestRender();
				} else if (k === "f") this.setFollow(!this.follow);
				else if (k === "g") this.descend();
				else if (k === "c") this.clearTrail();
				else if (k === "r") this.resetView();
			});
			on("keyup", (e) => this.keys.delete(e.key.toLowerCase()));
			on("blur", () => this.keys.clear());
		}
	}

	/** Move the camera target on the ground plane by a screen drag of (dx, dy) CSS pixels. */
	private pan(dx: number, dy: number): void {
		if (this.follow) this.setFollow(false);
		const { forward, right } = this.camera.groundAxes();
		// Screen-down drags move along the ground's forward axis, stretched when looking down at
		// a low angle, where a pixel covers more ground.
		const s = this.camera.distance * 0.0016;
		const sf = s / Math.max(0.3, Math.sin((this.camera.pitch * Math.PI) / 180));
		const t = this.camera.target;
		this.camera.target = [
			clamp(t[0] - right[0] * dx * s + forward[0] * dy * sf, -2, 2),
			t[1],
			clamp(t[2] - right[2] * dx * s + forward[2] * dy * sf, -2, 2),
		];
	}
}

function rgb01(hex: string): [number, number, number] {
	const [r, g, b] = hexToRgb(hex);
	return [r / 255, g / 255, b / 255];
}
