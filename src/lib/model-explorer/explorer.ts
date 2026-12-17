// ModelExplorer: the whole app. A bar to load a model on a dataset from the server; the FX graph
// (GraphView); and three panels below it:
//   1. weights   the clicked node's parameters as heat maps; clicking a cell makes that scalar
//                the X or the Y axis of the surface
//   2. surface   the loss over a grid of the two scalars (SurfaceChart from src/lib/3d-chart),
//                over the split's mean or one input; clicking it moves the two weights there
//   3. effect    one input, chosen by the reader: its output and loss with the trained weights
//                and with the two weights moved, the split's loss and accuracy, and the clicked
//                node's activation for that input
// The weights are never changed on the server: every request carries the moved values as
// overrides.

import { Heightfield, SurfaceChart } from "../3d-chart";
import {
	ApiError,
	type Catalog,
	type EvaluateResult,
	ExplorerApi,
	type FxGraph,
	type FxParameter,
	type Override,
	type ParamMatrix,
	type SampleList,
	type SessionInfo,
	type Split,
	type SurfaceResult,
	multiIndex,
} from "./api";
import {
	type Item,
	type GraphView as Layout,
	boxRole,
	buildView,
	defaultCollapsed,
	fmtCount,
	shapeText,
} from "./graph";
import { GraphView, esc } from "./graphView";
import {
	CLASS_COLOURS,
	type Mark,
	MatrixCanvas,
	PointsCanvas,
	drawImage,
} from "./panels";

export interface ModelExplorerOptions {
	/** Server base URL; default http://127.0.0.1:8000 (or the last one used, from localStorage). */
	server?: string;
	model?: string;
	dataset?: string;
	/** Height of the graph view in px. */
	graphHeight?: number;
}

type AxisName = "x" | "y";

interface Axis {
	param: string;
	index: number;
	shape: number[];
	trained: number;
}

const AXIS_COLOUR: Record<AxisName, string> = { x: "#d9480f", y: "#2b8a3e" };
const STORAGE_KEY = "model-explorer.server";

export class ModelExplorer {
	private api: ExplorerApi;
	private catalog: Catalog | null = null;
	private session: SessionInfo | null = null;
	private graph: FxGraph | null = null;
	private params = new Map<string, FxParameter>();
	private collapsed = new Set<string>();
	private layout: Layout | null = null;
	private view: GraphView;
	private selected: Item | null = null;
	private activeParam: string | null = null;
	private matrices = new Map<string, ParamMatrix>();
	private axes: Record<AxisName, Axis | null> = { x: null, y: null };
	private nextAxis: AxisName = "x";
	private theta = { x: 0, y: 0 };
	private surface: SurfaceResult | null = null;
	private chart: SurfaceChart | null = null;
	private surfaceToken = 0;
	private surfaceAbort: AbortController | null = null;
	private samples: Partial<Record<Split, SampleList>> = {};
	private sample: { split: Split; index: number } = { split: "test", index: 0 };
	private evalState: { busy: boolean; dirty: boolean } = {
		busy: false,
		dirty: false,
	};
	private lastEval: EvaluateResult | null = null;
	private matrix: MatrixCanvas;
	private activation: MatrixCanvas;
	private points: PointsCanvas | null = null;
	private showDelta = false;
	private el: Record<string, HTMLElement> = {};

	constructor(
		private root: HTMLElement,
		private opts: ModelExplorerOptions = {},
	) {
		let stored: string | null = null;
		try {
			stored = localStorage.getItem(STORAGE_KEY);
		} catch {
			// storage may be blocked
		}
		const server = opts.server ?? stored ?? "http://127.0.0.1:8000";
		this.api = new ExplorerApi(server);
		this.build(server);
		this.view = new GraphView(this.el.graph, {
			onSelect: (it) => this.onSelect(it),
			onToggle: (p) => this.toggle(p),
			badges: () => this.badges(),
		});
		this.matrix = new MatrixCanvas(this.el.matrix, {
			onPick: (flat) => this.pick(flat),
			onHover: (h) => {
				if (!h || !this.activeParam) {
					this.el.cell.textContent = "";
					return;
				}
				const m = this.matrices.get(this.activeParam);
				const idx = m ? multiIndex(m.shape, h.flat).join(", ") : h.flat;
				this.el.cell.textContent = `${this.activeParam}[${idx}] = ${h.v.toFixed(4)}`;
			},
		});
		this.activation = new MatrixCanvas(this.el.act, {
			maxCell: 14,
			minCell: 2,
		});
		void this.init();
	}

	// ------------------------------------------------------------------ DOM

	private build(server: string): void {
		this.root.classList.add("mx");
		this.root.innerHTML = `
<div class="mx-bar">
  <label>Server <input class="mx-server" size="22" value="${esc(server)}"></label>
  <label>Model <select class="mx-model"></select></label>
  <label>Dataset <select class="mx-dataset"></select></label>
  <label>Train steps <input class="mx-steps" type="number" min="0" max="20000" step="100" placeholder="default"></label>
  <button class="mx-load" type="button">Load</button>
  <span class="mx-status"></span>
</div>
<div class="mx-graph-wrap">
  <div class="mx-tools">
    <button type="button" data-act="fit">Fit</button>
    <button type="button" data-act="expand">Expand all</button>
    <button type="button" data-act="norms">Collapse norms</button>
    <button type="button" data-act="blocks">Collapse blocks</button>
    <span class="mx-hint">Drag to pan · ctrl/⌘ + wheel to zoom · click an op with a <span class="mx-dot"></span> to see its weights · − / + collapse and expand modules</span>
  </div>
  <div class="mx-graph"></div>
</div>
<div class="mx-bottom">
  <section class="mx-panel">
    <h4><span class="mx-step">1</span> Pick two weights</h4>
    <div class="mx-node mx-muted">Click a node in the graph.</div>
    <div class="mx-tabs"></div>
    <div class="mx-axis-pick">Next click sets
      <button type="button" data-axis="x" class="mx-axis-btn mx-x">X</button>
      <button type="button" data-axis="y" class="mx-axis-btn mx-y">Y</button>
    </div>
    <div class="mx-matrix-host"></div>
    <div class="mx-cell mx-mono"></div>
    <div class="mx-axes"></div>
  </section>
  <section class="mx-panel mx-surface-panel">
    <h4><span class="mx-step">2</span> Loss surface</h4>
    <div class="mx-controls">
      <label>over <select class="mx-over"><option value="split">mean of split</option><option value="sample">the selected input</option></select></label>
      <label>split <select class="mx-ssplit"><option>train</option><option>test</option></select></label>
      <label>± <input class="mx-span" type="number" value="2" min="0.01" step="0.25"></label>
      <label>grid <select class="mx-grid"><option>21</option><option selected>31</option><option>41</option><option>61</option></select></label>
      <label>samples <input class="mx-max" type="number" value="256" min="1" step="64"></label>
      <label><input class="mx-log" type="checkbox" checked> log₁₀</label>
    </div>
    <div class="mx-surface-host">
      <canvas class="mx-surface"></canvas>
      <div class="mx-surface-msg">Pick an X and a Y weight.</div>
    </div>
    <div class="mx-surface-foot">
      <span class="mx-readout mx-mono"></span>
      <span>
        <button type="button" class="mx-descend" title="Roll the ball downhill on this surface (G)">Roll downhill</button>
        <button type="button" class="mx-reset" title="Back to the trained values">Reset</button>
      </span>
    </div>
  </section>
  <section class="mx-panel">
    <h4><span class="mx-step">3</span> Effect on one input</h4>
    <div class="mx-controls">
      <label>split <select class="mx-esplit"><option>test</option><option>train</option></select></label>
      <button type="button" class="mx-prev" title="Previous input">◀</button>
      <label>input <input class="mx-index" type="number" min="0" value="0"></label>
      <button type="button" class="mx-next" title="Next input">▶</button>
      <button type="button" class="mx-worst" title="The input with the highest loss under the trained weights">worst</button>
    </div>
    <div class="mx-input"></div>
    <div class="mx-sliders"></div>
    <div class="mx-output"></div>
    <div class="mx-act">
      <div class="mx-act-title"><span class="mx-act-name mx-muted">Click a node to see its output for this input.</span>
        <label class="mx-act-delta"><input type="checkbox"> Δ from trained</label></div>
      <div class="mx-act-host"></div>
    </div>
  </section>
</div>`;
		const q = <T extends HTMLElement>(s: string) => {
			const e = this.root.querySelector<T>(s);
			if (!e) throw new Error(`missing ${s}`);
			return e;
		};
		this.el = {
			server: q(".mx-server"),
			model: q(".mx-model"),
			dataset: q(".mx-dataset"),
			steps: q(".mx-steps"),
			load: q(".mx-load"),
			status: q(".mx-status"),
			graph: q(".mx-graph"),
			node: q(".mx-node"),
			tabs: q(".mx-tabs"),
			matrix: q(".mx-matrix-host"),
			cell: q(".mx-cell"),
			axes: q(".mx-axes"),
			over: q(".mx-over"),
			ssplit: q(".mx-ssplit"),
			span: q(".mx-span"),
			grid: q(".mx-grid"),
			max: q(".mx-max"),
			log: q(".mx-log"),
			surfaceCanvas: q(".mx-surface"),
			surfaceMsg: q(".mx-surface-msg"),
			readout: q(".mx-readout"),
			esplit: q(".mx-esplit"),
			index: q(".mx-index"),
			input: q(".mx-input"),
			sliders: q(".mx-sliders"),
			output: q(".mx-output"),
			actName: q(".mx-act-name"),
			act: q(".mx-act-host"),
		};
		if (this.opts.graphHeight)
			this.el.graph.style.height = `${this.opts.graphHeight}px`;

		const sel = (k: string) => this.el[k] as HTMLSelectElement;
		const inp = (k: string) => this.el[k] as HTMLInputElement;
		this.el.load.addEventListener("click", () => void this.load());
		this.el.server.addEventListener("change", () => {
			const v = inp("server").value.trim();
			this.api = new ExplorerApi(v);
			try {
				localStorage.setItem(STORAGE_KEY, v);
			} catch {
				// storage may be blocked
			}
			void this.init();
		});
		sel("model").addEventListener("change", () => this.fillDatasets());
		this.root.querySelector(".mx-tools")?.addEventListener("click", (e) => {
			const act = (e.target as HTMLElement).dataset.act;
			if (!act || !this.graph) return;
			if (act === "fit") this.view.fit();
			else {
				if (act === "expand") this.collapsed = new Set();
				if (act === "norms") this.collapsed = defaultCollapsed(this.graph);
				if (act === "blocks") this.collapsed = blockModules(this.graph);
				this.relayout(false);
			}
		});
		for (const b of this.root.querySelectorAll<HTMLButtonElement>(
			".mx-axis-btn",
		))
			b.addEventListener("click", () => {
				this.nextAxis = b.dataset.axis as AxisName;
				this.renderAxes();
			});
		for (const k of ["over", "ssplit", "span", "grid", "max"])
			this.el[k].addEventListener("change", () => void this.computeSurface());
		this.el.log.addEventListener("change", () => this.showSurface(false));
		this.root
			.querySelector(".mx-descend")
			?.addEventListener("click", () => this.chart?.descend());
		this.root
			.querySelector(".mx-reset")
			?.addEventListener("click", () => this.resetTheta());
		sel("esplit").addEventListener("change", () => {
			this.sample = { split: sel("esplit").value as Split, index: 0 };
			void this.loadSamples().then(() => this.setSample(0));
		});
		inp("index").addEventListener("change", () =>
			this.setSample(Number(inp("index").value)),
		);
		this.root
			.querySelector(".mx-prev")
			?.addEventListener("click", () => this.setSample(this.sample.index - 1));
		this.root
			.querySelector(".mx-next")
			?.addEventListener("click", () => this.setSample(this.sample.index + 1));
		this.root.querySelector(".mx-worst")?.addEventListener("click", () => {
			const list = this.samples[this.sample.split];
			if (!list) return;
			let best = list.items[0];
			for (const s of list.items)
				if ((s.loss ?? 0) > (best.loss ?? 0)) best = s;
			this.setSample(best.index);
		});
		this.root
			.querySelector(".mx-act-delta input")
			?.addEventListener("change", (e) => {
				this.showDelta = (e.target as HTMLInputElement).checked;
				this.renderActivation();
			});
	}

	private status(text: string, kind: "ok" | "busy" | "error" = "ok"): void {
		this.el.status.textContent = text;
		this.el.status.dataset.kind = kind;
	}

	// ------------------------------------------------------------------ loading

	private async init(): Promise<void> {
		this.status("connecting…", "busy");
		try {
			this.catalog = await this.api.catalog();
		} catch {
			this.status(
				`No server at ${this.api.base}. Start it: cd server && uvicorn model_explorer.app:app --port 8000`,
				"error",
			);
			return;
		}
		const ms = this.el.model as HTMLSelectElement;
		ms.innerHTML = this.catalog.models
			.map(
				(m) =>
					`<option value="${esc(m.name)}" title="${esc(m.description)}">${esc(m.name)}</option>`,
			)
			.join("");
		if (this.opts.model) ms.value = this.opts.model;
		this.fillDatasets();
		if (this.opts.dataset)
			(this.el.dataset as HTMLSelectElement).value = this.opts.dataset;
		await this.load();
	}

	private fillDatasets(): void {
		if (!this.catalog) return;
		const m = this.catalog.models.find(
			(x) => x.name === (this.el.model as HTMLSelectElement).value,
		);
		const ds = this.catalog.datasets.filter((d) => m?.kinds.includes(d.kind));
		(this.el.dataset as HTMLSelectElement).innerHTML = ds
			.map(
				(d) =>
					`<option value="${esc(d.name)}">${esc(d.name)} (${d.kind})</option>`,
			)
			.join("");
	}

	private async load(): Promise<void> {
		const model = (this.el.model as HTMLSelectElement).value;
		const dataset = (this.el.dataset as HTMLSelectElement).value;
		const stepsText = (this.el.steps as HTMLInputElement).value;
		this.status(
			`loading ${model} on ${dataset} (trains on first load)…`,
			"busy",
		);
		try {
			this.session = await this.api.load(
				model,
				dataset,
				stepsText === "" ? {} : { steps: Number(stepsText) },
			);
			this.graph = await this.api.graph(this.session.id);
		} catch (e) {
			this.status(errText(e), "error");
			return;
		}
		const s = this.session;
		this.status(
			`${s.model.name} on ${s.dataset.name} · ${fmtCount(s.numParams)} params · ${s.trainSteps} steps · test loss ${s.metrics.test.loss.toPrecision(3)}, accuracy ${(100 * s.metrics.test.accuracy).toFixed(1)}%`,
		);
		this.params = new Map(this.graph.parameters.map((p) => [p.name, p]));
		this.matrices.clear();
		this.axes = { x: null, y: null };
		this.nextAxis = "x";
		this.surface = null;
		this.selected = null;
		this.activeParam = null;
		this.lastEval = null;
		this.samples = {};
		this.sample = {
			split: (this.el.esplit as HTMLSelectElement).value as Split,
			index: 0,
		};
		this.collapsed = defaultCollapsed(this.graph);
		this.relayout(false);
		await this.loadSamples();
		this.renderInput();
		// Start with something on screen: the first weight matrix, its first two entries.
		const first = this.layout?.items.find((it) =>
			it.params.some((p) => (this.params.get(p)?.numel ?? 0) > 1),
		);
		if (first) {
			this.view.select(first.id);
			await this.onSelect(first);
			const p = first.params.find((n) => (this.params.get(n)?.numel ?? 0) > 1);
			if (p) {
				await this.showParam(p);
				this.pick(0);
				this.pick(1);
			}
		} else {
			this.requestEval();
		}
	}

	private async loadSamples(): Promise<void> {
		if (!this.session) return;
		const split = this.sample.split;
		if (this.samples[split]) return;
		try {
			this.samples[split] = await this.api.samples(
				this.session.id,
				split,
				0,
				1000,
			);
			(this.el.index as HTMLInputElement).max = String(
				(this.samples[split]?.total ?? 1) - 1,
			);
		} catch (e) {
			this.status(errText(e), "error");
		}
	}

	// ------------------------------------------------------------------ graph

	private relayout(keepView: boolean): void {
		if (!this.graph) return;
		this.layout = buildView(this.graph, this.collapsed);
		this.view.setLayout(this.layout, keepView);
		if (this.selected) {
			const still = this.layout.items.find((i) => i.id === this.selected?.id);
			this.view.select(still ? still.id : null);
		}
	}

	private toggle(path: string): void {
		if (this.collapsed.has(path)) this.collapsed.delete(path);
		else this.collapsed.add(path);
		this.relayout(true);
	}

	private badges(): Map<string, string[]> {
		const out = new Map<string, string[]>();
		if (!this.layout) return out;
		for (const name of ["x", "y"] as AxisName[]) {
			const a = this.axes[name];
			if (!a) continue;
			for (const it of this.layout.items)
				if (it.params.includes(a.param))
					out.set(it.id, [...(out.get(it.id) ?? []), name.toUpperCase()]);
		}
		return out;
	}

	private async onSelect(it: Item | null): Promise<void> {
		this.selected = it;
		if (!it) {
			this.el.node.innerHTML = "Click a node in the graph.";
			this.el.tabs.innerHTML = "";
			this.renderActivation();
			return;
		}
		const n = it.node;
		const title = n ? n.name : (it.module?.path ?? it.id);
		const what = n
			? `${n.op} <code>${esc(n.target)}</code>${n.shape ? ` → ${esc(shapeText(n.shape))}` : ""}`
			: `${esc(it.module?.cls ?? "")} · ${fmtCount(it.module?.numParams ?? 0)} params (collapsed)`;
		this.el.node.innerHTML = `<b class="mx-mono">${esc(title)}</b> · ${what}`;
		this.el.tabs.innerHTML = it.params.length
			? it.params
					.map((p) => {
						const meta = this.params.get(p);
						return `<button type="button" class="mx-tab" data-param="${esc(p)}">${esc(shortParam(p, it))} <span class="mx-muted">${meta ? `[${meta.shape.join("×")}]` : ""}</span></button>`;
					})
					.join("")
			: `<span class="mx-muted">No weights here. Ops with a <span class="mx-dot"></span> have some.</span>`;
		for (const b of this.el.tabs.querySelectorAll<HTMLButtonElement>(".mx-tab"))
			b.addEventListener(
				"click",
				() => void this.showParam(b.dataset.param ?? ""),
			);
		const keep =
			this.activeParam && it.params.includes(this.activeParam)
				? this.activeParam
				: it.params[0];
		if (keep) await this.showParam(keep);
		this.requestEval();
	}

	// ------------------------------------------------------------------ weights

	private async showParam(name: string): Promise<void> {
		if (!this.session || !name) return;
		this.activeParam = name;
		for (const b of this.el.tabs.querySelectorAll<HTMLButtonElement>(".mx-tab"))
			b.classList.toggle("mx-on", b.dataset.param === name);
		let m = this.matrices.get(name);
		if (!m) {
			try {
				m = await this.api.parameter(this.session.id, name);
			} catch (e) {
				this.status(errText(e), "error");
				return;
			}
			this.matrices.set(name, m);
		}
		if (this.activeParam !== name) return;
		this.matrix.set(m, this.marksFor(name));
	}

	private marksFor(param: string): Map<number, Mark[]> {
		const marks = new Map<number, Mark[]>();
		for (const name of ["x", "y"] as AxisName[]) {
			const a = this.axes[name];
			if (a?.param === param)
				marks.set(a.index, [
					...(marks.get(a.index) ?? []),
					{ label: name.toUpperCase(), colour: AXIS_COLOUR[name] },
				]);
		}
		return marks;
	}

	private pick(flat: number): void {
		const name = this.activeParam;
		const m = name ? this.matrices.get(name) : null;
		if (!name || !m) return;
		const axis = this.nextAxis;
		const other = this.axes[axis === "x" ? "y" : "x"];
		if (other && other.param === name && other.index === flat) return;
		this.axes[axis] = {
			param: name,
			index: flat,
			shape: m.shape,
			trained: m.values[flat],
		};
		this.theta[axis] = m.values[flat];
		if (axis === "x") this.nextAxis = "y";
		else if (!this.axes.x) this.nextAxis = "x";
		this.matrix.setMarks(this.marksFor(name));
		this.renderAxes();
		this.view.render();
		void this.computeSurface();
		this.requestEval();
	}

	private renderAxes(): void {
		for (const b of this.root.querySelectorAll<HTMLButtonElement>(
			".mx-axis-btn",
		))
			b.classList.toggle("mx-on", b.dataset.axis === this.nextAxis);
		this.el.axes.innerHTML = (["x", "y"] as AxisName[])
			.map((n) => {
				const a = this.axes[n];
				const chip = `<span class="mx-chip mx-${n}">${n.toUpperCase()}</span>`;
				if (!a)
					return `<div>${chip} <span class="mx-muted">not set</span></div>`;
				return `<div>${chip} <span class="mx-mono">${esc(a.param)}[${multiIndex(a.shape, a.index).join(", ")}]</span> <span class="mx-muted">trained ${a.trained.toFixed(4)}</span> <button type="button" class="mx-clear" data-axis="${n}" title="Clear">✕</button></div>`;
			})
			.join("");
		for (const b of this.el.axes.querySelectorAll<HTMLButtonElement>(
			".mx-clear",
		))
			b.addEventListener("click", () => {
				const n = b.dataset.axis as AxisName;
				this.axes[n] = null;
				this.nextAxis = n;
				if (this.activeParam)
					this.matrix.setMarks(this.marksFor(this.activeParam));
				this.renderAxes();
				this.view.render();
				void this.computeSurface();
				this.requestEval();
			});
		this.renderSliders();
	}

	// ------------------------------------------------------------------ surface

	private async computeSurface(): Promise<void> {
		const { x, y } = this.axes;
		const msg = this.el.surfaceMsg;
		if (!this.session || !x || !y) {
			this.surface = null;
			msg.hidden = false;
			msg.textContent =
				x || y ? "Pick the other axis too." : "Pick an X and a Y weight.";
			return;
		}
		const token = ++this.surfaceToken;
		this.surfaceAbort?.abort();
		this.surfaceAbort = new AbortController();
		const over = (this.el.over as HTMLSelectElement).value;
		const steps = Number((this.el.grid as HTMLSelectElement).value);
		msg.hidden = false;
		msg.textContent = `computing ${steps} × ${steps} losses…`;
		try {
			const res = await this.api.surface(
				this.session.id,
				{
					x: { param: x.param, index: x.index },
					y: { param: y.param, index: y.index },
					span: Number((this.el.span as HTMLInputElement).value) || 2,
					steps,
					split:
						over === "sample"
							? this.sample.split
							: ((this.el.ssplit as HTMLSelectElement).value as Split),
					sample: over === "sample" ? this.sample.index : null,
					maxSamples: Number((this.el.max as HTMLInputElement).value) || 256,
				},
				this.surfaceAbort.signal,
			);
			if (token !== this.surfaceToken) return;
			this.surface = res;
			msg.hidden = true;
			this.showSurface(true);
		} catch (e) {
			if ((e as Error).name === "AbortError") return;
			msg.textContent = errText(e);
		}
	}

	private zOf(loss: number): number {
		return (this.el.log as HTMLInputElement).checked
			? Math.log10(Math.max(loss, 1e-12))
			: loss;
	}

	private lossOf(z: number): number {
		return (this.el.log as HTMLInputElement).checked ? 10 ** z : z;
	}

	private showSurface(resetWalker: boolean): void {
		const s = this.surface;
		if (!s) return;
		const rows = s.z.map((r) => r.map((v) => this.zOf(v)));
		const hf = Heightfield.fromRows(
			rows,
			[s.xs[0], s.xs[s.xs.length - 1]],
			[s.ys[0], s.ys[s.ys.length - 1]],
		);
		const canvas = this.el.surfaceCanvas as HTMLCanvasElement;
		if (!this.chart) {
			this.chart = new SurfaceChart(canvas, hf, {
				background: null,
				contours: 12,
				walker: { x: this.theta.x, y: this.theta.y },
				walkerColor: "#ffffff",
				trailColor: "#e0201b",
				keyboard: true,
				view: { yaw: -35, pitch: 38, distance: 4.3 },
				descent: { lr: 0.05, momentum: 0.9, maxStep: 0.02 },
				onWalk: (w) => {
					this.theta = { x: w.x, y: w.y };
					this.renderSliders(true);
					this.requestEval();
					this.readout(w.x, w.y, w.z, "ball");
				},
				onHover: (p) => {
					if (p) this.readout(p.x, p.y, p.z, "hover");
				},
			});
		} else {
			this.chart.setData(hf);
			if (resetWalker) this.chart.clearTrail();
		}
		const [x0, x1] = hf.xRange;
		const [y0, y1] = hf.yRange;
		const inX = this.theta.x >= x0 && this.theta.x <= x1;
		const inY = this.theta.y >= y0 && this.theta.y <= y1;
		this.chart.setWalker(
			inX ? this.theta.x : s.trained.x,
			inY ? this.theta.y : s.trained.y,
		);
		this.renderSliders();
	}

	private readout(x: number, y: number, z: number, what: string): void {
		const s = this.surface;
		const loss = this.lossOf(z);
		this.el.readout.textContent = `${what}: X ${x.toFixed(3)}, Y ${y.toFixed(3)} → loss ${loss.toPrecision(4)}${s ? ` · trained ${s.trained.loss.toPrecision(4)} · ${s.samples} input${s.samples === 1 ? "" : "s"}, ${s.method} ${Math.round(s.ms)} ms` : ""}`;
	}

	private resetTheta(): void {
		for (const n of ["x", "y"] as AxisName[]) {
			const a = this.axes[n];
			if (a) this.theta[n] = a.trained;
		}
		this.chart?.stopDescent();
		this.chart?.clearTrail();
		if (this.chart && this.axes.x && this.axes.y)
			this.chart.setWalker(this.theta.x, this.theta.y);
		this.renderSliders();
		this.requestEval();
	}

	private renderSliders(valuesOnly = false): void {
		const host = this.el.sliders;
		const range = (n: AxisName): [number, number] => {
			const s = this.surface;
			if (s)
				return n === "x"
					? [s.xs[0], s.xs[s.xs.length - 1]]
					: [s.ys[0], s.ys[s.ys.length - 1]];
			const a = this.axes[n];
			const span = Number((this.el.span as HTMLInputElement).value) || 2;
			return a ? [a.trained - span, a.trained + span] : [-1, 1];
		};
		if (valuesOnly) {
			for (const n of ["x", "y"] as AxisName[]) {
				const r = host.querySelector<HTMLInputElement>(
					`input[type=range][data-axis=${n}]`,
				);
				const t = host.querySelector<HTMLInputElement>(
					`input[type=number][data-axis=${n}]`,
				);
				if (r) r.value = String(this.theta[n]);
				if (t) t.value = this.theta[n].toFixed(4);
			}
			return;
		}
		host.innerHTML = (["x", "y"] as AxisName[])
			.filter((n) => this.axes[n])
			.map((n) => {
				const [lo, hi] = range(n);
				return `<div class="mx-slider"><span class="mx-chip mx-${n}">${n.toUpperCase()}</span>
<input type="range" data-axis="${n}" min="${lo}" max="${hi}" step="${(hi - lo) / 400}" value="${this.theta[n]}">
<input type="number" data-axis="${n}" step="0.01" value="${this.theta[n].toFixed(4)}"></div>`;
			})
			.join("");
		for (const i of host.querySelectorAll<HTMLInputElement>("input"))
			i.addEventListener("input", () => {
				const n = i.dataset.axis as AxisName;
				const v = Number(i.value);
				if (!Number.isFinite(v)) return;
				this.theta[n] = v;
				if (this.chart && this.surface && this.axes.x && this.axes.y)
					this.chart.setWalker(this.theta.x, this.theta.y);
				else this.requestEval();
				this.renderSliders(true);
			});
	}

	// ------------------------------------------------------------------ effect on one input

	private setSample(index: number): void {
		const total = this.samples[this.sample.split]?.total ?? 1;
		const i = Math.max(0, Math.min(total - 1, Math.round(index)));
		this.sample.index = i;
		(this.el.index as HTMLInputElement).value = String(i);
		this.renderInput();
		this.requestEval();
		if ((this.el.over as HTMLSelectElement).value === "sample")
			void this.computeSurface();
	}

	private overrides(): Override[] {
		const out: Override[] = [];
		for (const n of ["x", "y"] as AxisName[]) {
			const a = this.axes[n];
			if (a) out.push({ param: a.param, index: a.index, value: this.theta[n] });
		}
		return out;
	}

	/** Node whose output is shown: the selected node, or the last node of a collapsed module. */
	private probeNode(): string | null {
		const it = this.selected;
		if (!it || !this.layout || !this.graph) return null;
		if (it.node) return it.node.op === "output" ? null : it.node.name;
		let last: string | null = null;
		for (const n of this.graph.nodes)
			if (this.layout.owner.get(n.name) === it.id && n.shape) last = n.name;
		return last;
	}

	private requestEval(): void {
		if (this.evalState.busy) {
			this.evalState.dirty = true;
			return;
		}
		void this.runEval();
	}

	private async runEval(): Promise<void> {
		if (!this.session) return;
		this.evalState.busy = true;
		this.evalState.dirty = false;
		const node = this.probeNode();
		try {
			const res = await this.api.evaluate(this.session.id, {
				split: this.sample.split,
				sample: this.sample.index,
				overrides: this.overrides(),
				nodes: node ? [node] : [],
				field: this.session.dataset.kind === "points2d",
			});
			this.lastEval = res;
			this.renderInput();
			this.renderOutput();
			this.renderActivation();
		} catch (e) {
			this.el.output.textContent = errText(e);
		} finally {
			this.evalState.busy = false;
			if (this.evalState.dirty) void this.runEval();
		}
	}

	private renderInput(): void {
		const s = this.session;
		if (!s) return;
		const host = this.el.input;
		const list = this.samples[this.sample.split];
		const item =
			list?.items.find((i) => i.index === this.sample.index) ??
			this.lastEval?.sample;
		if (s.dataset.kind === "points2d") {
			if (!this.points || !host.contains(this.points.canvas)) {
				host.innerHTML = "";
				this.points = new PointsCanvas(host, {
					onPick: (i) => this.setSample(i),
					size: 240,
				});
			}
			this.points.set(
				list?.items ?? [],
				this.lastEval?.field ?? null,
				this.sample.index,
			);
			return;
		}
		this.points = null;
		if (!item) {
			host.innerHTML = "";
			return;
		}
		if (s.dataset.kind === "image") {
			host.innerHTML = `<canvas class="mx-img"></canvas><div class="mx-muted">target <b>${esc(s.dataset.classNames[item.y as number] ?? String(item.y))}</b></div>`;
			const c = host.querySelector("canvas");
			if (c) drawImage(c, item.x as number[][][]);
			return;
		}
		const toks = (xs: number[], cls = "") =>
			xs.map((t) => `<span class="mx-tok ${cls}">${t}</span>`).join("");
		host.innerHTML = `<div class="mx-seq"><span class="mx-muted">input</span>${toks(item.x as number[])}</div>
<div class="mx-seq"><span class="mx-muted">target</span>${toks(item.y as number[])}</div>`;
	}

	private renderOutput(): void {
		const s = this.session;
		const r = this.lastEval;
		if (!s || !r) return;
		// Red = worse: a higher loss, or (goodIfUp) a lower accuracy.
		const delta = (a: number, b: number, goodIfUp = false) => {
			const d = b - a;
			const worse = goodIfUp ? d < 0 : d > 0;
			const cls = Math.abs(d) < 1e-9 ? "mx-muted" : worse ? "mx-up" : "mx-down";
			return `<span class="${cls}">${d >= 0 ? "+" : ""}${d.toPrecision(3)}</span>`;
		};
		const trained = s.metrics[this.sample.split];
		let html = `<table class="mx-loss"><tr><th></th><th>trained</th><th>moved</th><th></th></tr>
<tr><td>loss, this input</td><td>${r.base.loss.toPrecision(4)}</td><td>${r.current.loss.toPrecision(4)}</td><td>${delta(r.base.loss, r.current.loss)}</td></tr>
<tr><td>loss, ${this.sample.split} split</td><td>${trained.loss.toPrecision(4)}</td><td>${r.split.loss.toPrecision(4)}</td><td>${delta(trained.loss, r.split.loss)}</td></tr>
<tr><td>accuracy, ${this.sample.split}</td><td>${(100 * trained.accuracy).toFixed(1)}%</td><td>${(100 * r.split.accuracy).toFixed(1)}%</td><td>${delta(100 * trained.accuracy, 100 * r.split.accuracy, true)}</td></tr></table>`;
		if (s.dataset.kind === "sequence") {
			const target = r.sample.y as number[];
			const pc = r.current.pred as number[];
			const pb = r.base.pred as number[];
			const probs = r.current.probs as number[][];
			const bprobs = r.base.probs as number[][];
			html += `<div class="mx-seq"><span class="mx-muted">predicted</span>${pc
				.map(
					(t, i) =>
						`<span class="mx-tok ${t === target[i] ? "mx-good" : "mx-bad"}" title="trained model: ${pb[i]}">${t}</span>`,
				)
				.join("")}</div>
<div class="mx-seq"><span class="mx-muted">p(target)</span>${target
				.map(
					(t, i) =>
						`<span class="mx-tok mx-small" title="trained ${bprobs[i][t].toFixed(4)}">${probs[i][t].toFixed(2)}</span>`,
				)
				.join("")}</div>`;
		} else {
			const probs = r.current.probs as number[];
			const base = r.base.probs as number[];
			const y = r.sample.y as number;
			html += `<div class="mx-bars">${probs
				.map((p, k) => {
					const name = s.dataset.classNames[k] ?? String(k);
					const col = CLASS_COLOURS[k % CLASS_COLOURS.length];
					return `<div class="mx-barrow"><span class="mx-barname">${k === y ? "★ " : ""}${esc(name)}</span>
<span class="mx-pbar"><span class="mx-pbar-base" style="width:${(100 * base[k]).toFixed(1)}%"></span><span class="mx-pbar-cur" style="width:${(100 * p).toFixed(1)}%;background:${col}"></span></span>
<span class="mx-mono">${p.toFixed(3)}</span></div>`;
				})
				.join(
					"",
				)}<div class="mx-muted mx-small">bar = with the moved weights · outline = trained · ★ = target</div></div>`;
		}
		this.el.output.innerHTML = html;
	}

	private renderActivation(): void {
		const node = this.probeNode();
		const r = this.lastEval;
		const name = this.el.actName;
		if (!node || !r || !r.current.activations[node]) {
			name.textContent = node
				? "…"
				: "Click a node to see its output for this input.";
			this.activation.set(null);
			return;
		}
		const cur = r.current.activations[node];
		const base = r.base.activations[node];
		const flat = cur.values.flat();
		const values =
			this.showDelta && base
				? flat.map((v, i) => v - base.values.flat()[i])
				: flat;
		const cut =
			cur.rows > cur.values.length || cur.cols > (cur.values[0]?.length ?? 0)
				? " (first 64 × 64)"
				: "";
		name.innerHTML = `<b class="mx-mono">${esc(node)}</b> <span class="mx-muted">output ${esc(shapeText(cur.shape))} as ${cur.rows} × ${cur.cols}${cut}${this.showDelta ? " · moved − trained" : ""}</span>`;
		this.activation.set({
			rows: cur.values.length,
			cols: cur.values[0]?.length ?? 0,
			values,
		});
	}
}

/** Modules one level inside a list (layers.0, layers.1) or directly under the root. */
function blockModules(graph: FxGraph): Set<string> {
	const scopes = new Set<string>();
	for (const n of graph.nodes) {
		const parts = n.scope ? n.scope.split(".") : [];
		for (let i = 1; i <= parts.length; i++)
			scopes.add(parts.slice(0, i).join("."));
	}
	const byPath = new Map(graph.modules.map((m) => [m.path, m]));
	const out = new Set<string>();
	for (const p of scopes) {
		const m = byPath.get(p);
		if (!m || boxRole(m.cls) === "list") continue;
		const parent = m.parent ?? "";
		if (parent === "" || boxRole(byPath.get(parent)?.cls ?? "") === "list")
			out.add(p);
	}
	return out;
}

function shortParam(p: string, it: Item): string {
	const base = it.node?.module ?? it.module?.path ?? "";
	return base && p.startsWith(`${base}.`) ? p.slice(base.length + 1) : p;
}

function errText(e: unknown): string {
	if (e instanceof ApiError) return `server: ${e.message}`;
	if (e instanceof Error) return e.message;
	return String(e);
}
