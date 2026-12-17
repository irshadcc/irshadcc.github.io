// Typed client for the model explorer server (server/model_explorer/app.py).
// Every call goes to `${base}/api/...`; errors carry the server's `detail` message.

export interface CatalogModel {
	name: string;
	kinds: string[];
	description: string;
	trainSteps: number;
}

export interface Catalog {
	models: CatalogModel[];
	datasets: { name: string; kind: DatasetKind }[];
}

export type DatasetKind = "points2d" | "image" | "sequence";

export interface DatasetInfo {
	name: string;
	kind: DatasetKind;
	description: string;
	numClasses: number;
	classNames: string[];
	inputShape: number[];
	sizes: { train: number; test: number };
	length?: number;
	vocab?: number;
}

export interface SplitMetrics {
	loss: number;
	accuracy: number;
}

export interface SessionInfo {
	id: string;
	model: CatalogModel;
	dataset: DatasetInfo;
	seed: number;
	trainSteps: number;
	trainHistory: number[];
	metrics: { train: SplitMetrics; test: SplitMetrics };
	numParams: number;
}

export type FxOp =
	| "placeholder"
	| "get_attr"
	| "call_module"
	| "call_function"
	| "call_method"
	| "output";

/** Shape of a node's output: a tensor shape, a list of them (tuples), or null (not a tensor). */
export type FxShape = number[] | FxShape[] | null;

export interface FxNode {
	name: string;
	op: FxOp;
	/** Qualified target: "torch.softmax", "operator.add", a method name or a module path. */
	target: string;
	/** Short label: the module class for call_module, "+" for operator.add, "softmax", ... */
	label: string;
	/** Module the node runs in ("" = the root); for call_module, the leaf's parent. */
	scope: string;
	/** For call_module: the leaf module called. */
	module: string | null;
	/** Names of the nodes whose outputs this node reads, in argument order. */
	inputs: string[];
	/** Arguments as short text (constants shown as values). */
	args: string;
	shape: FxShape;
	dtype: string | null;
	/** Parameters this node reads (qualified names). */
	params: string[];
}

export interface FxModule {
	path: string;
	cls: string;
	parent: string | null;
	numParams: number;
}

export interface FxParameter {
	name: string;
	shape: number[];
	numel: number;
	mean: number;
	std: number;
	min: number;
	max: number;
}

export interface FxGraph {
	nodes: FxNode[];
	modules: FxModule[];
	parameters: FxParameter[];
	code: string;
}

export interface ParamMatrix {
	name: string;
	shape: number[];
	rows: number;
	cols: number;
	/** Row-major values of the rows × cols view; flat index = r * cols + c. */
	values: number[];
	std: number;
	min: number;
	max: number;
}

export interface Sample {
	index: number;
	x: unknown;
	y: number | number[];
	pred?: number | number[];
	loss?: number;
}

export interface SampleList {
	split: Split;
	total: number;
	offset: number;
	items: Sample[];
}

export type Split = "train" | "test";

export interface ParamRef {
	param: string;
	/** Flat index into the parameter. */
	index: number;
}

export interface Override extends ParamRef {
	value: number;
}

export interface SurfaceRequest {
	x: ParamRef;
	y: ParamRef;
	xRange?: [number, number];
	yRange?: [number, number];
	span?: number;
	steps?: number;
	split?: Split;
	sample?: number | null;
	maxSamples?: number;
}

export interface SurfaceResult {
	xs: number[];
	ys: number[];
	/** z[j][i]: loss with x = xs[i], y = ys[j]. */
	z: number[][];
	trained: { x: number; y: number; loss: number };
	samples: number;
	method: "vmap" | "loop";
	ms: number;
}

export interface Matrix {
	shape: number[];
	rows: number;
	cols: number;
	/** Rows of values (at most 64 × 64 of the full matrix). */
	values: number[][];
	min: number;
	max: number;
}

export interface RunResult {
	loss: number;
	/** Class probabilities: [C] for one label, [T][V] for a sequence. */
	probs: number[] | number[][];
	pred: number | number[];
	activations: Record<string, Matrix>;
}

export interface Field {
	n: number;
	xRange: [number, number];
	yRange: [number, number];
	/** n × n × C class probabilities, row j (y) then column i (x) then class. */
	probs: number[];
}

export interface EvaluateResult {
	sample: Sample;
	base: RunResult;
	current: RunResult;
	split: SplitMetrics;
	field: Field | null;
}

export class ApiError extends Error {
	constructor(
		message: string,
		readonly status: number,
	) {
		super(message);
	}
}

export class ExplorerApi {
	constructor(readonly base: string) {}

	private async call<T>(
		path: string,
		body?: unknown,
		signal?: AbortSignal,
	): Promise<T> {
		const res = await fetch(`${this.base.replace(/\/$/, "")}/api${path}`, {
			method: body === undefined ? "GET" : "POST",
			headers:
				body === undefined ? undefined : { "content-type": "application/json" },
			body: body === undefined ? undefined : JSON.stringify(body),
			signal,
		});
		if (!res.ok) {
			let msg = `${res.status} ${res.statusText}`;
			try {
				const j = await res.json();
				if (j.detail)
					msg =
						typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
			} catch {
				// not JSON
			}
			throw new ApiError(msg, res.status);
		}
		return (await res.json()) as T;
	}

	catalog(): Promise<Catalog> {
		return this.call("/catalog");
	}

	load(
		model: string,
		dataset: string,
		opts: { seed?: number; steps?: number } = {},
	): Promise<SessionInfo> {
		return this.call("/sessions", { model, dataset, ...opts });
	}

	graph(sid: string): Promise<FxGraph> {
		return this.call(`/sessions/${encodeURIComponent(sid)}/graph`);
	}

	parameter(sid: string, name: string): Promise<ParamMatrix> {
		return this.call(
			`/sessions/${encodeURIComponent(sid)}/parameters/${encodeURIComponent(name)}`,
		);
	}

	samples(
		sid: string,
		split: Split,
		offset = 0,
		limit = 1000,
	): Promise<SampleList> {
		return this.call(
			`/sessions/${encodeURIComponent(sid)}/samples?split=${split}&offset=${offset}&limit=${limit}`,
		);
	}

	surface(
		sid: string,
		req: SurfaceRequest,
		signal?: AbortSignal,
	): Promise<SurfaceResult> {
		return this.call(
			`/sessions/${encodeURIComponent(sid)}/surface`,
			req,
			signal,
		);
	}

	evaluate(
		sid: string,
		req: {
			split: Split;
			sample: number;
			overrides: Override[];
			nodes: string[];
			field?: boolean;
		},
		signal?: AbortSignal,
	): Promise<EvaluateResult> {
		return this.call(
			`/sessions/${encodeURIComponent(sid)}/evaluate`,
			req,
			signal,
		);
	}
}

/** "layers.0.mlp.up_proj.weight", flat index 37 of shape [64, 32] → "[1, 5]". */
export function multiIndex(shape: number[], flat: number): number[] {
	const out: number[] = [];
	let rest = flat;
	for (let d = shape.length - 1; d >= 0; d--) {
		out.unshift(rest % shape[d]);
		rest = Math.floor(rest / shape[d]);
	}
	return out;
}

export function refLabel(ref: ParamRef, shape?: number[]): string {
	const idx = shape
		? multiIndex(shape, ref.index).join(", ")
		: String(ref.index);
	return `${ref.param}[${idx}]`;
}
