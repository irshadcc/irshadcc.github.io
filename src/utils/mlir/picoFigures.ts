// Figure data for the "Build a tensor language with MLIR" post: the compiler's stages (BoxDiagram),
// recursive descent building a syntax tree and rewrite patterns firing (AlgoSteps), and IR
// generation (JaxprSteps, with the IR taken from picoStages.ts).
import type {
	AlgoFigure,
	AlgoStep,
	GraphEdge,
	GraphNode,
} from "../algorithms/algoScene";
import type { JaxprStepsData } from "../compiler/jaxprSteps";
import { upTo } from "../compiler/jaxprSteps";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { PICO_STAGES } from "./picoStages";

// ---------------------------------------------------------------------------------------------
// The stages of the compiler

export const compilerNodes: BoxNode[] = [
	{
		id: "source",
		label: "Source",
		sub: "layer.pico",
		col: 0,
		row: 0,
		group: 0,
		note: "The text the programmer writes.",
	},
	{
		id: "ast",
		label: "Syntax tree",
		sub: "Parser.cpp",
		col: 1,
		row: 0,
		group: 0,
		note: "Step 1. The text's structure as C++ objects: this is a product, and its left side is that sum. No shapes are checked yet.",
	},
	{
		id: "pico",
		label: "pico dialect",
		sub: "IRGen.cpp",
		col: 2,
		row: 0,
		group: 1,
		note: "Steps 2 to 4. The same program as MLIR operations that we define, such as <code>pico.matmul</code>. Shapes are inferred and checked here, and whole-tensor simplifications run here.",
	},
	{
		id: "linalg",
		label: "linalg, tensors",
		sub: "LowerToLinalg.cpp",
		col: 2,
		row: 1,
		group: 2,
		note: "Step 5. The last stage that needs code of ours. Operations become descriptions of loop nests in a dialect that ships with MLIR.",
	},
	{
		id: "loops",
		label: "Buffers, loops",
		sub: "MLIR's passes",
		col: 1,
		row: 1,
		group: 2,
		note: "Step 6. Tensors get memory, and the loop nests are written out with loads and stores.",
	},
	{
		id: "llvm",
		label: "Machine code",
		sub: "LLVM's JIT",
		col: 0,
		row: 1,
		group: 3,
		note: "Step 6. The LLVM dialect, then LLVM IR, then instructions in memory that <code>picoc</code> jumps to.",
	},
];

export const compilerEdges: BoxEdge[] = [
	{ from: "source", to: "ast" },
	{ from: "ast", to: "pico" },
	{ from: "pico", to: "linalg" },
	{ from: "linalg", to: "loops" },
	{ from: "loops", to: "llvm" },
];

// ---------------------------------------------------------------------------------------------
// Parsing: run Parser.cpp's expression rules on a short input and record each finished node.

interface TreeNode {
	id: number;
	text: string;
	rule: string;
	kids: TreeNode[];
	/** Tokens covered: [from, to). */
	from: number;
	to: number;
}

/** Parses names, calls, (), ', * @ + -, and returns the nodes in the order they are finished. */
export function parseTrace(src: string): {
	tokens: string[];
	root: TreeNode;
	done: TreeNode[];
} {
	const tokens = src.match(/[A-Za-z_]\w*|\d+(?:\.\d+)?|\S/g) ?? [];
	const done: TreeNode[] = [];
	let p = 0;
	const finish = (
		text: string,
		rule: string,
		kids: TreeNode[],
		from: number,
	): TreeNode => {
		const n = { id: done.length, text, rule, kids, from, to: p };
		done.push(n);
		return n;
	};
	const expect = (t: string) => {
		if (tokens[p++] !== t) throw new Error(`parseTrace: expected ${t}`);
	};
	const binary = (ops: string, rule: string, operand: () => TreeNode) => () => {
		const from = p;
		let lhs = operand();
		while (p < tokens.length && ops.includes(tokens[p])) {
			const op = tokens[p++];
			const rhs = operand();
			lhs = finish(op, rule, [lhs, rhs], from);
		}
		return lhs;
	};
	const primary = (): TreeNode => {
		const from = p;
		if (tokens[p] === "(") {
			p++;
			const e = expr();
			expect(")");
			return e;
		}
		const name = tokens[p++];
		if (!/^\w/.test(name ?? ""))
			throw new Error(`parseTrace: unexpected ${name}`);
		if (tokens[p] !== "(") return finish(name, "primary", [], from);
		p++;
		const args: TreeNode[] = [];
		while (tokens[p] !== ")") {
			args.push(expr());
			if (tokens[p] === ",") p++;
		}
		expect(")");
		return finish(name, "primary", args, from);
	};
	const postfix = (): TreeNode => {
		const from = p;
		let e = primary();
		while (tokens[p] === "'") {
			p++;
			e = finish("'", "postfix", [e], from);
		}
		return e;
	};
	const term = binary("*@", "term", postfix);
	const expr: () => TreeNode = binary("+-", "expr", term);
	const root = expr();
	if (p !== tokens.length) throw new Error("parseTrace: trailing tokens");
	return { tokens, root, done };
}

export function parseFigure(
	src: string,
	notes: string[],
	title: string,
): AlgoFigure {
	const { tokens, root, done } = parseTrace(src);
	if (notes.length !== done.length + 1)
		throw new Error(`parseFigure: need ${done.length + 1} notes`);
	// Leaves go left to right; a parent sits above the middle of its children.
	const pos = new Map<number, { x: number; y: number }>();
	let leaves = 0;
	let depth = 0;
	const place = (n: TreeNode, d: number): number => {
		depth = Math.max(depth, d);
		const xs = n.kids.map((k) => place(k, d + 1));
		const x = xs.length ? (xs[0] + xs[xs.length - 1]) / 2 : 60 + 110 * leaves++;
		pos.set(n.id, { x, y: 30 + d * 58 });
		return x;
	};
	place(root, 0);
	const w = Math.max(300, 120 + 110 * (leaves - 1));
	const h = 60 + depth * 58;
	const steps: AlgoStep[] = [-1, ...done.map((n) => n.id)].map((now, s) => {
		const cur = done[now];
		const nodes: GraphNode[] = done
			.filter((n) => n.id <= now)
			.map((n) => ({
				id: String(n.id),
				...(pos.get(n.id) ?? { x: 0, y: 0 }),
				t: n.text,
				w: 54,
				tone: n.id === now ? "hot" : "",
			}));
		const edges: GraphEdge[] = done
			.filter((n) => n.id <= now)
			.flatMap((n) =>
				n.kids.map((k) => ({ a: String(n.id), b: String(k.id) })),
			);
		return {
			label: cur ? cur.text : "tokens",
			note: notes[s],
			panels: [
				{
					kind: "grid",
					title: "tokens",
					cells: [
						tokens.map((t, i) => ({
							t,
							tone: cur && i >= cur.from && i < cur.to ? "hot" : "",
						})),
					],
				},
				{ kind: "graph", title: "syntax tree", w, h, nodes, edges },
			],
		};
	});
	return { title, steps };
}

export const layerParse = parseFigure(
	"relu(x @ w + b)",
	[
		"The lexer has cut the text into tokens. The parser now reads them from left to right, looking only at the next one.",
		"parsePrimary reads relu, sees the ( after it and starts on the argument. That calls parseExpr, which calls parseTerm, and so on down to parsePrimary, which finishes the first node: the variable x.",
		"Back in parseTerm, the next token is @, which parseTerm handles. It asks for the operand on the right and gets w.",
		"parseTerm joins the two. The next token is +, which is not one of its operators, so it returns x @ w as a finished term.",
		"parseExpr does handle +. It asks parseTerm for a right operand and gets b.",
		"parseExpr joins x @ w and b. The product ended up below the sum because parseExpr can only reach it through parseTerm: the grammar's layers are the precedence.",
		"The ) ends the argument, and the call to relu, which was waiting since the first token, is complete.",
	],
	"Parsing relu(x @ w + b)",
);

// ---------------------------------------------------------------------------------------------
// IR generation for the layer function. The IR is picoc's own output.

const layerIr = PICO_STAGES[0].ir
	.split("\n")
	.slice(1, -1)
	.map((l) => l.slice(2));
const rows: [string, string, string, string][] = [
	["x", "%arg0", "tensor<2x3xf32>", "declared"],
	["w", "%arg1", "tensor<3x2xf32>", "declared"],
	["b", "%arg2", "tensor<2xf32>", "declared"],
	["x @ w", "%0", "tensor<2x2xf32>", "matmul's shape rule"],
	["x @ w + b", "%1", "tensor<2x2xf32>", "broadcasting"],
	["relu(x @ w + b)", "%2", "tensor<2x2xf32>", "same as its input"],
];
const table = (n: number, from = n - 1) =>
	rows.slice(0, n).map((cells, i) => ({ cells, hi: i >= from }));

export const irgenSteps: JaxprStepsData = {
	top: {
		title: "syntax tree",
		lines: [
			"Function layer(x: [2, 3], w: [3, 2], b: [2]) -> [2, 2]",
			"  Return",
			"    Call relu",
			"      Binary +",
			"        Binary @",
			"          Variable x",
			"          Variable w",
			"        Variable b",
		],
	},
	bottom: { title: "the pico dialect", lines: layerIr },
	columns: ["expression", "value", "type", "the type comes from"],
	steps: [
		{
			label: "function",
			top: [0],
			shown: [0, layerIr.length - 1],
			bottom: [0],
			rows: table(3, 0),
			note: "The function's parameters become the arguments of its first block, and the symbol table <code>variables</code> maps each name to its value.",
		},
		{
			label: "x @ w",
			top: [4, 5, 6],
			shown: upTo(2, layerIr.length - 1),
			bottom: [1],
			rows: table(4),
			note: "<code>emit</code> has gone down through the return, the call and the sum without creating anything, because each of them needs its operands first. The variables are only looked up. The product is the first operation: a 2 × 3 matrix times a 3 × 2 one gives 2 × 2.",
		},
		{
			label: "+ b",
			top: [3, 7],
			shown: upTo(3, layerIr.length - 1),
			bottom: [2],
			rows: table(5),
			note: "The sum uses <code>%0</code> and <code>%arg2</code>. Their shapes differ, so broadcasting stretches the two biases over both rows.",
		},
		{
			label: "relu",
			top: [2],
			shown: upTo(4, layerIr.length - 1),
			bottom: [3],
			rows: table(6),
			note: "<code>relu</code> keeps the shape of its input.",
		},
		{
			label: "return",
			top: [1],
			shown: upTo(layerIr.length),
			bottom: [4],
			rows: table(6, 6),
			note: "The type of <code>%2</code> is compared with the declared result, <code>[2, 2]</code>. They agree, so the function is complete.",
		},
	],
};

// ---------------------------------------------------------------------------------------------
// Two rewrites on (b' @ a')'. The first and last graphs are picoc's --emit=pico and --emit=opt
// output; the one between is what MatMulOfTransposes leaves behind.

const box = (
	id: string,
	t: string,
	x: number,
	y: number,
	shape: string,
	tone: GraphNode["tone"] = "",
): GraphNode => ({
	id,
	t: `${t} ${shape}`,
	x,
	y,
	w: 124,
	tone,
});
const wire = (
	a: string,
	b: string,
	tone: GraphEdge["tone"] = "",
): GraphEdge => ({
	a,
	b,
	tone,
	directed: true,
});

export const rewriteFigure: AlgoFigure = {
	title: "Simplifying (b' @ a')'",
	steps: [
		{
			label: "as written",
			note: "Three transposes and a product. Values flow downwards. MatMulOfTransposes matches the highlighted operations: a matmul whose operands are both transposes that nothing else uses.",
			panels: [
				{
					kind: "graph",
					w: 340,
					h: 290,
					nodes: [
						box("b", "b", 90, 24, "3×4"),
						box("a", "a", 250, 24, "2×3"),
						box("tb", "transpose", 90, 100, "4×3", "hot"),
						box("ta", "transpose", 250, 100, "3×2", "hot"),
						box("m", "matmul", 170, 176, "4×2", "hot"),
						box("t", "transpose", 170, 252, "2×4"),
					],
					edges: [
						wire("b", "tb"),
						wire("a", "ta"),
						wire("tb", "m"),
						wire("ta", "m"),
						wire("m", "t"),
					],
				},
			],
		},
		{
			label: "pattern",
			note: "The pattern replaced them with one product and one transpose. That put two transposes in a row, which the code never contained. TransposeOp::fold now matches.",
			panels: [
				{
					kind: "graph",
					w: 340,
					h: 290,
					nodes: [
						box("a", "a", 90, 24, "2×3"),
						box("b", "b", 250, 24, "3×4"),
						box("m", "matmul", 170, 100, "2×4"),
						box("t1", "transpose", 170, 176, "4×2", "hot"),
						box("t", "transpose", 170, 252, "2×4", "hot"),
					],
					edges: [
						wire("a", "m"),
						wire("b", "m"),
						wire("m", "t1"),
						wire("t1", "t"),
					],
				},
			],
		},
		{
			label: "fold",
			note: "The fold replaced the second transpose with the first one's input. The first transpose then had no users and was deleted, because it is Pure. What is left is a @ b.",
			panels: [
				{
					kind: "graph",
					w: 340,
					h: 290,
					nodes: [
						box("a", "a", 90, 24, "2×3"),
						box("b", "b", 250, 24, "3×4"),
						box("m", "matmul", 170, 100, "2×4", "good"),
					],
					edges: [wire("a", "m"), wire("b", "m")],
				},
			],
		},
	],
};
