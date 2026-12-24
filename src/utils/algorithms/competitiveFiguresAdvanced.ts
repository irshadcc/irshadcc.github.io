// Figures of the competitive programming post, second half (matching to regret heaps). Every
// builder runs the algorithm it draws on a small input and records one step per decision.
import type {
	AlgoFigure,
	AlgoStep,
	Cell,
	GraphEdge,
	GraphNode,
	Tone,
} from "./algoScene";

const cell = (t: string | number, tone: Tone = ""): Cell => ({ t, tone });

// ------------------------------------------------------------- 10. bipartite matching

/** First sample of "Mission Improbable". */
export const crateGrid = [
	[1, 4, 0, 5, 2],
	[2, 1, 2, 0, 1],
	[0, 2, 3, 4, 4],
	[0, 3, 0, 3, 1],
	[1, 2, 2, 1, 1],
];

export function crateFigure(h = crateGrid): AlgoFigure {
	const rowMax = h.map((r) => Math.max(...r));
	const colMax = h[0].map((_, j) => Math.max(...h.map((r) => r[j])));
	const total = h.flat().reduce((a, b) => a + b, 0);
	const piles = h.flat().filter((x) => x > 0).length;
	const grid = (rows: Cell[][], title: string): AlgoStep["panels"][number] => ({
		kind: "grid",
		title,
		colHeads: [...colMax.map((x) => `max ${x}`)],
		rowHeads: rowMax.map((x) => `max ${x}`),
		cells: rows,
		cellW: 54,
	});
	const steps: AlgoStep[] = [
		{
			label: "photos",
			note: `${total} crates in ${piles} piles. The front and side cameras see only the maximum of each column and row; the top camera sees which cells are empty.`,
			panels: [
				grid(
					h.map((r, i) =>
						r.map((x, j) =>
							cell(
								x || "",
								x && (x === rowMax[i] || x === colMax[j])
									? "accent"
									: x
										? ""
										: "dim",
							),
						),
					),
					"pile heights, with the maximum of each row and column",
				),
			],
		},
		{
			label: "one each",
			note: `Keep one crate in every non-empty cell so the top view is unchanged: ${piles} crates stay. Every row and column still needs one pile as tall as its maximum.`,
			panels: [
				grid(
					h.map((r) => r.map((x) => cell(x ? 1 : "", x ? "" : "dim"))),
					"what must stay so far",
				),
			],
		},
	];
	const owner = h[0].map(() => -1);
	const augment = (i: number, seen: Set<number>): boolean => {
		for (let j = 0; j < colMax.length; j++) {
			if (seen.has(j) || !h[i][j] || rowMax[i] !== colMax[j]) continue;
			seen.add(j);
			if (owner[j] < 0 || augment(owner[j], seen)) {
				owner[j] = i;
				return true;
			}
		}
		return false;
	};
	rowMax.forEach((_, i) => augment(i, new Set()));
	const nodes: GraphNode[] = [
		...rowMax.map((x, i) => ({
			id: `r${i}`,
			x: 90 + i * 100,
			y: 45,
			t: `row ${i + 1}`,
			sub: "",
			w: 62,
			tone: (owner.includes(i) ? "good" : "") as Tone,
			x0: x,
		})),
		...colMax.map((x, j) => ({
			id: `c${j}`,
			x: 90 + j * 100,
			y: 145,
			t: `col ${j + 1}`,
			sub: `needs ${x}`,
			w: 62,
			tone: (owner[j] >= 0 ? "good" : "") as Tone,
		})),
	];
	const edges: GraphEdge[] = [];
	h.forEach((r, i) =>
		r.forEach((x, j) => {
			if (x && rowMax[i] === colMax[j])
				edges.push({
					a: `r${i}`,
					b: `c${j}`,
					tone: owner[j] === i ? "good" : "",
				});
		}),
	);
	const saved = owner.reduce((s, i) => s + (i >= 0 ? rowMax[i] - 1 : 0), 0);
	steps.push({
		label: "matching",
		note: `A row and a column can share one tall pile if they need the same height and their crossing cell is not empty. A maximum matching (green) pairs ${owner.filter((x) => x >= 0).length} rows with columns.`,
		panels: [
			{
				kind: "graph",
				title: "rows and columns that could share a pile",
				w: 580,
				h: 185,
				nodes,
				edges,
				labels: rowMax.map((x, i) => ({
					x: 90 + i * 100,
					y: 22,
					t: `needs ${x}`,
				})),
			},
		],
	});
	const keep = h.map((r) => r.map((x) => (x ? 1 : 0)));
	const tone = h.map((r) => r.map((): Tone => ""));
	owner.forEach((i, j) => {
		if (i >= 0) {
			keep[i][j] = rowMax[i];
			tone[i][j] = "good";
		}
	});
	rowMax.forEach((x, i) => {
		if (x > 1 && !owner.includes(i)) {
			const j = h[i].findIndex((v, k) => v === x && tone[i][k] === "");
			keep[i][j] = x;
			tone[i][j] = "hot";
		}
	});
	colMax.forEach((x, j) => {
		if (x > 1 && owner[j] < 0) {
			const i = h.findIndex((r, k) => r[j] === x && tone[k][j] === "");
			keep[i][j] = x;
			tone[i][j] = "hot";
		}
	});
	const kept = keep.flat().reduce((a, b) => a + b, 0);
	steps.push({
		label: "rebuilt",
		note: `Green piles serve a row and a column at once, orange ones only one of them. ${kept} crates stay, so ${total} − ${kept} = ${total - kept} can be stolen. Sharing saved ${saved} crates.`,
		panels: [
			grid(
				keep.map((r, i) =>
					r.map((x, j) => cell(x || "", x ? tone[i][j] : "dim")),
				),
				"piles after the theft: same three photographs",
			),
		],
	});
	return { title: "One tall pile can satisfy two cameras", steps };
}

// ------------------------------------------------------------------ 11. minimum cut

export function cutFigure(
	cost = [1, 5, 2, 2],
	edges: [number, number, number][] = [
		[1, 3, 4],
		[1, 4, 4],
		[3, 4, 5],
		[3, 2, 2],
		[4, 2, 2],
	],
): AlgoFigure {
	const n = cost.length;
	const m = edges.length;
	const S = n + m;
	const T = S + 1;
	type E = { a: number; b: number; cap: number; flow: number };
	const arcs: E[] = [];
	const INF = Number.POSITIVE_INFINITY;
	edges.forEach(([u, v, w], i) => {
		arcs.push({ a: S, b: n + i, cap: w, flow: 0 });
		arcs.push({ a: n + i, b: u - 1, cap: INF, flow: 0 });
		arcs.push({ a: n + i, b: v - 1, cap: INF, flow: 0 });
	});
	cost.forEach((c, v) => arcs.push({ a: v, b: T, cap: c, flow: 0 }));
	const search = (): { seen: Set<number>; path: [E, boolean][] | null } => {
		const prev = new Map<number, [E, boolean]>();
		const seen = new Set([S]);
		const q = [S];
		for (const u of q)
			for (const e of arcs) {
				if (e.a === u && e.flow < e.cap && !seen.has(e.b)) {
					seen.add(e.b);
					prev.set(e.b, [e, true]);
					q.push(e.b);
				}
				if (e.b === u && e.flow > 0 && !seen.has(e.a)) {
					seen.add(e.a);
					prev.set(e.a, [e, false]);
					q.push(e.a);
				}
			}
		if (!seen.has(T)) return { seen, path: null };
		const path: [E, boolean][] = [];
		for (let v = T; v !== S; ) {
			const step = prev.get(v) as [E, boolean];
			path.unshift(step);
			v = step[1] ? step[0].a : step[0].b;
		}
		return { seen, path };
	};
	const y = (k: number, of: number) => 40 + ((k + 0.5) * 240) / of;
	const id = (v: number) => `n${v}`;
	const draw = (
		tone: (v: number) => Tone,
		etone: (e: E) => Tone,
		title: string,
	): AlgoStep["panels"] => [
		{
			kind: "graph",
			title,
			w: 600,
			h: 300,
			nodes: [
				{ id: id(S), x: 35, y: 160, t: "s", tone: tone(S) },
				...edges.map(([u, v], i) => ({
					id: id(n + i),
					x: 220,
					y: y(i, m),
					t: `edge ${u}–${v}`,
					w: 78,
					tone: tone(n + i),
				})),
				...cost.map((_, v) => ({
					id: id(v),
					x: 410,
					y: y(v, n),
					t: `v${v + 1}`,
					tone: tone(v),
				})),
				{ id: id(T), x: 565, y: 160, t: "t", tone: tone(T) },
			],
			edges: arcs.map((e) => ({
				a: id(e.a),
				b: id(e.b),
				directed: true,
				t: e.cap === INF ? undefined : `${e.flow}/${e.cap}`,
				tone: etone(e),
			})),
			labels: [
				{ x: 125, y: 18, t: "gain" },
				{ x: 315, y: 18, t: "∞" },
				{ x: 490, y: 18, t: "cost" },
			],
		},
	];
	const total = edges.reduce((s, e) => s + e[2], 0);
	const steps: AlgoStep[] = [
		{
			label: "network",
			note: `Cutting s → edge means giving up its weight; cutting v → t means paying for the vertex. The middle arcs are infinite, so an edge cannot be kept without paying for both its ends. All weights together: ${total}.`,
			panels: draw(
				() => "",
				() => "",
				"flow / capacity",
			),
		},
	];
	let flow = 0;
	for (;;) {
		const { seen, path } = search();
		if (!path) {
			const cut = arcs.filter((e) => seen.has(e.a) && !seen.has(e.b));
			const picked = cost.map((_, v) => v).filter((v) => seen.has(v));
			steps.push({
				label: "cut",
				note: `No path from s to t has room left. Green is what s can still reach. The arcs leaving it (red) are the minimum cut: ${cut.map((e) => e.cap).join(" + ") || "none"} = ${flow}. Buy ${picked.length ? picked.map((v) => `v${v + 1}`).join(", ") : "nothing"}: profit ${total} − ${flow} = ${total - flow}.`,
				panels: draw(
					(v) => (seen.has(v) ? "good" : ""),
					(e) => (cut.includes(e) ? "bad" : e.flow ? "accent" : ""),
					"flow / capacity",
				),
			});
			break;
		}
		const room = Math.min(
			...path.map(([e, fwd]) => (fwd ? e.cap - e.flow : e.flow)),
		);
		for (const [e, fwd] of path) e.flow += fwd ? room : -room;
		flow += room;
		const on = new Set(path.map((x) => x[0]));
		steps.push({
			label: `+${room}`,
			note: `Push ${room} along the orange path. Total flow: ${flow}.`,
			panels: draw(
				() => "",
				(e) => (on.has(e) ? "hot" : e.flow ? "accent" : ""),
				"flow / capacity",
			),
		});
	}
	return { title: "Choosing vertices and edges as a minimum cut", steps };
}

// ------------------------------------------------------------------------ 12. 2-SAT

/** Stations with ranges, one complaint and one interference, over thresholds f >= i. */
export function radioFigure(
	M = 4,
	ranges: [number, number][] = [
		[1, 2],
		[3, 4],
		[1, 4],
	],
	complaint: [number, number] = [1, 2],
	conflict: [number, number] = [2, 3],
): AlgoFigure {
	// literals: "+x" is true, "-x" is false; variables f1..f(M+1), s1..sp
	const imp: [string, string][] = [];
	const neg = (l: string) => (l[0] === "+" ? "-" : "+") + l.slice(1);
	const implies = (a: string, b: string) => imp.push([a, b], [neg(b), neg(a)]);
	for (let i = 1; i <= M; i++) implies(`+f${i + 1}`, `+f${i}`);
	ranges.forEach(([l, r], i) => {
		implies(`+s${i + 1}`, `+f${l}`);
		implies(`+s${i + 1}`, `-f${r + 1}`);
	});
	implies(`-s${complaint[0]}`, `+s${complaint[1]}`);
	implies(`+s${conflict[0]}`, `-s${conflict[1]}`);
	const start = new Map<string, string>([
		["f1", "+"],
		[`f${M + 1}`, "-"],
	]);
	const spread = (
		from: string[],
	): { val: Map<string, string>; why: string[]; clash: string } => {
		const val = new Map(start);
		const why: string[] = [];
		const q = [...from];
		for (const l of q) val.set(l.slice(1), l[0]);
		for (const l of q)
			for (const [a, b] of imp) {
				if (a !== l) continue;
				const has = val.get(b.slice(1));
				if (has === undefined) {
					val.set(b.slice(1), b[0]);
					why.push(b);
					q.push(b);
				} else if (has !== b[0]) return { val, why, clash: b.slice(1) };
			}
		return { val, why, clash: "" };
	};
	const human = (l: string) => {
		const k = l.slice(2);
		if (l[1] === "f") return l[0] === "+" ? `f ≥ ${k}` : `f < ${k}`;
		return `station ${k} ${l[0] === "+" ? "on" : "off"}`;
	};
	const table = (
		val: Map<string, string>,
		hot: Set<string>,
	): AlgoStep["panels"] => {
		const c = (v: string): Cell => {
			const x = val.get(v);
			return cell(
				x === undefined ? "?" : x === "+" ? "true" : "false",
				hot.has(v) ? "hot" : x === "+" ? "good" : x === "-" ? "bad" : "dim",
			);
		};
		return [
			{
				kind: "grid",
				title: "threshold variables",
				colHeads: Array.from({ length: M + 1 }, (_, i) => `f ≥ ${i + 1}`),
				cells: [Array.from({ length: M + 1 }, (_, i) => c(`f${i + 1}`))],
				cellW: 68,
			},
			{
				kind: "grid",
				title: "station variables",
				colHeads: ranges.map(([l, r], i) => `${i + 1}: ${l}..${r}`),
				cells: [ranges.map((_, i) => c(`s${i + 1}`))],
				cellW: 68,
			},
		];
	};
	const steps: AlgoStep[] = [
		{
			label: "variables",
			note: `The number f is replaced by ${M + 1} yes/no questions. “f ≥ 1” is always true and “f ≥ ${M + 1}” always false. Station ${complaint[0]} or ${complaint[1]} must be on; ${conflict[0]} and ${conflict[1]} may not both be on.`,
			panels: table(new Map(start), new Set()),
		},
	];
	for (const s of [complaint[1], complaint[0]]) {
		const { val, why } = spread([`+s${s}`]);
		steps.push({
			label: `try ${s} on`,
			note: `Switch station ${s} on and follow the implications: ${why.map(human).join(", then ")}. ${s === complaint[1] ? `Station ${conflict[1]} is forced off by interference.` : `Station ${complaint[1]} is forced off because its range starts at ${ranges[complaint[1] - 1][0]}.`}`,
			panels: table(val, new Set([`s${s}`])),
		});
	}
	const both = ranges[0][1] + 1;
	const clash = spread([`+s${complaint[0]}`, `+s${complaint[1]}`]);
	steps.push({
		label: "both on",
		note: `Stations ${complaint[0]} and ${complaint[1]} together need f < ${both} and f ≥ ${ranges[1][0]}: ${clash.clash ? `“${human(`+${clash.clash}`)}” would have to be true and false` : "no clash"}. 2-SAT finds such contradictions by looking for a variable in the same strongly connected component as its negation.`,
		panels: table(clash.val, new Set(clash.clash ? [clash.clash] : [])),
	});
	return { title: "A number written as a row of thresholds", steps };
}

// ------------------------------------------------------- 13. centroid decomposition

const treeXY: [number, number][] = [
	[60, 40],
	[130, 75],
	[60, 120],
	[215, 75],
	[300, 45],
	[300, 115],
	[385, 115],
	[470, 75],
	[470, 155],
	[555, 60],
	[215, 155],
];
const treeEdges: [number, number][] = [
	[1, 2],
	[3, 2],
	[2, 4],
	[4, 5],
	[4, 6],
	[6, 7],
	[7, 8],
	[7, 9],
	[8, 10],
	[4, 11],
];

export function centroidFigure(
	xy = treeXY,
	edges = treeEdges,
	red = [1, 10],
	ask = 9,
): AlgoFigure {
	const n = xy.length;
	const adj = Array.from({ length: n + 1 }, () => [] as number[]);
	for (const [a, b] of edges) {
		adj[a].push(b);
		adj[b].push(a);
	}
	const gone = new Set<number>();
	const level = new Map<number, number>();
	const up = new Map<number, number>();
	const comp = (r: number) => {
		const out = [r];
		const seen = new Set(out);
		for (const u of out)
			for (const v of adj[u])
				if (!seen.has(v) && !gone.has(v)) {
					seen.add(v);
					out.push(v);
				}
		return out;
	};
	const dist = (a: number, b: number) => {
		const d = new Map([[a, 0]]);
		const q = [a];
		for (const u of q)
			for (const v of adj[u])
				if (!d.has(v)) {
					d.set(v, (d.get(u) ?? 0) + 1);
					q.push(v);
				}
		return d.get(b) as number;
	};
	const centroid = (r: number) => {
		const all = comp(r);
		return all.find((c) => {
			gone.add(c);
			const ok = adj[c].every(
				(v) => gone.has(v) || comp(v).length * 2 <= all.length,
			);
			gone.delete(c);
			return ok;
		}) as number;
	};
	const draw = (
		tone: (v: number) => Tone,
		sub: (v: number) => string,
		dead: boolean,
	): AlgoStep["panels"] => [
		{
			kind: "graph",
			w: 610,
			h: 200,
			nodes: xy.map(([x, y], i) => ({
				id: `${i + 1}`,
				x,
				y,
				t: `${i + 1}`,
				sub: sub(i + 1),
				tone: tone(i + 1),
			})),
			edges: edges.map(([a, b]) => ({
				a: `${a}`,
				b: `${b}`,
				tone: dead && (gone.has(a) || gone.has(b)) ? "dim" : "",
			})),
		},
	];
	const steps: AlgoStep[] = [];
	let roots: [number, number][] = [[1, 0]];
	for (let d = 0; roots.length; d++) {
		const sizes = roots.map(([r]) => comp(r).length);
		const cs = roots.map(([r]) => centroid(r));
		cs.forEach((c, k) => {
			level.set(c, d);
			up.set(c, roots[k][1]);
		});
		for (const c of cs) gone.add(c);
		steps.push({
			label: `level ${d}`,
			note: `${cs.length === 1 ? `The piece has ${sizes[0]} ${sizes[0] === 1 ? "vertex" : "vertices"}; its centroid is ${cs[0]}` : `Pieces of ${sizes.join(", ")} vertices; centroids ${cs.join(", ")}`}. ${gone.size === n ? "Nothing is left." : `Removing ${cs.length === 1 ? "it" : "them"} leaves pieces of at most half the size.`}`,
			panels: draw(
				(v) => (cs.includes(v) ? "hot" : gone.has(v) ? "accent" : ""),
				(v) => (level.has(v) ? `lvl ${level.get(v)}` : ""),
				true,
			),
		});
		roots = cs.flatMap((c) =>
			adj[c].filter((v) => !gone.has(v)).map((v): [number, number] => [v, c]),
		);
	}
	const chain = (v: number) => {
		const out: number[] = [];
		for (let c = v; c; c = up.get(c) ?? 0) out.push(c);
		return out;
	};
	const best = new Map<number, number>();
	for (const r of red)
		for (const c of chain(r))
			best.set(c, Math.min(best.get(c) ?? 99, dist(c, r)));
	const isRed = (v: number): Tone => (red.includes(v) ? "bad" : "");
	const label = (v: number) => (best.has(v) ? `best ${best.get(v)}` : "");
	steps.push({
		label: "paint",
		note: `Red vertices ${red.join(" and ")}. Painting v updates best[c] for v and each centroid above it: ${red.map((r) => `${r}: ${chain(r).join(" → ")}`).join("; ")}.`,
		panels: draw(isRed, label, false),
	});
	const c = chain(ask);
	const terms = c.map((x) =>
		best.has(x) ? `${dist(ask, x)} + ${best.get(x)}` : `${dist(ask, x)} + ∞`,
	);
	const ans = Math.min(
		...c.map((x) => dist(ask, x) + (best.get(x) ?? Number.POSITIVE_INFINITY)),
	);
	steps.push({
		label: `query ${ask}`,
		note: `Distance from ${ask} to the nearest red vertex: try its centroid chain ${c.join(" → ")}, adding the distance to c and best[c]: ${terms.join(", ")}. The minimum is ${ans}.`,
		panels: draw((v) => (c.includes(v) ? "hot" : isRed(v)), label, false),
	});
	return { title: "Centroids split the tree in halves", steps };
}

// -------------------------------------------------------- 14. longest chord of a polygon

/** First sample of "Airport Construction". */
export const airportPolygon: [number, number][] = [
	[0, 20],
	[40, 0],
	[40, 20],
	[70, 50],
	[50, 70],
	[30, 50],
	[0, 50],
];

export function chordsThrough(P: [number, number][], i: number, j: number) {
	const cross = (a: number[], b: number[]) => a[0] * b[1] - a[1] * b[0];
	const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1];
	const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1]];
	const d = sub(P[j], P[i]);
	const dd = dot(d, d);
	const ev: { t: number; delta: number }[] = [];
	P.forEach((p, k) => {
		const a = sub(p, P[i]);
		const b = sub(P[(k + 1) % P.length], P[i]);
		const ca = cross(d, a);
		const cb = cross(d, b);
		if (Math.sign(ca) === Math.sign(cb)) return;
		const ta = dot(a, d);
		const t = (ta + (dot(b, d) - ta) * (ca / (ca - cb))) / dd;
		ev.push({ t, delta: Math.sign(cb) - Math.sign(ca) });
	});
	ev.sort((x, y) => x.t - y.t || x.delta - y.delta);
	const at = (t: number): [number, number] => [
		P[i][0] + d[0] * t,
		P[i][1] + d[1] * t,
	];
	const chords: {
		from: [number, number];
		to: [number, number];
		len: number;
	}[] = [];
	let count = 0;
	let start = 0;
	const trace: number[] = [];
	for (const { t, delta } of ev) {
		if (!count) start = t;
		count += delta;
		trace.push(count);
		if (!count)
			chords.push({
				from: at(start),
				to: at(t),
				len: (t - start) * Math.sqrt(dd),
			});
	}
	return { chords, ev, at, trace };
}

export function airportFigure(
	P = airportPolygon,
	show: [number, number][] = [
		[0, 1],
		[1, 4],
		[0, 3],
		[2, 6],
	],
): AlgoFigure {
	let best = { len: 0, i: 0, j: 0 };
	for (let i = 0; i < P.length; i++)
		for (let j = i + 1; j < P.length; j++)
			for (const c of chordsThrough(P, i, j).chords)
				if (c.len > best.len + 1e-9) best = { len: c.len, i, j };
	const box = {
		x: [-14, 84] as [number, number],
		y: [-10, 78] as [number, number],
	};
	const pairs = [
		...show.filter(([i, j]) => i !== best.i || j !== best.j),
		[best.i, best.j],
	];
	const steps = pairs.map(([i, j]): AlgoStep => {
		const { chords, ev, at, trace } = chordsThrough(P, i, j);
		const top = Math.max(...chords.map((c) => c.len));
		const win = i === best.i && j === best.j;
		const d = [P[j][0] - P[i][0], P[j][1] - P[i][1]];
		const ts = [
			(box.x[0] - P[i][0]) / d[0],
			(box.x[1] - P[i][0]) / d[0],
			(box.y[0] - P[i][1]) / d[1],
			(box.y[1] - P[i][1]) / d[1],
		].filter((t) => {
			if (!Number.isFinite(t)) return false;
			const [x, y] = at(t);
			return (
				x >= box.x[0] - 1e-6 &&
				x <= box.x[1] + 1e-6 &&
				y >= box.y[0] - 1e-6 &&
				y <= box.y[1] + 1e-6
			);
		});
		return {
			label: `${i + 1}–${j + 1}`,
			note: `Line through vertices ${i + 1} and ${j + 1}. Counter after each event: ${trace.join(", ")}. It is non-zero on ${chords.filter((c) => c.len > 1e-9).length} stretch${chords.filter((c) => c.len > 1e-9).length === 1 ? "" : "es"}, the longest of length ${top.toFixed(3)}.${win ? ` This is the best of all ${(P.length * (P.length - 1)) / 2} pairs, so it is the answer.` : ""}`,
			panels: [
				{
					kind: "plot",
					plane: true,
					...box,
					w: 420,
					series: [
						{ pts: P, tone: "accent", fill: true },
						{ pts: [...P, P[0]], tone: "accent" },
						{ pts: [at(Math.min(...ts)), at(Math.max(...ts))], dashed: true },
						...chords
							.filter((c) => c.len > 1e-9)
							.map((c) => ({
								pts: [c.from, c.to],
								tone: (win ? "good" : "hot") as Tone,
								thick: true,
							})),
					],
					points: [
						...P.map(([x, y], k) => ({
							x,
							y,
							tone: (k === i || k === j ? "hot" : "accent") as Tone,
							t: `${k + 1}`,
						})),
						...ev.map((e) => ({
							x: at(e.t)[0],
							y: at(e.t)[1],
							tone: "hot" as Tone,
						})),
					],
				},
			],
		};
	});
	return {
		title: "Longest inside stretch on a line through two vertices",
		steps,
	};
}

// ------------------------------------------------------------- 15. convex hull trick

/** Second sample of "Kalila and Dimna in the Logging Industry". */
export function hullFigure(
	a = [1, 2, 3, 10, 20, 30],
	b = [6, 5, 4, 3, 2, 0],
): AlgoFigure {
	const n = a.length;
	type L = { k: number; m: number; id: number };
	const cross = (p: L, q: L) => (q.m - p.m) / (p.k - q.k);
	const hull: L[] = [{ k: b[0], m: 0, id: 1 }];
	const dead: L[] = [];
	const yMax = 180;
	const xMax = 32;
	const seg = (l: L, lo: number, hi: number): [number, number][] => {
		const top = l.k > 0 ? Math.min(hi, (yMax - l.m) / l.k) : hi;
		return [
			[lo, l.k * lo + l.m],
			[Math.max(lo, top), l.k * Math.max(lo, top) + l.m],
		];
	};
	const steps: AlgoStep[] = [];
	const dp = [0];
	for (let i = 1; i < n; i++) {
		const win = hull.reduce((p, q) =>
			q.k * a[i] + q.m < p.k * a[i] + p.m ? q : p,
		);
		dp[i] = win.k * a[i] + win.m;
		const series = [
			...dead.map((l) => ({
				pts: seg(l, 0, xMax),
				tone: "dim" as Tone,
				dashed: true,
			})),
			...hull.map((l) => ({ pts: seg(l, 0, xMax), tone: "" as Tone })),
			...hull.map((l, k) => {
				const lo = k ? Math.max(0, cross(hull[k - 1], l)) : 0;
				const hi =
					k + 1 < hull.length ? Math.min(xMax, cross(l, hull[k + 1])) : xMax;
				return {
					pts: seg(l, Math.min(lo, xMax), hi),
					tone: "accent" as Tone,
					thick: true,
				};
			}),
		];
		const kept = hull.map((l) => l.id);
		const z = { k: b[i], m: dp[i], id: i + 1 };
		const gone: number[] = [];
		while (
			hull.length >= 2 &&
			cross(hull[hull.length - 2], z) <=
				cross(hull[hull.length - 2], hull[hull.length - 1])
		) {
			const x = hull.pop() as L;
			gone.push(x.id);
			dead.push(x);
		}
		hull.push(z);
		steps.push({
			label: `dp[${i + 1}]`,
			note: `Lines on the envelope: ${kept.join(", ")}. At x = a${i + 1} = ${a[i]} the lowest is line ${win.id}: dp[${i + 1}] = ${win.k} · ${a[i]} + ${win.m} = ${dp[i]}. Then line ${i + 1} (slope ${b[i]}, intercept ${dp[i]}) joins${gone.length ? ` and line${gone.length > 1 ? "s" : ""} ${gone.join(", ")} can never be lowest again` : ""}.`,
			panels: [
				{
					kind: "plot",
					title: "lines y = b[j]·x + dp[j]; the thick envelope is the minimum",
					x: [0, xMax],
					y: [0, yMax],
					h: 260,
					xTicks: a,
					yTicks: [0, 50, 100, 150],
					xLabel: "x = a[i]",
					yLabel: "cost",
					series,
					points: [{ x: a[i], y: dp[i], tone: "hot", t: `${dp[i]}` }],
				},
				{
					kind: "grid",
					rowHeads: ["a", "b", "dp"],
					colHeads: a.map((_, k) => k + 1),
					cells: [
						a,
						b.map((x) => x),
						a.map(
							(_, k): Cell =>
								k <= i
									? cell(
											dp[k],
											k === i ? "hot" : k + 1 === win.id ? "accent" : "",
										)
									: cell("", "dim"),
						),
					],
					cellW: 52,
				},
			],
		});
	}
	return {
		title: "Each finished tree adds a line; each query reads the lowest",
		steps,
	};
}

// ----------------------------------------------- 16. divide and conquer optimisation

export function monotoneFigure(
	A: [number, number][] = [
		[1, 9],
		[2, 7],
		[3, 6],
		[5, 4],
		[6, 3],
		[8, 2],
		[9, 1],
	],
	B: [number, number][] = [
		[5, 14],
		[7, 13],
		[9, 12],
		[11, 10],
		[12, 8],
		[13, 6],
		[14, 3],
	],
): AlgoFigure {
	const area = (i: number, j: number) => {
		const w = B[j][0] - A[i][0];
		const h = B[j][1] - A[i][1];
		return w < 0 && h < 0 ? -w * h : w * h;
	};
	const known = new Map<number, number>();
	const read = new Set<string>();
	const steps: AlgoStep[] = [];
	let layer: [number, number, number, number][] = [
		[0, A.length - 1, 0, B.length - 1],
	];
	const table = (
		hotRows: Map<number, [number, number]>,
	): AlgoStep["panels"] => [
		{
			kind: "grid",
			title: "profit of producer (row) with consumer (column)",
			colHeads: B.map(([q, e]) => `(${q}, ${e})`),
			rowHeads: A.map(([p, d]) => `(${p}, ${d})`),
			cells: A.map((_, i) =>
				B.map((__, j) => {
					const r = hotRows.get(i);
					const tone: Tone =
						known.get(i) === j
							? "good"
							: r && j >= r[0] && j <= r[1]
								? "hot"
								: read.has(`${i},${j}`)
									? ""
									: "dim";
					return cell(tone === "dim" ? "·" : area(i, j), tone);
				}),
			),
			cellW: 62,
		},
	];
	for (let depth = 0; layer.length; depth++) {
		const hot = new Map<number, [number, number]>();
		const next: typeof layer = [];
		const said: string[] = [];
		for (const [lo, hi, a, b] of layer) {
			const mid = (lo + hi) >> 1;
			let opt = a;
			for (let j = a; j <= b; j++) {
				read.add(`${mid},${j}`);
				if (area(mid, j) > area(mid, opt)) opt = j;
			}
			known.set(mid, opt);
			hot.set(mid, [a, b]);
			said.push(
				`row ${mid + 1} searches columns ${a + 1}–${b + 1} and picks ${opt + 1} (${area(mid, opt)})`,
			);
			if (lo < mid) next.push([lo, mid - 1, a, opt]);
			if (mid < hi) next.push([mid + 1, hi, opt, b]);
		}
		steps.push({
			label: `depth ${depth}`,
			note: `${said.join("; ").replace(/^r/, "R")}. ${next.length ? "Rows above can only pick columns up to there, rows below only from there on." : `Every row is done after reading ${read.size} of ${A.length * B.length} cells. The best is ${Math.max(...[...known].map(([i, j]) => area(i, j)))}.`}`,
			panels: table(hot),
		});
		layer = next;
	}
	return { title: "Best columns move right as we go down", steps };
}

export function staircaseFigure(
	raw: { p: [number, number][]; c: [number, number][] } = {
		p: [
			[1, 9],
			[2, 7],
			[3, 8],
			[3, 6],
			[5, 4],
			[7, 5],
			[6, 3],
			[8, 2],
		],
		c: [
			[7, 13],
			[9, 12],
			[8, 10],
			[11, 10],
			[12, 8],
			[10, 7],
			[13, 6],
			[14, 3],
		],
	},
): AlgoFigure {
	const useful = {
		p: raw.p.filter(
			([x, y]) =>
				!raw.p.some(([a, b]) => (a !== x || b !== y) && a <= x && b <= y),
		),
		c: raw.c.filter(
			([x, y]) =>
				!raw.c.some(([a, b]) => (a !== x || b !== y) && a >= x && b >= y),
		),
	};
	let best = { v: 0, p: raw.p[0], c: raw.c[0] };
	for (const p of raw.p)
		for (const c of raw.c)
			if (c[0] > p[0] && c[1] > p[1] && (c[0] - p[0]) * (c[1] - p[1]) > best.v)
				best = { v: (c[0] - p[0]) * (c[1] - p[1]), p, c };
	const draw = (filter: boolean, rect: boolean): AlgoStep["panels"] => [
		{
			kind: "plot",
			x: [0, 15],
			y: [0, 15],
			h: 300,
			w: 480,
			xTicks: [0, 5, 10, 15],
			yTicks: [0, 5, 10, 15],
			xLabel: "price per widget",
			yLabel: "date",
			rects: rect
				? [
						{
							x0: best.p[0],
							y0: best.p[1],
							x1: best.c[0],
							y1: best.c[1],
							tone: "good",
							t: `${best.v}`,
						},
					]
				: [],
			points: [
				...raw.p.map((q) => ({
					x: q[0],
					y: q[1],
					tone: (filter && !useful.p.includes(q) ? "dim" : "hot") as Tone,
				})),
				...raw.c.map((q) => ({
					x: q[0],
					y: q[1],
					tone: (filter && !useful.c.includes(q) ? "dim" : "accent") as Tone,
				})),
			],
		},
	];
	return {
		title: "Producers, consumers and the best rectangle",
		steps: [
			{
				label: "points",
				note: "Orange: producers (price, first day). Blue: consumers (price, last day). A deal earns the area of the rectangle with the producer at the lower left and the consumer at the upper right.",
				panels: draw(false, false),
			},
			{
				label: "staircases",
				note: `Grey points are beaten on both axes by another point of their own kind, so they can be dropped. The ${useful.p.length} producers and ${useful.c.length} consumers left each form a staircase going down to the right.`,
				panels: draw(true, false),
			},
			{
				label: "best",
				note: `The best deal: producer (${best.p.join(", ")}) with consumer (${best.c.join(", ")}), area ${best.c[0] - best.p[0]} × ${best.c[1] - best.p[1]} = ${best.v}.`,
				panels: draw(true, true),
			},
		],
	};
}

// ------------------------------------------------------------- 17. suffix automaton

export function automatonFigure(s = "abcbc"): AlgoFigure {
	type St = {
		len: number;
		link: number;
		next: Map<string, number>;
		clone: boolean;
	};
	const st: St[] = [{ len: 0, link: -1, next: new Map(), clone: false }];
	let last = 0;
	const steps: AlgoStep[] = [];
	const occurrences = (w: string, text: string) => {
		const out: number[] = [];
		for (let i = 0; i + w.length <= text.length; i++)
			if (text.startsWith(w, i)) out.push(i + w.length);
		return out;
	};
	const longest = (text: string): string[] => {
		// the longest string of a state: walk every substring once
		const best = st.map(() => "");
		for (let i = 0; i < text.length; i++) {
			let v = 0;
			for (let j = i; j < text.length; j++) {
				v = st[v].next.get(text[j]) as number;
				const w = text.slice(i, j + 1);
				if (w.length > best[v].length) best[v] = w;
			}
		}
		return best;
	};
	const draw = (text: string, now: Set<number>): AlgoStep["panels"] => {
		const words = longest(text);
		const kids = st.map((_, v) =>
			st.map((x, u) => (x.link === v ? u : -1)).filter((u) => u >= 0),
		);
		const pos = new Map<number, [number, number]>();
		let leaf = 0;
		const place = (v: number, d: number): number => {
			const xs = kids[v].map((u) => place(u, d + 1));
			const x = xs.length ? (xs[0] + xs[xs.length - 1]) / 2 : 45 + 108 * leaf++;
			pos.set(v, [x, 22 + d * 62]);
			return x;
		};
		place(0, 0);
		return [
			{
				kind: "graph",
				title:
					"suffix link tree (child → its longest suffix with more occurrences)",
				w: 560,
				h: 205,
				nodes: st.map((_, v) => ({
					id: `${v}`,
					x: (pos.get(v) as [number, number])[0],
					y: (pos.get(v) as [number, number])[1],
					t: v ? words[v] : "empty",
					w: 68,
					tone: now.has(v) ? (st[v].clone ? "accent" : "hot") : "",
				})),
				edges: st.flatMap((x, v) =>
					v ? [{ a: `${v}`, b: `${x.link}`, directed: true }] : [],
				),
			},
			{
				kind: "grid",
				colHeads: [
					"strings in the state",
					"end positions",
					"count",
					"len − link len",
				],
				cells: st.slice(1).map((x, k) => {
					const w = words[k + 1];
					const lo = st[x.link].len + 1;
					const all: string[] = [];
					for (let l = x.len; l >= lo; l--) all.push(w.slice(w.length - l));
					const occ = occurrences(w, text);
					const hot: Tone = now.has(k + 1) ? (x.clone ? "accent" : "hot") : "";
					return [
						cell(all.join(" "), hot),
						`{${occ.join(", ")}}`,
						occ.length,
						x.len - st[x.link].len,
					];
				}),
				cellW: 150,
			},
		];
	};
	[...s].forEach((c, i) => {
		const cur = st.length;
		st.push({ len: st[last].len + 1, link: 0, next: new Map(), clone: false });
		const now = new Set([cur]);
		let p = last;
		let extra = "";
		for (; p >= 0 && !st[p].next.has(c); p = st[p].link) st[p].next.set(c, cur);
		if (p >= 0) {
			const q = st[p].next.get(c) as number;
			if (st[q].len === st[p].len + 1) st[cur].link = q;
			else {
				const cl = st.length;
				st.push({
					len: st[p].len + 1,
					link: st[q].link,
					next: new Map(st[q].next),
					clone: true,
				});
				for (; p >= 0 && st[p].next.get(c) === q; p = st[p].link)
					st[p].next.set(c, cl);
				st[q].link = cl;
				st[cur].link = cl;
				now.add(cl);
				extra =
					" Its shorter suffixes had appeared before, inside a longer state. That state is split: the strings that now end in two places move to a clone (blue).";
			}
		}
		last = cur;
		const text = s.slice(0, i + 1);
		steps.push({
			label: text,
			note: `Append “${c}”. A new state (orange) holds the suffixes that have not appeared before.${extra || (st[cur].link ? ` It links to “${longest(text)[st[cur].link]}”.` : " Nothing shorter was seen before, so it links to the empty string.")}`,
			panels: draw(text, now),
		});
	});
	const text = s;
	const words = longest(text);
	const terms = st.slice(1).map((x, k) => {
		const cnt = occurrences(words[k + 1], text).length;
		return {
			cnt,
			d: x.len - st[x.link].len,
			v: ((cnt * (cnt + 1)) / 2) * (x.len - st[x.link].len),
		};
	});
	steps.push({
		label: "sum",
		note: `Each state adds count·(count + 1)/2 for each of its strings: ${terms.map((t) => `${(t.cnt * (t.cnt + 1)) / 2}·${t.d}`).join(" + ")} = ${terms.reduce((a, t) => a + t.v, 0)}.`,
		panels: draw(text, new Set()),
	});
	return { title: `Building the suffix automaton of “${s}”`, steps };
}

// ------------------------------------------------------------------- 18. convolution

/** The sample of "Golf Bot". */
export function golfFigure(
	shots = [1, 3, 5],
	holes = [2, 4, 5, 7, 8, 9],
): AlgoFigure {
	const S = [0, ...shots];
	const size = 2 * Math.max(...S) + 1;
	const sum = Array<number>(size).fill(0);
	const base = Array.from({ length: size }, (_, i) => (S.includes(i) ? 1 : 0));
	const steps: AlgoStep[] = [];
	const rows: { head: string; cells: Cell[] }[] = [];
	const panel = (
		extra: { head: string; cells: Cell[] }[],
	): AlgoStep["panels"] => {
		const all = [...rows, ...extra];
		return [
			{
				kind: "grid",
				colHeads: base.map((_, i) => i),
				rowHeads: all.map((r) => r.head),
				cells: all.map((r) => r.cells),
				cellW: 40,
			},
		];
	};
	rows.push({
		head: "S",
		cells: base.map((x) => cell(x, x ? "accent" : "dim")),
	});
	S.forEach((s, k) => {
		const shifted = base.map((_, i) => (i >= s && base[i - s] ? 1 : 0));
		shifted.forEach((x, i) => {
			sum[i] += x;
		});
		for (const r of rows.slice(1))
			r.cells = r.cells.map((c) =>
				c && typeof c === "object" && c.tone === "hot"
					? cell(c.t, "accent")
					: c,
			);
		rows.push({
			head: `shift ${s}`,
			cells: shifted.map((x) => cell(x, x ? "hot" : "dim")),
		});
		steps.push({
			label: `${s} + S`,
			note: `First stroke ${s}${s ? "" : " (skip it)"}: every second stroke in S lands ${s} further, so add a copy of S shifted by ${s}. Column d now counts the pairs with sum d${k + 1 < S.length ? " found so far" : ""}.`,
			panels: panel([
				...Array.from({ length: S.length - k - 1 }, () => ({
					head: "",
					cells: base.map(() => cell("", "dim")),
				})),
				{ head: "sum", cells: sum.map((x) => cell(x, x ? "good" : "dim")) },
			]),
		});
	});
	const ok = holes.filter((h) => sum[h] > 0);
	steps.push({
		label: "holes",
		note: `Holes ${ok.join(", ")} have a non-zero count, so ${ok.length} holes can be reached; ${holes.filter((h) => !ok.includes(h)).join(" and ")} cannot. The FFT computes the sum row without writing out the shifted copies.`,
		panels: panel([
			{
				head: "sum",
				cells: sum.map((x, i) =>
					cell(x, holes.includes(i) ? (x ? "good" : "bad") : "dim"),
				),
			},
		]),
	});
	return { title: "All pairwise sums are a convolution", steps };
}

// -------------------------------------------------------------------- 19. regret heaps

export function regretFigure(): AlgoFigure {
	// a path R - u - v; army a hangs far below v, demand d sits at v, army b at u, demand e at R
	const nodes = [
		{ id: "R", x: 300, y: 25, depth: 0, demand: "e", army: "" },
		{ id: "u", x: 300, y: 95, depth: 1, demand: "", army: "" },
		{ id: "v", x: 190, y: 165, depth: 2, demand: "d", army: "" },
		{ id: "a", x: 80, y: 235, depth: 7, demand: "", army: "a" },
		{ id: "b", x: 420, y: 165, depth: 2, demand: "", army: "b" },
	];
	const edges: [string, string, number][] = [
		["R", "u", 1],
		["u", "v", 1],
		["v", "a", 5],
		["u", "b", 1],
	];
	type Item = { key: number; big: number; name: string };
	const depth = (id: string) => nodes.find((n) => n.id === id)?.depth as number;
	const show = (x: Item) =>
		`${x.big < 0 ? "−B " : x.big > 0 ? "+B " : ""}${x.big ? (x.key < 0 ? `− ${-x.key}` : `+ ${x.key}`) : x.key} (${x.name})`;
	const order = (x: Item, y: Item) => x.big - y.big || x.key - y.key;
	let armies: Item[] = [];
	let demands: Item[] = [];
	let total = 0;
	const steps: AlgoStep[] = [];
	const draw = (at: string, pairs: [string, string][]): AlgoStep["panels"] => {
		const parent: Record<string, string> = { a: "v", v: "u", b: "u", u: "R" };
		const lit = new Map<string, Tone>();
		pairs.forEach(([x, y], k) => {
			const chain = (n: string) => {
				const out = [n];
				for (let c = n; parent[c]; ) {
					c = parent[c];
					out.push(c);
				}
				return out;
			};
			const cx = chain(x);
			const cy = chain(y);
			const lca = cx.find((n) => cy.includes(n)) as string;
			for (const c of [cx, cy])
				for (let i = 0; c[i] !== lca; i++) lit.set(c[i], k ? "accent" : "good");
		});
		return [
			{
				kind: "graph",
				w: 600,
				h: 275,
				nodes: nodes.map((n) => ({
					id: n.id,
					x: n.x,
					y: n.y,
					t: n.army ? `army ${n.army}` : n.demand ? `need ${n.demand}` : n.id,
					sub: `depth ${n.depth}`,
					w: 68,
					tone: n.id === at ? "hot" : n.army ? "good" : n.demand ? "bad" : "",
				})),
				edges: edges.map(([x, y, c]) => ({
					a: x,
					b: y,
					t: `${c}`,
					tone: lit.get(y) ?? "",
				})),
			},
			{
				kind: "grid",
				rowHeads: ["armies", "demands"],
				cells: [armies, demands].map((h) => {
					const row: Cell[] = [...h]
						.sort(order)
						.map((x) => cell(show(x), x.big > 0 ? "dim" : ""));
					while (row.length < 3) row.push(cell("", "dim"));
					return row;
				}),
				cellW: 188,
			},
		];
	};
	const match = (
		at: string,
		label: string,
		pairs: [string, string][],
		text: (delta: number) => string,
		regret: [string, string],
	) => {
		armies.sort(order);
		demands.sort(order);
		const x = armies.shift() as Item;
		const y = demands.shift() as Item;
		const D = 2 * depth(at);
		const delta = x.key + y.key - D;
		const big = x.big + y.big;
		if (big > 0 || (big === 0 && delta >= 0))
			throw new Error("regretFigure: match does not improve");
		total += delta;
		armies.push({ key: D - y.key, big: -y.big, name: regret[0] });
		demands.push({ key: D - x.key, big: -x.big, name: regret[1] });
		armies.sort(order);
		demands.sort(order);
		steps.push({ label, note: text(delta), panels: draw(at, pairs) });
	};
	armies = [{ key: 7, big: 0, name: "a" }];
	demands = [{ key: 2, big: -1, name: "d" }];
	steps.push({
		label: "at v",
		note: "Work bottom-up. At v the heaps hold army a with key 7 (its depth) and demand d with key 2 − B: its depth minus a huge B, so that filling it always pays.",
		panels: draw("v", []),
	});
	match(
		"v",
		"a → d",
		[["a", "v"]],
		(x) =>
			`Match a with d at v: 7 + 2 − 2·2 = ${x} (leaving out B). Two regrets go in. Demand key 2·2 − 7 = −3 means “d gives a back and takes another army”.`,
		["d frees its army", "a freed: swap army"],
	);
	armies.push({ key: 2, big: 0, name: "b" });
	match(
		"u",
		"b → d",
		[["b", "v"]],
		(x) =>
			`At u army b (key 2) arrives. Taking the regret: 2 + (−3) − 2·1 = ${x < 0 ? `−${-x}` : x}. So d switches from a to the nearer b, and the total falls to ${total}.`,
		["a again", "undo the swap"],
	);
	demands.push({ key: 0, big: -1, name: "e" });
	match(
		"R",
		"e",
		[
			["b", "R"],
			["a", "v"],
		],
		(x) =>
			`At R demand e (key 0 − B) takes the cheapest army key, 5: cost + ${x}, total ${total}. That key undoes the swap. In effect b goes to e (cost 2, green) and a returns to d (cost 5, blue).`,
		["e frees its army", "undo"],
	);
	return { title: "Matches that can be taken back", steps };
}
