// Figures of the competitive programming post, first half (contest warm-ups to games). Every
// builder runs the algorithm it draws on a small input and records one step per decision.
// The second half is in competitiveFiguresAdvanced.ts.
import type {
	AlgoFigure,
	AlgoStep,
	Cell,
	GraphEdge,
	GraphNode,
	Tone,
} from "./algoScene";

const cell = (t: string | number, tone: Tone = ""): Cell => ({ t, tone });

const signed = (x: number) => (x < 0 ? `−${-x}` : `+${x}`);

// ------------------------------------------------------------ 1. running maximum

/** Stock prices of the first sample of "Amalgamated Artichokes". */
export const artichokePrices = (
	p = 42,
	a = 1,
	b = 23,
	c = 4,
	d = 8,
	n = 10,
): number[] =>
	Array.from(
		{ length: n },
		(_, i) => p * (Math.sin(a * (i + 1) + b) + Math.cos(c * (i + 1) + d) + 2),
	);

export function artichokeFigure(prices = artichokePrices()): AlgoFigure {
	const steps: AlgoStep[] = [];
	let peak = Number.NEGATIVE_INFINITY;
	let peakDay = 0;
	let best = 0;
	let bestPair = [0, 0];
	const peaks: [number, number][] = [];
	prices.forEach((x, i) => {
		const day = i + 1;
		const newPeak = x > peak;
		if (newPeak) {
			peak = x;
			peakDay = day;
		}
		const drop = peak - x;
		const newBest = drop > best;
		if (newBest) {
			best = drop;
			bestPair = [peakDay, day];
		}
		if (newPeak && peaks.length) peaks.push([day, peaks[peaks.length - 1][1]]);
		peaks.push([day, peak]);
		steps.push({
			label: `${day}`,
			note: `Day ${day}: price ${x.toFixed(1)}. ${newPeak ? "That is a new peak, so the decline ending today is 0" : `The peak is still ${peak.toFixed(1)} from day ${peakDay}, so the decline ending today is ${drop.toFixed(1)}`}. ${newBest ? "This is the best so far." : `The best stays ${best.toFixed(1)}.`}`,
			panels: [
				{
					kind: "plot",
					title: "price (line) and highest price so far (dashed)",
					x: [1, prices.length],
					y: [0, 160],
					xTicks: prices.map((_, k) => k + 1),
					yTicks: [0, 40, 80, 120, 160],
					xLabel: "day k",
					yLabel: "price",
					series: [
						{ pts: prices.map((v, k) => [k + 1, v]), tone: "dim" },
						{
							pts: prices.slice(0, day).map((v, k) => [k + 1, v]),
							tone: "accent",
						},
						{ pts: [...peaks], tone: "hot", dashed: true },
						...(best > 0
							? [
									{
										pts: [
											[bestPair[1], prices[bestPair[0] - 1]],
											[bestPair[1], prices[bestPair[1] - 1]],
										] as [number, number][],
										tone: "good" as Tone,
										thick: true,
									},
								]
							: []),
					],
					points: [{ x: day, y: x, tone: "hot", t: x.toFixed(1) }],
				},
				{
					kind: "grid",
					colHeads: ["peak", "today", "decline", "best"],
					cells: [
						[
							cell(peak.toFixed(1), newPeak ? "hot" : ""),
							x.toFixed(1),
							drop.toFixed(1),
							cell(best.toFixed(1), newBest ? "good" : ""),
						],
					],
					cellW: 80,
				},
			],
		});
	});
	return { title: "One pass, two running values", steps };
}

// ------------------------------------------------------- 2. binary search on the answer

/** First sample of "Need for Speed": 5 hours, answer c = 3. */
export function speedFigure(
	d = [4, 4, 10],
	s = [-1, 0, 3],
	t = 5,
	hi0 = 12,
	rounds = 8,
): AlgoFigure {
	const hours = (c: number) =>
		d.reduce((sum, di, i) => sum + di / (s[i] + c), 0);
	const lo0 = -Math.min(...s);
	const curve: [number, number][] = [];
	for (let c = lo0 + 0.05; c <= hi0 + 1e-9; c += 0.05)
		if (hours(c) <= 14) curve.push([c, hours(c)]);
	const steps: AlgoStep[] = [];
	let lo = lo0;
	let hi = hi0;
	for (let k = 0; k < rounds; k++) {
		const mid = (lo + hi) / 2;
		const h = hours(mid);
		const slow = h > t;
		steps.push({
			label: `${k + 1}`,
			note: `Try c = ${mid.toFixed(3)}: the trip would take ${h.toFixed(3)} h, ${slow ? `more than ${t}. The car must be faster, so the answer is to the right: lo = ${mid.toFixed(3)}` : `at most ${t}. The answer is here or to the left: hi = ${mid.toFixed(3)}`}.`,
			panels: [
				{
					kind: "plot",
					title:
						"hours needed as a function of c, and the interval still possible",
					x: [0, hi0],
					y: [0, 14],
					xTicks: [0, 2, 4, 6, 8, 10, 12],
					yTicks: [0, 5, 10],
					xLabel: "c",
					yLabel: "hours",
					rects: [{ x0: lo, x1: hi, y0: 0, y1: 14, tone: "accent" }],
					series: [
						{ pts: curve },
						{
							pts: [
								[0, t],
								[hi0, t],
							],
							tone: "good",
							dashed: true,
						},
					],
					points: [
						{
							x: mid,
							y: Math.min(h, 14),
							tone: "hot",
							t: `c = ${mid.toFixed(2)}`,
						},
					],
				},
				{
					kind: "grid",
					colHeads: ["lo", "mid", "hi", "hi − lo"],
					cells: [
						[
							lo.toFixed(3),
							cell(mid.toFixed(3), "hot"),
							hi.toFixed(3),
							(hi - lo).toFixed(3),
						],
					],
					cellW: 80,
				},
			],
		});
		if (slow) lo = mid;
		else hi = mid;
	}
	return { title: "Halving the interval that contains c", steps };
}

// ------------------------------------------------------------------- 3. greedy order

export type Drive = { name: string; a: number; b: number };

/** Second sample of "Swap Space". */
export const swapDrives: Drive[] = [
	{ name: "A", a: 2, b: 2 },
	{ name: "B", a: 3, b: 3 },
	{ name: "C", a: 5, b: 1 },
	{ name: "D", a: 5, b: 10 },
];

export function swapFigure(drives = swapDrives): AlgoFigure {
	const grow = drives.filter((x) => x.b >= x.a).sort((x, y) => x.a - y.a);
	const shrink = drives.filter((x) => x.b < x.a).sort((x, y) => y.b - x.b);
	const order = [...grow, ...shrink];
	const rows: Cell[][] = order.map((x) => [
		x.a,
		x.b,
		x.b - x.a > 0 ? `+${x.b - x.a}` : `${x.b - x.a}`,
		"",
		"",
		"",
	]);
	const steps: AlgoStep[] = [];
	let room = 0;
	let extra = 0;
	order.forEach((x, i) => {
		const buy = Math.max(0, x.a - room);
		const before = room;
		extra += buy;
		room += buy + x.b - x.a;
		rows[i] = [
			x.a,
			x.b,
			rows[i][2],
			before,
			cell(buy, buy ? "bad" : "good"),
			cell(room, "accent"),
		];
		steps.push({
			label: x.name,
			note: `Drive ${x.name} holds ${x.a} GB and there ${before === 1 ? "is" : "are"} ${before} GB free. ${buy ? `Buy ${buy} GB more` : "Nothing to buy"}. After reformatting it holds ${x.b}, so ${before + buy} ${x.b - x.a < 0 ? "−" : "+"} ${Math.abs(x.b - x.a)} = ${room} GB are free. Bought so far: ${extra} GB.`,
			panels: [
				{
					kind: "grid",
					title: "drives in the greedy order",
					colHeads: ["old a", "new b", "b − a", "free", "buy", "free after"],
					rowHeads: order.map((o) => o.name),
					cells: rows.map((r, k) =>
						k === i
							? [cell(x.a, "hot"), cell(x.b, "hot"), ...r.slice(2)]
							: [...r],
					),
					cellW: 74,
				},
			],
		});
	});
	return { title: "Growers by old size, then shrinkers by new size", steps };
}

// ------------------------------------------------------------------ 4. BFS on words

/** First sample of "Comma Sprinkler". */
export function commaFigure(
	text = "please sit spot. sit spot, sit. spot here now here.",
): AlgoFigure {
	const tokens = text.split(" ").map((w) => {
		const m = w.match(/^([a-z]+)([.,]?)$/);
		if (!m) throw new Error(`commaFigure: bad token ${w}`);
		return { w: m[1], end: m[2] };
	});
	const words = [...new Set(tokens.map((t) => t.w))];
	const adj = new Map<string, Set<string>>();
	const link = (u: string, v: string) => {
		if (!adj.has(u)) adj.set(u, new Set());
		adj.get(u)?.add(v);
	};
	const start = new Set<string>();
	tokens.forEach((t, i) => {
		if (i + 1 === tokens.length || t.end === ".") return;
		const u = `${t.w}→`;
		const v = `→${tokens[i + 1].w}`;
		link(u, v);
		link(v, u);
		if (t.end === ",") start.add(u);
	});
	const y = (w: string) => 40 + words.indexOf(w) * 44;
	const draw = (seen: Set<string>, now: Set<string>): AlgoStep["panels"] => {
		const tone = (id: string): Tone =>
			now.has(id) ? "hot" : seen.has(id) ? "good" : "";
		const nodes: GraphNode[] = words.flatMap((w) => [
			{ id: `${w}→`, x: 110, y: y(w), t: `${w} ,`, w: 78, tone: tone(`${w}→`) },
			{ id: `→${w}`, x: 370, y: y(w), t: `, ${w}`, w: 78, tone: tone(`→${w}`) },
		]);
		const edges: GraphEdge[] = [...adj].flatMap(([u, vs]) =>
			u.endsWith("→")
				? [...vs].map((v) => ({
						a: u,
						b: v,
						tone: (seen.has(u) && seen.has(v) ? "good" : "") as Tone,
					}))
				: [],
		);
		return [
			{
				kind: "graph",
				w: 480,
				h: 30 + words.length * 44,
				nodes,
				edges,
				labels: [
					{ x: 110, y: 14, t: "comma after the word" },
					{ x: 370, y: 14, t: "comma before the word" },
				],
			},
			{
				kind: "grid",
				cells: [
					tokens.map((t) => {
						const comma = t.end !== "." && seen.has(`${t.w}→`);
						return cell(
							t.w + (t.end === "." ? "." : comma ? "," : ""),
							comma ? (t.end === "," ? "accent" : "good") : "",
						);
					}),
				],
				cellW: 62,
			},
		];
	};
	const steps: AlgoStep[] = [];
	const seen = new Set<string>();
	let layer = start;
	let k = 0;
	while (layer.size) {
		for (const u of layer) seen.add(u);
		const names = [...layer].map((u) =>
			u.endsWith("→") ? `“${u.slice(0, -1)} ,”` : `“, ${u.slice(1)}”`,
		);
		steps.push({
			label: k === 0 ? "start" : `layer ${k}`,
			note:
				k === 0
					? `The text has one comma, after “spot”. That puts ${names.join(", ")} in the queue.`
					: `Reached along the edges: ${names.join(", ")}. Every edge is a pair of neighbouring words, so the comma on it is shared by both ends.`,
			panels: draw(seen, layer),
		});
		const next = new Set<string>();
		for (const u of layer)
			for (const v of adj.get(u) ?? []) if (!seen.has(v)) next.add(v);
		layer = next;
		k++;
	}
	steps.push({
		label: "done",
		note: "The queue is empty. A word gets a comma after it exactly when its left node was reached and it does not end a sentence.",
		panels: draw(seen, new Set()),
	});
	return { title: "Commas spread along a two-sided graph of words", steps };
}

// ------------------------------------------------------------------- 5. partition DP

export function posterizeFigure(
	r = [10, 20, 90, 100, 200],
	p = [3, 1, 2, 2, 1],
	k = 3,
): AlgoFigure {
	const n = r.length;
	const cost = (i: number, j: number) => {
		let P = 0;
		let S = 0;
		let T = 0;
		for (let x = i; x < j; x++) {
			P += p[x];
			S += p[x] * r[x];
			T += p[x] * r[x] * r[x];
		}
		const v = Math.floor((2 * S + P) / (2 * P));
		return { v, c: P * v * v - 2 * S * v + T };
	};
	const dp = Array.from({ length: k + 1 }, () =>
		Array<number>(n + 1).fill(Number.POSITIVE_INFINITY),
	);
	const from = Array.from({ length: k + 1 }, () =>
		Array<number>(n + 1).fill(-1),
	);
	dp[0][0] = 0;
	const table = (
		g: number,
		j: number,
		i: number,
		path: Set<string>,
	): Cell[][] =>
		dp.slice(1).map((row, a) =>
			row.slice(1).map((v, b) => {
				const key = `${a + 1},${b + 1}`;
				const tone: Tone = path.has(key)
					? "good"
					: a + 1 === g && b + 1 === j
						? "hot"
						: a + 1 === g - 1 && b + 1 === i
							? "accent"
							: "";
				return cell(
					Number.isFinite(v) ? v : "–",
					Number.isFinite(v) ? tone : "dim",
				);
			}),
		);
	const heads = r.map((v, j) => `${v} (×${p[j]})`);
	const rowHeads = Array.from(
		{ length: k },
		(_, g) => `${g + 1} group${g ? "s" : ""}`,
	);
	const steps: AlgoStep[] = [];
	for (let g = 1; g <= k; g++)
		for (let j = g; j <= n; j++) {
			const options: string[] = [];
			for (let i = g - 1; i < j; i++) {
				if (!Number.isFinite(dp[g - 1][i])) continue;
				const total = dp[g - 1][i] + cost(i, j).c;
				options.push(`${dp[g - 1][i]} + ${cost(i, j).c}`);
				if (total < dp[g][j]) {
					dp[g][j] = total;
					from[g][j] = i;
				}
			}
			if (g === 1 || j === n) {
				const i = from[g][j];
				const last = r.slice(i, j).join(", ");
				steps.push({
					label: `${g},${j}`,
					note:
						g === 1
							? `One group for the first ${j > 1 ? `${j} colours` : "colour"}: its best single value is ${cost(0, j).v}, at a cost of ${dp[1][j]}.`
							: `All ${n} colours in ${g} groups. Candidates (first groups + last group): ${options.join(", ")}. The smallest is ${dp[g][j]}, with last group {${last}} shown as ${cost(i, j).v}.`,
					panels: [
						{
							kind: "grid",
							title:
								"dp[g][j]: least error for the first j colours in g groups",
							colHeads: heads,
							rowHeads,
							cells: table(g, j, i, new Set()),
							cellW: 78,
						},
					],
				});
			}
		}
	const path = new Set<string>();
	const groups: string[] = [];
	for (let g = k, j = n; g > 0; g--) {
		path.add(`${g},${j}`);
		const i = from[g][j];
		groups.unshift(`{${r.slice(i, j).join(", ")}} → ${cost(i, j).v}`);
		j = i;
	}
	steps.push({
		label: "trace",
		note: `Following the stored choices back from the last cell gives the groups: ${groups.join("; ")}. Total error ${dp[k][n]}.`,
		panels: [
			{
				kind: "grid",
				title: "dp[g][j]: least error for the first j colours in g groups",
				colHeads: heads,
				rowHeads,
				cells: table(0, 0, 0, path),
				cellW: 78,
			},
		],
	});
	return { title: `Splitting ${n} colours into ${k} groups`, steps };
}

// ---------------------------------------------------------- 6. Dijkstra on (city, fuel)

export function fuelFigure(
	price = [4, 1, 9],
	roads: [number, number, number][] = [
		[0, 1, 1],
		[1, 2, 3],
		[0, 2, 4],
	],
	cap = 4,
	s = 0,
	e = 2,
): AlgoFigure {
	const names = "ABCDEFG";
	const n = price.length;
	const dist = Array.from({ length: n }, () =>
		Array<number>(cap + 1).fill(Number.POSITIVE_INFINITY),
	);
	const done = Array.from({ length: n }, () =>
		Array<boolean>(cap + 1).fill(false),
	);
	dist[s][0] = 0;
	const steps: AlgoStep[] = [];
	const snap = (u: number, fu: number, touched: Set<string>): Cell[][] =>
		dist.map((row, c) =>
			row.map((v, x) =>
				cell(
					Number.isFinite(v) ? v : "∞",
					c === u && x === fu
						? "hot"
						: touched.has(`${c},${x}`)
							? "accent"
							: done[c][x]
								? "good"
								: Number.isFinite(v)
									? ""
									: "dim",
				),
			),
		);
	for (;;) {
		let u = -1;
		let fu = -1;
		for (let c = 0; c < n; c++)
			for (let x = 0; x <= cap; x++)
				if (
					!done[c][x] &&
					Number.isFinite(dist[c][x]) &&
					(u < 0 || dist[c][x] < dist[u][fu])
				)
					[u, fu] = [c, x];
		if (u < 0) break;
		done[u][fu] = true;
		const cost = dist[u][fu];
		const touched = new Set<string>();
		const what: string[] = [];
		const relax = (c: number, x: number, v: number, why: string) => {
			if (v >= dist[c][x]) return;
			dist[c][x] = v;
			touched.add(`${c},${x}`);
			what.push(why);
		};
		if (u !== e) {
			if (fu < cap)
				relax(u, fu + 1, cost + price[u], `buy a litre for ${price[u]}`);
			for (const [a, b, d] of roads)
				for (const [x, y] of [
					[a, b],
					[b, a],
				])
					if (x === u && d <= fu)
						relax(y, fu - d, cost, `drive to ${names[y]} with ${fu - d} left`);
		}
		steps.push({
			label: `${names[u]}${fu}`,
			note:
				u === e
					? `Settle (${names[u]}, ${fu}) at cost ${cost}. This is the destination, and no cheaper state is left, so ${cost} is the answer.`
					: `Settle city ${names[u]} with ${fu} litre${fu === 1 ? "" : "s"} at cost ${cost}. ${what.length ? `New or cheaper states: ${what.join("; ")}` : "Nothing improves"}.`,
			panels: [
				{
					kind: "grid",
					title: "cheapest known cost of each state (green: settled)",
					colHeads: Array.from({ length: cap + 1 }, (_, x) => `${x} l`),
					rowHeads: price.map((x, c) => `${names[c]} (${x} per litre)`),
					cells: snap(u, fu, touched),
					cellW: 60,
				},
			],
		});
		if (u === e) break;
	}
	return { title: "Dijkstra over (city, litres in the tank)", steps };
}

// ------------------------------------------------------------- 7. lazy segment tree

export function segmentTreeFigure(
	a = [5, 2, 7, 4, 6, 3, 8, 9],
	upd: [number, number, number] = [1, 5, 3],
	ask: [number, number] = [2, 4],
): AlgoFigure {
	const n = a.length;
	const mn = Array<number>(4 * n).fill(0);
	const add = Array<number>(4 * n).fill(0);
	const range = new Map<number, [number, number]>();
	const build = (v: number, l: number, r: number) => {
		range.set(v, [l, r]);
		if (l === r) {
			mn[v] = a[l];
			return;
		}
		const m = (l + r) >> 1;
		build(2 * v, l, m);
		build(2 * v + 1, m + 1, r);
		mn[v] = Math.min(mn[2 * v], mn[2 * v + 1]);
	};
	build(1, 0, n - 1);
	const W = 640;
	const draw = (
		tone: (v: number) => Tone,
		title: string,
	): AlgoStep["panels"] => {
		const nodes: GraphNode[] = [];
		const edges: GraphEdge[] = [];
		for (const [v, [l, r]] of range) {
			const depth = Math.floor(Math.log2(v));
			nodes.push({
				id: `${v}`,
				x: ((l + r + 1) / 2 / n) * W,
				y: 20 + depth * 58,
				t: add[v] ? `${mn[v]} (${signed(add[v])})` : `${mn[v]}`,
				sub: l === r ? `[${l}]` : `[${l}..${r}]`,
				w: 66,
				tone: tone(v),
			});
			if (v > 1) edges.push({ a: `${v >> 1}`, b: `${v}` });
		}
		return [{ kind: "graph", title, w: W, h: 225, nodes, edges }];
	};
	const steps: AlgoStep[] = [
		{
			label: "build",
			note: "Each node stores the minimum of its range. The leaves are the array; every other node is the smaller of its two children.",
			panels: draw(() => "", "minimum (+pending add) of each range"),
		},
	];
	const covered = new Set<number>();
	const passed = new Set<number>();
	const [ul, ur, ux] = upd;
	const update = (v: number, l: number, r: number) => {
		if (ur < l || r < ul) return;
		if (ul <= l && r <= ur) {
			covered.add(v);
			mn[v] += ux;
			add[v] += ux;
			return;
		}
		passed.add(v);
		const m = (l + r) >> 1;
		update(2 * v, l, m);
		update(2 * v + 1, m + 1, r);
		mn[v] = Math.min(mn[2 * v], mn[2 * v + 1]) + add[v];
	};
	update(1, 0, n - 1);
	const name = (v: number) => {
		const [l, r] = range.get(v) ?? [0, 0];
		return l === r ? `[${l}]` : `[${l}..${r}]`;
	};
	const tone = (v: number): Tone =>
		covered.has(v) ? "good" : passed.has(v) ? "hot" : "";
	steps.push({
		label: `add ${ux} to [${ul}..${ur}]`,
		note: `The range splits into ${[...covered].map(name).join(", ")}. Those nodes (green) take the ${signed(ux)} and remember it as pending; nothing below them is touched. The nodes on the way (orange) are recomputed from their children.`,
		panels: draw(tone, "minimum (+pending add) of each range"),
	});
	covered.clear();
	passed.clear();
	const [ql, qr] = ask;
	const trace: string[] = [];
	const query = (v: number, l: number, r: number, pending: number): number => {
		if (qr < l || r < ql) return Number.POSITIVE_INFINITY;
		if (ql <= l && r <= qr) {
			covered.add(v);
			trace.push(
				`${name(v)} gives ${mn[v]}${pending ? ` ${pending < 0 ? "−" : "+"} ${Math.abs(pending)} pending above = ${mn[v] + pending}` : ""}`,
			);
			return mn[v] + pending;
		}
		passed.add(v);
		const m = (l + r) >> 1;
		return Math.min(
			query(2 * v, l, m, pending + add[v]),
			query(2 * v + 1, m + 1, r, pending + add[v]),
		);
	};
	const got = query(1, 0, n - 1, 0);
	steps.push({
		label: `min of [${ql}..${qr}]`,
		note: `The query stops at ${[...covered].map(name).join(", ")}: ${trace.join("; ")}. The minimum is ${got}.`,
		panels: draw(tone, "minimum (+pending add) of each range"),
	});
	return { title: "A segment tree with lazy addition", steps };
}

// ---------------------------------------------------------- 8. matrix exponentiation

export function gemsFigure(m = 3, upto = 7): AlgoFigure {
	const T = Array.from({ length: m }, (_, i) =>
		Array.from({ length: m }, (_, j) =>
			i === 0 ? (j === 0 || j === m - 1 ? 1 : 0) : j === i - 1 ? 1 : 0,
		),
	);
	let v = [1, ...Array<number>(m - 1).fill(0)];
	const steps: AlgoStep[] = [];
	const vals = [1];
	for (let k = 1; k <= upto; k++) {
		const w = T.map((row) => row.reduce((s, x, j) => s + x * v[j], 0));
		vals.push(w[0]);
		const names = (at: number) => v.map((_, i) => `f(${at - i})`);
		const old = names(k - 1);
		const now = names(k);
		steps.push({
			label: `f(${k})`,
			note: `Top row: f(${k}) = f(${k - 1}) + f(${k - m}) = ${v[0]} + ${v[m - 1]} = ${w[0]}. The other rows copy the previous values down one place.`,
			panels: [
				{
					kind: "grid",
					title: "new window  =  T  ×  old window",
					rowHeads: now,
					cells: w.map((x, i) => [
						cell(x, i === 0 ? "hot" : ""),
						null,
						...T[i].map((t) => cell(t, t ? "accent" : "dim")),
						null,
						cell(v[i], T[0][i] ? "hot" : ""),
						cell(old[i], "dim"),
					]),
					cellW: 48,
				},
				{
					kind: "grid",
					colHeads: Array.from({ length: upto + 1 }, (_, i) => `f(${i})`),
					cells: [
						Array.from({ length: upto + 1 }, (_, i) =>
							i < vals.length
								? cell(vals[i], i === k ? "hot" : "")
								: cell("", "dim"),
						),
					],
					cellW: 48,
				},
			],
		});
		v = w;
	}
	return {
		title: `One matrix multiplication advances the recurrence (M = ${m})`,
		steps,
	};
}

// ------------------------------------------------------------------ 9. Grundy values

export function runGrundy(upto: number): number[] {
	const G = [0];
	for (let L = 1; L <= upto; L++) {
		const seen = new Set<number>();
		for (let i = 0; i < L; i++)
			seen.add(G[Math.max(0, i - 1)] ^ G[Math.max(0, L - i - 2)]);
		let g = 0;
		while (seen.has(g)) g++;
		G.push(g);
	}
	return G;
}

export function palindromeGameFigure(s = "aaaaabcb"): AlgoFigure {
	const n = s.length;
	const G = runGrundy(n);
	const centre = (i: number) => i > 0 && i + 1 < n && s[i - 1] === s[i + 1];
	const runs: [number, number][] = [];
	for (let i = 0; i < n; i++)
		if (centre(i)) {
			if (!centre(i - 1)) runs.push([i, 0]);
			runs[runs.length - 1][1]++;
		}
	const total = runs.reduce((x, [, L]) => x ^ G[L], 0);
	const row = (tone: (i: number) => Tone): Cell[][] => [
		[...s].map((c, i) => cell(c, tone(i))),
	];
	const heads = [...s].map((_, i) => i + 1);
	const strip = (tone: (i: number) => Tone, title: string) => ({
		kind: "grid" as const,
		title,
		colHeads: heads,
		cells: row(tone),
		cellW: 40,
	});
	const table = (hot: Set<number>) => ({
		kind: "grid" as const,
		title: "Grundy value G of a run of L centres",
		rowHeads: ["L", "G"],
		cells: [
			G.map((_, L) => cell(L, "dim")),
			G.map((g, L) => cell(g, hot.has(L) ? "hot" : "")),
		],
		cellW: 40,
	});
	const steps: AlgoStep[] = [
		{
			label: "centres",
			note: `Orange positions have equal neighbours, so they can be cut. They form ${runs.length} separate runs, of lengths ${runs.map((x) => x[1]).join(" and ")}. Nothing else in the string matters.`,
			panels: [
				strip((i) => (centre(i) ? "hot" : ""), "the string"),
				table(new Set()),
			],
		},
		{
			label: "Grundy",
			note: `${runs.length ? `Look up each run and XOR: ${runs.map(([, L]) => `G(${L}) = ${G[L]}`).join(", ")}, total ${total}` : "No run at all, total 0"}. ${total ? "It is not 0, so the first player wins." : "It is 0, so the second player wins."}`,
			panels: [
				strip((i) => (centre(i) ? "hot" : ""), "the string"),
				table(new Set(runs.map((x) => x[1]))),
			],
		},
	];
	if (total) {
		for (const [st, L] of runs) {
			let found = false;
			for (let i = 0; i < L && !found; i++) {
				const l = Math.max(0, i - 1);
				const r = Math.max(0, L - i - 2);
				if ((total ^ G[L] ^ G[l] ^ G[r]) !== 0) continue;
				found = true;
				const cut = st + i;
				const left = (k: number) => centre(k) && Math.abs(k - cut) > 1;
				const rest = runs.filter((x) => x[0] !== st);
				steps.push({
					label: "winning cut",
					note: `Cutting at position ${cut + 1} (red) also spoils the neighbouring centre, because each half now ends there. That run is left with ${l + r} centre${l + r === 1 ? "" : "s"}, so the total becomes ${[...rest.map((x) => G[x[1]]), G[l] ^ G[r]].join(" XOR ")} = 0 and the opponent is in a losing position.`,
					panels: [
						strip(
							(k) => (k === cut ? "bad" : left(k) ? "hot" : ""),
							"after the cut",
						),
						table(new Set([...rest.map((x) => x[1]), l + r])),
					],
				});
			}
			if (found) break;
		}
	}
	return { title: "Independent runs, one XOR", steps };
}
