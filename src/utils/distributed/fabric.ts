// Two cluster networks small enough to draw, and the traffic they can carry.
//   "fat"     a k = 4 fat tree: 4 pods, 16 hosts, 4-port switches, as many links up as down
//   "tapered" the same tree with half of its core switches, so 2:1 oversubscribed above the pods
//   "fly"     the dragonfly of Kim et al. (2008), figure 5: p = 2 hosts and h = 2 global links per
//             router, a = 4 routers per group, 9 groups, 72 hosts
// Every link carries 1 unit in each direction. Traffic is split evenly over the allowed paths, which
// is what ideal load balancing would reach. Drawing is in fabricDraw.ts.

export type FabricName = "fat" | "tapered" | "fly";
export type Traffic = "pair" | "uniform" | "next";
export type Routing = "minimal" | "detour";
export type NodeKind = "host" | "edge" | "agg" | "core" | "router";

export interface FabricNode {
	kind: NodeKind;
	/** Pod or group; -1 for core switches. */
	pod: number;
	/** Position inside the pod (or inside the core row). */
	idx: number;
}

export interface Fabric {
	name: FabricName;
	nodes: FabricNode[];
	/** Undirected links as node index pairs. */
	links: [number, number][];
	/** Node index of host h. */
	hosts: number[];
	hostsPerPod: number;
	pods: number;
	/** Links cut by the cheapest split of the hosts into two halves (found with an exact solver). */
	cut: number;
}

export interface Route {
	path: number[];
	weight: number;
}

const K = 4;
/** Dragonfly parameters: hosts per router, routers per group, global links per router. */
export const FLY = { p: 2, a: 4, h: 2, g: 9 };

export function buildFabric(name: FabricName): Fabric {
	return name === "fly" ? buildFly() : buildTree(name);
}

function buildTree(name: "fat" | "tapered"): Fabric {
	const half = K / 2;
	const nodes: FabricNode[] = [];
	const links: [number, number][] = [];
	const hosts: number[] = [];
	const add = (kind: NodeKind, pod: number, idx: number) =>
		nodes.push({ kind, pod, idx }) - 1;
	// Each aggregation switch j reaches the cores of its own column group j.
	const perAgg = name === "fat" ? half : half / 2;
	const cores = Array.from({ length: half * perAgg }, (_, c) =>
		add("core", -1, c),
	);
	for (let pod = 0; pod < K; pod++) {
		const aggs = Array.from({ length: half }, (_, j) => add("agg", pod, j));
		const edges = Array.from({ length: half }, (_, j) => add("edge", pod, j));
		aggs.forEach((a, j) => {
			for (let c = 0; c < perAgg; c++) links.push([a, cores[j * perAgg + c]]);
			for (const e of edges) links.push([e, a]);
		});
		edges.forEach((e, j) => {
			for (let i = 0; i < half; i++) {
				const h = add("host", pod, j * half + i);
				hosts.push(h);
				links.push([h, e]);
			}
		});
	}
	const hostsPerPod = half * half;
	const cut = name === "fat" ? 8 : 4;
	return { name, nodes, links, hosts, hostsPerPod, pods: K, cut };
}

function buildFly(): Fabric {
	const { p, a, h, g } = FLY;
	const nodes: FabricNode[] = [];
	const links: [number, number][] = [];
	const hosts: number[] = [];
	for (let pod = 0; pod < g; pod++)
		for (let r = 0; r < a; r++) nodes.push({ kind: "router", pod, idx: r });
	for (let pod = 0; pod < g; pod++) {
		for (let r = 0; r < a; r++) {
			for (let s = r + 1; s < a; s++) links.push([pod * a + r, pod * a + s]);
			for (let i = 0; i < p; i++) {
				const id = nodes.push({ kind: "host", pod, idx: r * p + i }) - 1;
				hosts.push(id);
				links.push([id, pod * a + r]);
			}
		}
		// Global port j leads to the group j + 1 further round the ring; add each link once.
		for (let j = 0; j < a * h; j++) {
			const to = (pod + j + 1) % g;
			if (pod < to) links.push([gateway(pod, to), gateway(to, pod)]);
		}
	}
	return {
		name: "fly",
		nodes,
		links,
		hosts,
		hostsPerPod: a * p,
		pods: g,
		cut: 18,
	};
}

/** Router of `from` that holds the one global link to group `to`. */
function gateway(from: number, to: number): number {
	const { a, h, g } = FLY;
	const port = (to - from - 1 + g) % g;
	return from * a + Math.floor(port / h);
}

const squash = (path: number[]) => path.filter((n, i) => n !== path[i - 1]);

/** The paths between two hosts and the share of their traffic each one takes. */
export function routes(
	f: Fabric,
	src: number,
	dst: number,
	routing: Routing = "minimal",
): Route[] {
	const s = f.hosts[src];
	const d = f.hosts[dst];
	if (s === d) return [{ path: [s], weight: 1 }];
	const even = (paths: number[][]) =>
		paths.map((path) => ({ path, weight: 1 / paths.length }));
	const gs = f.nodes[s].pod;
	const gd = f.nodes[d].pod;
	if (f.name === "fly") {
		const { a, p, g } = FLY;
		const rs = gs * a + Math.floor(f.nodes[s].idx / p);
		const rd = gd * a + Math.floor(f.nodes[d].idx / p);
		if (gs === gd) return even([squash([s, rs, rd, d])]);
		if (routing === "minimal")
			return even([squash([s, rs, gateway(gs, gd), gateway(gd, gs), rd, d])]);
		const via = Array.from({ length: g }, (_, x) => x).filter(
			(x) => x !== gs && x !== gd,
		);
		return even(
			via.map((x) =>
				squash([
					s,
					rs,
					gateway(gs, x),
					gateway(x, gs),
					gateway(x, gd),
					gateway(gd, x),
					rd,
					d,
				]),
			),
		);
	}
	const find = (kind: NodeKind, pod: number) =>
		f.nodes.flatMap((n, i) => (n.kind === kind && n.pod === pod ? [i] : []));
	const edge = (pod: number, idx: number) =>
		find("edge", pod)[Math.floor(idx / (K / 2))];
	const es = edge(gs, f.nodes[s].idx);
	const ed = edge(gd, f.nodes[d].idx);
	if (es === ed) return even([[s, es, d]]);
	const up = find("agg", gs);
	if (gs === gd) return even(up.map((x) => [s, es, x, ed, d]));
	const down = find("agg", gd);
	const cores = find("core", -1);
	const perAgg = cores.length / up.length;
	return even(
		cores.map((c, i) => {
			const j = Math.floor(i / perAgg);
			return [s, es, up[j], c, down[j], ed, d];
		}),
	);
}

/** Switches a packet passes on the (first) path between two hosts. */
export const switchesOn = (path: number[]) => Math.max(0, path.length - 2);

/** Load of every directed link, keyed "from>to", when each host sends 1 unit. */
export function linkLoads(
	f: Fabric,
	traffic: "uniform" | "next",
	routing: Routing = "minimal",
): Map<string, number> {
	const load = new Map<string, number>();
	const n = f.hosts.length;
	for (let s = 0; s < n; s++) {
		const pod = Math.floor(s / f.hostsPerPod);
		const next = ((pod + 1) % f.pods) * f.hostsPerPod;
		const targets =
			traffic === "uniform"
				? Array.from({ length: n }, (_, d) => d).filter((d) => d !== s)
				: Array.from({ length: f.hostsPerPod }, (_, i) => next + i);
		for (const d of targets)
			for (const r of routes(f, s, d, routing))
				for (let i = 1; i < r.path.length; i++) {
					const key = `${r.path[i - 1]}>${r.path[i]}`;
					load.set(key, (load.get(key) ?? 0) + r.weight / targets.length);
				}
	}
	return load;
}

/** Share of its link speed every host can sustain: 1 / (load of the busiest link), at most 1. */
export function throughput(load: Map<string, number>): number {
	return Math.min(1, 1 / Math.max(...load.values()));
}

/** Bisection bandwidth as a share of what half of the hosts can send. */
export const bisectionShare = (f: Fabric) => f.cut / (f.hosts.length / 2);

/** Hosts of a full k-ary fat tree and of a balanced maximum-size dragonfly. */
export const fatTreeHosts = (k: number) => k ** 3 / 4;
export const dragonflyHosts = (p: number, a: number, h: number) =>
	a * p * (a * h + 1);
