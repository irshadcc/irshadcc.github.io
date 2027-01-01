// Directed graphical models (Bishop & Bishop, chapter 11): paths and d-separation, Markov
// blankets, exact inference on small binary networks, and sum-product on trees. Used by
// GraphExplorer.astro, NetInference.astro and the figures in chapter11Figures.ts.

/** Directed links as [parent, child]. */
export type Link = readonly [string, string];

export const parentsOf = (links: readonly Link[], n: string) =>
	links.filter(([, b]) => b === n).map(([a]) => a);
export const childrenOf = (links: readonly Link[], n: string) =>
	links.filter(([a]) => a === n).map(([, b]) => b);

export function descendantsOf(
	links: readonly Link[],
	n: string,
	seen = new Set<string>(),
): Set<string> {
	for (const c of childrenOf(links, n))
		if (!seen.has(c)) {
			seen.add(c);
			descendantsOf(links, c, seen);
		}
	return seen;
}

/** Every path from a to b that visits no node twice, ignoring the arrow directions. */
export function pathsBetween(
	links: readonly Link[],
	a: string,
	b: string,
): string[][] {
	const out: string[][] = [];
	const walk = (path: string[]) => {
		const at = path[path.length - 1];
		if (at === b) {
			out.push(path);
			return;
		}
		for (const n of [...parentsOf(links, at), ...childrenOf(links, at)])
			if (!path.includes(n)) walk([...path, n]);
	};
	walk([a]);
	return out.sort((p, q) => p.length - q.length);
}

export type Meeting = "head-to-tail" | "tail-to-tail" | "head-to-head";

export interface PathNode {
	id: string;
	meeting: Meeting;
	blocks: boolean;
	/** For an open head-to-head node: the observed node that opens it. */
	openedBy?: string;
}

/** The d-separation rule for each inner node of a path, given the observed nodes. */
export function inspectPath(
	links: readonly Link[],
	path: readonly string[],
	observed: ReadonlySet<string>,
): PathNode[] {
	const into = (a: string, b: string) =>
		links.some(([p, c]) => p === a && c === b);
	return path.slice(1, -1).map((id, i) => {
		const fromLeft = into(path[i], id);
		const fromRight = into(path[i + 2], id);
		if (fromLeft && fromRight) {
			const openedBy = [id, ...descendantsOf(links, id)].find((n) =>
				observed.has(n),
			);
			return { id, meeting: "head-to-head", blocks: !openedBy, openedBy };
		}
		return {
			id,
			meeting: fromLeft || fromRight ? "head-to-tail" : "tail-to-tail",
			blocks: observed.has(id),
		};
	});
}

export const dSeparated = (
	links: readonly Link[],
	a: string,
	b: string,
	observed: ReadonlySet<string>,
) =>
	pathsBetween(links, a, b).every((p) =>
		inspectPath(links, p, observed).some((n) => n.blocks),
	);

export function markovBlanket(links: readonly Link[], n: string) {
	const parents = parentsOf(links, n);
	const children = childrenOf(links, n);
	const coParents = [
		...new Set(children.flatMap((c) => parentsOf(links, c))),
	].filter((p) => p !== n && !parents.includes(p) && !children.includes(p));
	return { parents, children, coParents };
}

/** A binary variable with p(node = 1 | parents); the first parent is the most significant bit. */
export interface BinaryNode {
	id: string;
	parents: string[];
	p1: number[];
}

export type Evidence = Record<string, 0 | 1>;

/** Calls f with every complete assignment and its joint probability. Parents must come first. */
export function enumerate(
	net: readonly BinaryNode[],
	f: (z: Evidence, p: number) => void,
) {
	const z: Evidence = {};
	const go = (i: number, p: number) => {
		if (i === net.length) {
			f(z, p);
			return;
		}
		const n = net[i];
		const p1 = n.p1[n.parents.reduce((k, q) => 2 * k + z[q], 0)];
		for (const v of [0, 1] as const) {
			z[n.id] = v;
			go(i + 1, p * (v ? p1 : 1 - p1));
		}
	};
	go(0, 1);
}

/** p(node = 1 | evidence) for every node, and p(evidence). */
export function posteriors(net: readonly BinaryNode[], evidence: Evidence) {
	let total = 0;
	const sum: Record<string, number> = Object.fromEntries(
		net.map((n) => [n.id, 0]),
	);
	enumerate(net, (z, p) => {
		for (const k in evidence) if (z[k] !== evidence[k]) return;
		total += p;
		for (const n of net) if (z[n.id]) sum[n.id] += p;
	});
	for (const k in sum) sum[k] /= total;
	return { p: sum, evidence: total };
}

/** Conditional mutual information I(a; b | given) in bits. */
export function mutualInformation(
	net: readonly BinaryNode[],
	a: string,
	b: string,
	given: readonly string[],
): number {
	const table = new Map<string, number[]>();
	enumerate(net, (z, p) => {
		const key = given.map((g) => z[g]).join("");
		const t = table.get(key) ?? [0, 0, 0, 0];
		t[2 * z[a] + z[b]] += p;
		table.set(key, t);
	});
	let bits = 0;
	for (const t of table.values()) {
		const s = t[0] + t[1] + t[2] + t[3];
		for (let i = 0; i < 4; i++) {
			const pa = i < 2 ? t[0] + t[1] : t[2] + t[3];
			const pb = i % 2 ? t[1] + t[3] : t[0] + t[2];
			if (t[i] > 0) bits += t[i] * Math.log2((t[i] * s) / (pa * pb));
		}
	}
	return Math.max(0, bits);
}

/** Fixed, irregular probabilities for a graph, so that dependence shows up in the numbers. */
export function arbitraryNet(
	ids: readonly string[],
	links: readonly Link[],
): BinaryNode[] {
	let s = 7;
	const next = () => {
		s = (s * 16807) % 2147483647;
		return s / 2147483647;
	};
	for (let i = 0; i < 5; i++) next();
	const done = new Set<string>();
	const out: BinaryNode[] = [];
	while (out.length < ids.length) {
		const id = ids.find(
			(n) => !done.has(n) && parentsOf(links, n).every((p) => done.has(p)),
		);
		if (!id) throw new Error("the graph has a directed cycle");
		done.add(id);
		const parents = parentsOf(links, id);
		// Alternate low and high values so that every parent matters.
		const p1 = Array.from({ length: 2 ** parents.length }, (_, k) => {
			const ones = k.toString(2).replace(/0/g, "").length;
			return ones % 2 ? 0.65 + 0.3 * next() : 0.08 + 0.3 * next();
		});
		out.push({ id, parents, p1 });
	}
	return out;
}

export interface Message {
	from: string;
	to: string;
	/** One number per state of the receiver. */
	value: number[];
}

/**
 * Sum-product on a tree in which every node has at most one parent. Messages run from the
 * leaves to `root` and back; each is computed from the messages that have arrived before it.
 */
export function sumProduct(
	net: readonly BinaryNode[],
	root: string,
	evidence: Evidence = {},
) {
	const byId = new Map(net.map((n) => [n.id, n]));
	const links = net.flatMap((n) => n.parents.map((p): Link => [p, n.id]));
	const near = (n: string) => [...parentsOf(links, n), ...childrenOf(links, n)];
	// What a node knows by itself: its prior if it has no parent, and its evidence.
	const local = (n: string) => {
		const d = byId.get(n) as BinaryNode;
		return [0, 1].map((v) => {
			if (n in evidence && evidence[n] !== v) return 0;
			return d.parents.length ? 1 : v ? d.p1[0] : 1 - d.p1[0];
		});
	};
	const pair = (a: string, va: number, b: string, vb: number) => {
		const nb = byId.get(b) as BinaryNode;
		if (nb.parents[0] === a) return vb ? nb.p1[va] : 1 - nb.p1[va];
		const na = byId.get(a) as BinaryNode;
		return va ? na.p1[vb] : 1 - na.p1[vb];
	};
	const messages: Message[] = [];
	const incoming = (n: string, except?: string) =>
		messages
			.filter((m) => m.to === n && m.from !== except)
			.reduce((t, m) => t.map((x, v) => x * m.value[v]), local(n));
	const send = (from: string, to: string) => {
		const t = incoming(from, to);
		messages.push({
			from,
			to,
			value: [0, 1].map((v) =>
				t.reduce((s, x, u) => s + x * pair(from, u, to, v), 0),
			),
		});
	};
	const inward = (n: string, up?: string) => {
		for (const k of near(n)) if (k !== up) inward(k, n);
		if (up) send(n, up);
	};
	const outward = (n: string, up?: string) => {
		for (const k of near(n))
			if (k !== up) {
				send(n, k);
				outward(k, n);
			}
	};
	inward(root);
	outward(root);
	const marginal = (n: string) => {
		const t = incoming(n);
		const s = t[0] + t[1];
		return { values: t.map((x) => x / s), sum: s };
	};
	return { messages, marginal };
}
