// SVG and readouts for FabricLab: lays a small fabric (fabric.ts) out at the figure's real width and
// draws either one route or the load of every link. Pure functions returning strings.
import {
	type Fabric,
	type FabricName,
	type Routing,
	type Traffic,
	bisectionShare,
	buildFabric,
	linkLoads,
	routes,
	switchesOn,
	throughput,
} from "./fabric.ts";

export interface FabricState {
	fabric: FabricName;
	traffic: Traffic;
	routing: Routing;
	from: number;
	to: number;
}

export const FABRICS: Record<FabricName, Fabric> = {
	fat: buildFabric("fat"),
	tapered: buildFabric("tapered"),
	fly: buildFabric("fly"),
};

export const fabricHeight = (name: FabricName, width: number) =>
	name === "fly" ? Math.min(500, Math.round(width * 0.98)) : 300;

type Point = [number, number];

function layout(f: Fabric, width: number): Point[] {
	const height = fabricHeight(f.name, width);
	if (f.name === "fly") {
		const big = Math.min(width, height) / 2;
		const ring = big * 0.7;
		const small = big * 0.125;
		return f.nodes.map((n) => {
			const around = (2 * Math.PI * n.pod) / f.pods - Math.PI / 2;
			const cx = width / 2 + ring * Math.cos(around);
			const cy = height / 2 + ring * Math.sin(around);
			const host = n.kind === "host";
			// Routers sit on a small square; each router's two hosts fan out beyond it.
			const r = host ? Math.floor(n.idx / 2) : n.idx;
			const fan = host ? ((n.idx % 2) - 0.5) * 0.62 : 0;
			const turn = around + Math.PI / 4 + (r * Math.PI) / 2 + fan;
			const reach = host ? small * 1.75 : small;
			return [cx + reach * Math.cos(turn), cy + reach * Math.sin(turn)];
		});
	}
	const rows = { core: 30, agg: 110, edge: 190, host: 262, router: 0 };
	const podW = width / f.pods;
	const cores = f.nodes.filter((n) => n.kind === "core").length;
	return f.nodes.map((n) => {
		const y = rows[n.kind];
		if (n.kind === "core") return [(width * (n.idx + 0.5)) / cores, y];
		const count = n.kind === "host" ? f.hostsPerPod : 2;
		const inner = podW * 0.9;
		return [podW * n.pod + podW * 0.05 + (inner * (n.idx + 0.5)) / count, y];
	});
}

const px = (v: number) => v.toFixed(1);

/** Colour class of a link by its load: below, at or above the link speed. */
const loadClass = (v: number) =>
	v > 1.001 ? "over" : v > 0.999 ? "full" : v > 0 ? "some" : "idle";

/** Number of switches from the source host to every other host. */
export function distances(state: FabricState): number[] {
	const f = FABRICS[state.fabric];
	return f.hosts.map((_, h) =>
		switchesOn(routes(f, state.from, h, state.routing)[0].path),
	);
}

export function drawFabric(state: FabricState, width: number): string {
	const f = FABRICS[state.fabric];
	const at = layout(f, width);
	const pair = state.traffic === "pair";
	const load =
		state.traffic === "pair"
			? new Map<string, number>()
			: linkLoads(f, state.traffic, state.routing);
	const onRoute = new Set<string>();
	const touched = new Set<number>();
	if (pair) {
		const rs = routes(f, state.from, state.to, state.routing);
		for (const r of rs) {
			for (const n of r.path) touched.add(n);
			for (let i = 1; i < r.path.length; i++)
				onRoute.add([r.path[i - 1], r.path[i]].sort((a, b) => a - b).join("-"));
		}
	}
	const first = pair
		? routes(f, state.from, state.to, state.routing)[0].path
		: [];
	const main = new Set(
		first.slice(1).map((n, i) => [first[i], n].sort((a, b) => a - b).join("-")),
	);
	const drawn = f.links.map(([a, b]) => {
		const key = [a, b].sort((x, y) => x - y).join("-");
		const v = Math.max(load.get(`${a}>${b}`) ?? 0, load.get(`${b}>${a}`) ?? 0);
		const cls = pair
			? main.has(key)
				? "main"
				: onRoute.has(key)
					? "alt"
					: "idle"
			: loadClass(v);
		const rank = ["idle", "some", "full", "alt", "over", "main"].indexOf(cls);
		return {
			rank,
			svg: `<line class="fab-link ${cls}" x1="${px(at[a][0])}" y1="${px(at[a][1])}" x2="${px(at[b][0])}" y2="${px(at[b][1])}"/>`,
		};
	});
	// Busy links on top of quiet ones.
	const links = drawn.sort((x, y) => x.rank - y.rank).map((l) => l.svg);
	const hostOf = new Map(f.hosts.map((n, h) => [n, h]));
	const far = pair ? distances(state) : [];
	const narrow = width < 480;
	const marks = f.nodes.map((n, i) => {
		const [x, y] = at[i];
		if (n.kind === "host") {
			const h = hostOf.get(i) ?? 0;
			const role =
				pair && h === state.from ? "src" : pair && h === state.to ? "dst" : "";
			const r = role ? 6 : f.name === "fly" ? (narrow ? 2.6 : 4) : 5;
			const hint = pair
				? `host ${h}: ${h === state.from ? "the sender" : `${far[h]} switches away`}`
				: `host ${h}`;
			return `<g class="fab-host ${role}" data-host="${h}"><circle class="hit" cx="${px(x)}" cy="${px(y)}" r="${narrow ? 7 : 10}"/><circle class="dot" cx="${px(x)}" cy="${px(y)}" r="${r}"/><title>${hint}</title></g>`;
		}
		const w = f.name === "fly" ? (narrow ? 6 : 10) : narrow ? 20 : 34;
		const h = f.name === "fly" ? w : 13;
		const on = pair && touched.has(i) ? " on" : "";
		return `<rect class="fab-sw ${n.kind}${on}" x="${px(x - w / 2)}" y="${px(y - h / 2)}" width="${w}" height="${h}" rx="2.5"/>`;
	});
	const text =
		f.name === "fly"
			? ""
			: Array.from(
					{ length: f.pods },
					(_, p) =>
						`<text class="fab-text" x="${px((width / f.pods) * (p + 0.5))}" y="292">pod ${p}</text>`,
				).join("");
	return `${links.join("")}${marks.join("")}${text}`;
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function fabricReadout(state: FabricState): [string, string][] {
	const f = FABRICS[state.fabric];
	const half: [string, string] = [
		"bisection, share of half the hosts",
		`${f.cut} links, ${pct(bisectionShare(f))}`,
	];
	if (state.traffic === "pair") {
		const rs = routes(f, state.from, state.to, state.routing);
		const hops = rs.map((r) => switchesOn(r.path));
		const lo = Math.min(...hops);
		const hi = Math.max(...hops);
		return [
			["switches on the way", lo === hi ? `${lo}` : `${lo} to ${hi}`],
			["paths to choose from", String(rs.length)],
			["farthest host", `${Math.max(...distances(state))} switches`],
			half,
		];
	}
	const load = linkLoads(f, state.traffic, state.routing);
	const top = Math.max(...load.values());
	return [
		["busiest link, if all send at full speed", `${top.toFixed(2)}×`],
		["speed every host can keep", pct(throughput(load))],
		half,
	];
}
