// Street models and their SVG projections. Ray casting and labelling use
// the same world coordinates as the other driving figures. The diagrams are
// rendered once at build time and again in the browser when a control changes.
import {
	type Box3,
	type LidarPoint,
	centerTarget,
	corners,
	pillarize,
	scan,
	spec32,
	street,
} from "./driving.ts";

export type XYZ = [number, number, number];
export const [car, van, person] = ["lead car", "parked van", "pedestrian"].map(
	(name) => {
		const box = street.find((b) => b.name === name);
		if (!box) throw new Error(`Missing object ${name}`);
		return { ...box, vx: 0, vy: 0 };
	},
);
export const rear = car.x - car.l / 2;
export const cell = 0.8;
export const origin = -51.2;
const xyz = (p: LidarPoint): XYZ => [p.x, p.y, p.z];

/** Freeze the scene, moving only the sensor. Match firings by ring and
 * azimuth to tell exactly which rays would hit the person without the van. */
export function visibility(distance: number, parked: boolean) {
	const capture = (objects: Box3[]) =>
		scan(
			objects.map((b) => ({ ...b, x: b.x - distance })),
			spec32,
		)
			.filter((p) => p.obj >= 0)
			.map((p) => ({ ...p, x: p.x + distance }));
	const clear = capture([car, person]);
	const actual = parked ? capture([car, person, van]) : clear;
	const pixel = (p: LidarPoint) => p.col * spec32.beams + p.ring;
	const hits = new Map(actual.map((p) => [pixel(p), p]));
	const rays = clear
		.filter((p) => p.obj === 1)
		.map((end) => {
			const hit = hits.get(pixel(end));
			if (!hit) throw new Error("Adding the van cannot remove a return");
			return { end, hit };
		});
	return { actual, rays, seen: rays.filter((r) => r.hit.obj === 1).length };
}

/** The box can grow away from the observer without changing the visible face. */
export function carSample(length: number) {
	const box = { ...car, l: length, x: rear + length / 2 };
	const points = scan([box], spec32).filter((p) => p.obj === 0);
	const pillars = pillarize(
		points,
		{ x0: origin, y0: origin, nx: 128, ny: 128, size: cell },
		Number.POSITIVE_INFINITY,
	);
	return {
		box,
		points,
		pillars,
		target: centerTarget(box, origin, origin, cell),
	};
}

function view(zoom: boolean, top: boolean, brake = false) {
	const yaw = top ? 0 : zoom ? 0.55 : 0.35;
	const tilt = top ? Math.PI / 2 : zoom ? 0.48 : 0.61;
	const scale = brake ? 23 : zoom ? (top ? 55 : 51) : top ? 26 : 25;
	const layers: string[] = [];
	function project([x, y, z]: XYZ) {
		const a = x - (brake ? 13 : zoom ? 15 : 7);
		const b = y - (zoom ? 0 : -2);
		const u = Math.cos(yaw) * a - Math.sin(yaw) * b;
		const v = Math.sin(yaw) * a + Math.cos(yaw) * b;
		return [
			300 + scale * u,
			(top ? 154 : zoom ? 184 : 163) -
				scale * (Math.sin(tilt) * v + Math.cos(tilt) * z),
		];
	}
	const at = (p: XYZ) =>
		project(p)
			.map((n) => n.toFixed(1))
			.join(",");
	function line(a: XYZ, b: XYZ, cls: string) {
		layers.push(`<path d="M${at(a)}L${at(b)}" class="${cls}"/>`);
	}
	function face(points: XYZ[], cls: string) {
		layers.push(
			`<polygon points="${points.map(at).join(" ")}" class="${cls}"/>`,
		);
	}
	function tile(x: number, y: number, w: number, h: number, cls: string) {
		face(
			[
				[x, y, 0],
				[x + w, y, 0],
				[x + w, y + h, 0],
				[x, y + h, 0],
			],
			cls,
		);
	}
	function dots(points: XYZ[], cls: string) {
		if (points.length)
			layers.push(
				`<path d="${points.map((p) => `M${at(p)}h0.01`).join("")}" class="ls-dots ${cls}"/>`,
			);
	}
	function label(p: XYZ, label: string, dy: number) {
		const [x, y] = project(p);
		layers.push(
			`<text x="${x.toFixed(1)}" y="${(y + dy).toFixed(1)}">${label}</text>`,
		);
	}
	function solid(
		b: Pick<Box3, "x" | "y" | "l" | "w" | "yaw" | "h">,
		cls: string,
	) {
		const ring = corners(b);
		const floor = ring.map(([x, y]): XYZ => [x, y, 0]);
		const roof = ring.map(([x, y]): XYZ => [x, y, b.h]);
		layers.push(`<g class="ls-solid ${cls}">`);
		if (!top) {
			// Looking from negative x and y. Sort faces by their outward normals.
			for (let i = 0; i < 4; i++) {
				const j = (i + 1) % 4;
				const dx = floor[j][0] - floor[i][0];
				const dy = floor[j][1] - floor[i][1];
				if (dy * Math.sin(yaw) - dx * Math.cos(yaw) > 0)
					face([floor[i], floor[j], roof[j], roof[i]], "ls-side");
			}
		}
		face(roof, "ls-roof");
		layers.push("</g>");
	}
	return { line, tile, dots, label, solid, svg: () => layers.join("") };
}

export function streetScene(distance: number, parked: boolean, top: boolean) {
	const v = view(false, top);
	const { rays, actual, seen } = visibility(distance, parked);
	v.tile(-3, -6.3, 21, 8.3, "ls-road");
	for (const y of [-6.3, -2, 2])
		v.line([-3, y, 0], [18, y, 0], y === -2 ? "ls-divider" : "ls-grid");
	for (let x = -2; x <= 17; x++) v.line([x, -6.3, 0], [x, -5.9, 0], "ls-grid");
	const sensor: XYZ = [distance, 0, spec32.height];
	v.solid(car, "ls-vehicle");
	v.solid({ ...car, x: distance, y: 0, h: 1.25 }, "ls-ego");
	v.solid(
		{ ...car, x: distance - 0.2, y: 0, l: 2.3, w: 1.65, h: 1.65 },
		"ls-ego",
	);
	v.dots([sensor], "ls-sensor");
	if (parked) v.solid(van, "ls-vehicle");
	v.solid(person, "ls-person");

	// Show one real laser path per azimuth, at the beam closest to waist height.
	const fan = new Map<number, (typeof rays)[number]>();
	for (const r of rays) {
		const old = fan.get(r.end.col);
		if (!old || Math.abs(r.end.z - 0.9) < Math.abs(old.end.z - 0.9))
			fan.set(r.end.col, r);
	}
	for (const { hit, end } of fan.values()) {
		v.line(sensor, xyz(hit), "ls-ray");
		if (hit.obj !== 1) v.line(xyz(hit), xyz(end), "ls-shadow");
	}
	v.dots(actual.filter((p) => p.obj !== 1).map(xyz), "ls-hits");
	v.dots(actual.filter((p) => p.obj === 1).map(xyz), "ls-direct");
	v.label(
		[distance, 0, spec32.height],
		`x = ${distance.toFixed(1)} m`,
		top ? -35 : -29,
	);
	v.label([car.x, car.y, car.h], "Lead car", top ? -35 : -32);
	if (parked) v.label([van.x, van.y, 0], "Parked van", 43);
	v.label([person.x, person.y, 0], "Pedestrian", 32);
	const blocked = rays.length - seen;
	const note = blocked
		? "The dashed paths show where the light would have gone without the van. The dots mark actual hits."
		: "All the rays aimed at the pedestrian get through. The dots mark actual hits.";
	return {
		mode: "visibility" as const,
		distance,
		parked,
		seen,
		blocked,
		actual,
		fan: [...fan.values()],
		svg: v.svg(),
		note,
		metric: "Pedestrian returns",
		equation: `${rays.length} aimed − ${blocked} blocked = ${seen} hits`,
	};
}

export function centreScene(length: number, top: boolean) {
	const v = view(true, top);
	const { box, points, pillars, target } = carSample(length);
	const edge = (i: number) => origin + i * cell;
	for (let i = 76; i <= 89; i++)
		v.line([edge(i), -2.4, 0], [edge(i), 2.4, 0], "ls-grid");
	for (let j = 61; j <= 67; j++)
		v.line([edge(76), edge(j), 0], [edge(89), edge(j), 0], "ls-grid");
	for (const p of pillars) {
		v.tile(edge(p.ix), edge(p.iy), cell, cell, "ls-input");
	}
	const [ix, iy] = target.cell;
	v.tile(edge(ix), edge(iy), cell, cell, "ls-target");
	v.solid(box, "ls-object");
	const centre: XYZ = [box.x, box.y, box.h / 2];
	v.line([box.x, box.y, 0], centre, "ls-ray");
	v.line([rear, box.y, box.h / 2], centre, "ls-ray");
	v.dots(points.map(xyz), "ls-hits");
	v.dots([centre], "ls-mark");
	v.label([rear, box.y, box.h], "Rear face", top ? -75 : -39);
	v.label([box.x, box.y - 1.1, 0], `Centre at ${box.x.toFixed(1)} m`, 31);
	return {
		svg: v.svg(),
		mode: "centre" as const,
		box,
		points,
		pillars,
		target,
		metric: "Centre = rear + L / 2",
		equation: `${rear.toFixed(1)} + ${length.toFixed(1)} ÷ 2 = ${box.x.toFixed(1)} m`,
		note: `${points.length} returns occupy ${pillars.length} blue cells. The orange cell (${ix}, ${iy}) contains the labelled centre, ${(length / 2).toFixed(1)} m beyond the rear face.`,
	};
}

// Start at the first visible position in the half-metre replay. The reference
// line is through the centre of the pedestrian, not the edge of a safety zone.
export const start = 5.5;
export const bumper = start + car.l / 2;
export const available = person.x - bumper;
export const deceleration = 5;

export function brakeScene(speed: number, delay: number, top: boolean) {
	const coast = speed * delay;
	const brake = speed ** 2 / (2 * deceleration);
	const stop = coast + brake;
	const margin = available - stop;
	const v = view(false, top, true);
	v.tile(1, -6, 24, 8, "ls-road");
	v.line([1, -2, 0], [25, -2, 0], "ls-divider");
	v.solid({ ...car, x: start, y: 0 }, "ls-ego");
	v.solid(van, "ls-vehicle");
	v.solid(person, "ls-person");
	v.tile(bumper, -0.65, coast, 1.3, "ls-input");
	v.tile(bumper + coast, -0.65, brake, 1.3, "ls-target");
	v.line([person.x, -5, 0], [person.x, 1.8, 0], "ls-shadow");
	v.line([bumper + stop, -1, 0], [bumper + stop, 1, 0], "ls-ray");
	v.label([bumper + stop, 1, 0], `Stop · ${stop.toFixed(1)} m`, -18);
	v.label([person.x, -5.2, 0], `Line at ${available.toFixed(1)} m`, 28);
	return {
		mode: "braking" as const,
		speed,
		delay,
		coast,
		brake,
		stop,
		margin,
		svg: v.svg(),
		metric: "Stopping distance   d = vτ + v² / (2b)",
		equation: `${speed} × ${delay.toFixed(1)} + ${speed}² ÷ ${2 * deceleration} = ${stop.toFixed(1)} m`,
		note: `The bumper travels ${coast.toFixed(1)} m during the delay and ${brake.toFixed(1)} m while braking. It stops ${Math.abs(margin) < 1e-9 ? "on the line" : `${Math.abs(margin).toFixed(1)} m ${margin > 0 ? "before" : "past"} the line`}.`,
	};
}

export type StreetFrame = ReturnType<
	typeof streetScene | typeof centreScene | typeof brakeScene
>;
