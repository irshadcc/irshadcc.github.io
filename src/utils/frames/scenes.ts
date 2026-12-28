// The eight figures of FrameLab.astro as pure functions: control values and a
// viewpoint in, SVG and readouts out. They run at build time and again in the
// browser, so a page without scripts still shows every figure.
import {
	type M4,
	type V3,
	arm,
	bodyTcv,
	carTcam,
	carTlidar,
	cube,
	cvTgl,
	direction,
	inv,
	lidarChain,
	mapTcar,
	move,
	mul,
	origin,
	point,
	rotX,
	rotY,
	rotZ,
	route,
	tree,
} from "./frames.ts";
import { Sketch, type View, label } from "./view.ts";

export type Mode =
	| "point"
	| "order"
	| "gimbal"
	| "sides"
	| "tree"
	| "lidar"
	| "arm"
	| "cameras";
export type Slider = {
	name: string;
	min: number;
	max: number;
	step: number;
	value: number;
	unit: string;
};
export type Choice = { name: string; options: string[]; value: number };
export type Control = Slider | Choice;
export type Scene = {
	svg: string;
	readouts: [string, string][];
	note: string;
};

const slider = (
	name: string,
	min: number,
	max: number,
	step: number,
	value: number,
	unit = "°",
): Slider => ({ name, min, max, step, value, unit });

/** Fixed-point number with a real minus sign and no "-0.00". */
export const num = (v: number, d = 2) => {
	const s = Math.abs(v).toFixed(d);
	return (v < 0 && Number(s) !== 0 ? "−" : "") + s;
};
export const vec = (p: number[], d = 2) =>
	`(${p.map((v) => num(v, d)).join(", ")})`;

const frames = [
	"map",
	"odom",
	"base_link",
	"lidar",
	"camera_link",
	"camera_optical",
];

export const specs: Record<
	Mode,
	{
		title: string;
		alt: string;
		caption: string;
		height: number;
		view: View | null; // null: a flat diagram that cannot be turned
		controls: Control[];
	}
> = {
	point: {
		title: "One point, two sets of coordinates",
		alt: "Frame A and a rotated, shifted frame B with one orange point. Dashed segments along the axes of the chosen frame lead to the point.",
		caption:
			"The dashed path walks along x, then y, then z of the frame you measure in. The point never moves.",
		height: 290,
		view: { az: -98, el: 36 },
		controls: [
			{ name: "Measure in", options: ["Frame A", "Frame B"], value: 1 },
			slider("Turn B about z", -90, 90, 5, 30),
			slider("Slide B along x", 1, 5, 0.5, 3, " m"),
		],
	},
	order: {
		title: "The same two quarter turns, in opposite orders",
		alt: "Two model aircraft. Turning about z then x leaves the left one pointing up. Turning about x then z leaves the right one pointing along y.",
		caption:
			"Both aircraft start with the nose along x and the fin along z. Every turn is about the fixed axes drawn here.",
		height: 260,
		view: { az: -50, el: 24 },
		controls: [slider("Progress through both turns", 0, 180, 5, 180)],
	},
	gimbal: {
		title: "Yaw, pitch and roll on three nested rings",
		alt: "An aircraft inside three rings. As pitch approaches 90 degrees the roll axis lines up with the vertical yaw axis.",
		caption:
			"Each ring turns everything inside it. The outer ring is yaw, the middle one pitch and the inner one roll. With z up and y left, positive pitch points the nose down.",
		height: 300,
		view: { az: -85, el: 20 },
		controls: [
			slider("Yaw", -90, 90, 5, 40),
			slider("Pitch", -90, 90, 5, 20),
			slider("Roll", -90, 90, 5, 10),
		],
	},
	sides: {
		title: "One motion, multiplied on either side",
		alt: "Top view of a car on a grid. Multiplying on the right moves it along its own nose. Multiplying on the left moves it along the map x axis and swings it about the map origin.",
		caption:
			"Top view with one-metre squares. Δ turns by the chosen angle and moves 2 m along x. The dashed arc shows the turn about the map origin.",
		height: 300,
		view: null,
		controls: [
			slider("Car heading", 0, 180, 5, 90),
			slider("Turn in Δ", 0, 90, 5, 0),
		],
	},
	tree: {
		title: "Reading a transform off the tree",
		alt: "A tree of frames from map to odom to base_link, which branches to the lidar and the camera. The route between two chosen frames is highlighted.",
		caption:
			"Every edge stores the transform from child to parent. Going up uses it as stored, going down uses its inverse.",
		height: 270,
		view: null,
		controls: [
			{ name: "From", options: frames, value: 3 },
			{ name: "To", options: frames, value: 5 },
		],
	},
	lidar: {
		title: "One lidar return on its way to a pixel",
		alt: "A car with a lidar and a camera looks at an orange cone. The highlighted axes jump from lidar to car, map, car again and camera while the cone stays still. A zoomed image crop shows the correct pixel and the one that ignores the car's motion.",
		caption:
			"The car drives at 10 m/s and turns left at 20° per second. The lower panel is a 240 × 100 px crop of a 1600 × 900 image. Its circle uses both car poses, its cross only one.",
		height: 430,
		view: { az: -78, el: 42 },
		controls: [
			{
				name: "Express the point in",
				options: ["Lidar", "Car t₀", "Map", "Car t₁", "Camera"],
				value: 0,
			},
			slider("Camera delay", 0, 100, 10, 50, " ms"),
		],
	},
	arm: {
		title: "A camera on the wrist of a robot arm",
		alt: "A three-joint arm looks down at an orange cube. Moving a joint changes the cube's camera coordinates and leaves its base coordinates alone.",
		caption:
			"The cube is bolted to the table. Links are 0.5 m and 0.4 m long, and the shoulder is 0.4 m above the table.",
		height: 300,
		view: { az: -60, el: 22 },
		controls: [
			slider("Base yaw", -30, 60, 5, 15),
			slider("Shoulder", -60, 0, 5, -30),
			slider("Elbow", 30, 110, 5, 75),
		],
	},
	cameras: {
		title: "One camera, three choices of axes",
		alt: "The same camera drawn three times with body axes, OpenCV axes and OpenGL axes, looking at the same orange point.",
		caption:
			"All three frames share an origin and look the same way. Only the names of the directions differ.",
		height: 230,
		view: { az: -140, el: 26 },
		controls: [
			slider("Ahead", 1, 3, 0.25, 2, " m"),
			slider("Right", -1, 1, 0.25, 0.5, " m"),
			slider("Up", -1, 1, 0.25, 0.75, " m"),
		],
	},
};

function aircraft(s: Sketch, T: M4, k: number) {
	const at = (x: number, y: number, z: number) =>
		point(T, [x * k, y * k, z * k]);
	s.path(
		[at(0.25, 0, 0), at(-0.3, 0.8, 0), at(-0.3, -0.8, 0)],
		"fl-wing",
		true,
	);
	s.path([at(-0.35, 0, 0), at(-0.8, 0, 0.5), at(-0.8, 0, 0)], "fl-fin", true);
	s.path([at(1, 0, 0), at(-0.8, 0, 0)], "fl-hull");
	s.dot(at(1, 0, 0), 4.5, "fl-nose");
}
function car(s: Sketch, T: M4, cls: string) {
	s.box(T, [-1, -0.9, 0.3], [3.4, 0.9, 0.95], cls);
	s.box(T, [-0.5, -0.8, 0.95], [1.7, 0.8, 1.5], cls);
}
function cone(s: Sketch, p: V3) {
	const base = [0, 1, 2, 3, 4, 5, 6, 7].map(
		(k): V3 => [
			p[0] + 0.28 * Math.cos((k * Math.PI) / 4),
			p[1] + 0.28 * Math.sin((k * Math.PI) / 4),
			0,
		],
	);
	s.path(base, "fl-cone", true);
	s.path([base[0], p, base[4]], "fl-cone", true);
	s.path([base[2], p, base[6]], "fl-cone", true);
}
/** A camera body whose optical axis is +z of T (OpenCV axes). */
function camera(s: Sketch, T: M4, k: number) {
	const c = (x: number, y: number, z: number) =>
		point(T, [x * k, y * k, z * k]);
	const rim = [
		c(-1, -0.7, 1.4),
		c(1, -0.7, 1.4),
		c(1, 0.7, 1.4),
		c(-1, 0.7, 1.4),
	];
	for (const p of rim) s.path([origin(T), p], "fl-cam");
	s.path(rim, "fl-cam", true);
}

type Draw = (v: number[], view: View) => Scene;
const flat: View = { az: -90, el: 90 };

const draw: Record<Mode, Draw> = {
	point([which, yaw, x], view) {
		const B = mul(move(x, 1), rotZ(yaw));
		const start = mul(move(3, 1), rotZ(30));
		const p = point(start, [2, 1, 1]);
		const pb = point(inv(B), p);
		const s = new Sketch(view, 56, [240, 166], [2.6, 1.3, 0.3]);
		s.grid(-1, 6, -1, 4);
		s.arrow([0, 0, 0], origin(B), "fl-link");
		s.frame(move(0, 0), 1.3, "xyz", which ? "fl-dim" : "fl-on");
		s.frame(B, 1.3, "xyz", which ? "fl-on" : "fl-dim");
		if (which) s.steps(B, pb);
		else s.steps(move(0, 0), p);
		s.dot(p, 6, "fl-mark");
		s.text([0, 0, 0], "A", -13, 14, "fl-name");
		s.text(origin(B), "B", -13, 14, "fl-name");
		s.text(p, "P", 14, -5, "fl-name");
		s.text([x / 2, 0.5, 0], "t", -4, -10, "fl-soft");
		return {
			svg: s.svg,
			readouts: [
				["P in A", vec(p)],
				["P in B", vec(pb)],
				["t, origin of B in A", vec(origin(B))],
			],
			note: "Turning or sliding B changes only the numbers read in B.",
		};
	},

	order([progress], view) {
		const [a, b] = [Math.min(progress, 90), Math.max(progress - 90, 0)];
		const poses = [mul(rotX(b), rotZ(a)), mul(rotZ(b), rotX(a))];
		const svg = poses
			.map((T, i) => {
				const s = new Sketch(view, 62, [125 + 230 * i, 150]);
				s.frame(move(0, 0), 1.45, "xyz", "fl-dim");
				aircraft(s, T, 1.05);
				return (
					s.svg +
					label(
						125 + 230 * i,
						22,
						i ? "x first, then z" : "z first, then x",
						"fl-name",
					)
				);
			})
			.join("");
		const nose = poses.map((T) => vec(direction(T, [1, 0, 0]), 1));
		return {
			svg,
			readouts: [
				["Left nose, z then x", nose[0]],
				["Right nose, x then z", nose[1]],
			],
			note:
				progress <= 90
					? `First turn at ${a}°. The second has not started.`
					: `First turn done. Second turn at ${b}°.`,
		};
	},

	gimbal([yaw, pitch, roll], view) {
		const Y = rotZ(yaw);
		const P = mul(Y, rotY(pitch));
		const R = mul(P, rotX(roll));
		const s = new Sketch(view, 72, [240, 152]);
		s.ring(Y, 1.75, 0, 1, "fl-ring fl-z");
		s.ring(P, 1.45, 0, 2, "fl-ring fl-y");
		s.ring(R, 1.15, 1, 2, "fl-ring fl-x");
		s.arrow([0, 0, -1.6], [0, 0, 1.7], "fl-z", "yaw");
		const y = direction(P, [0, 1.6, 0]);
		s.path([y.map((v) => -v) as V3, y], "fl-y fl-thin");
		s.text(y, "pitch", 0, -8, "fl-y");
		s.arrow(
			direction(P, [-1.3, 0, 0]),
			direction(P, [1.6, 0, 0]),
			"fl-x",
			"roll",
		);
		aircraft(s, R, 0.95);
		const gap = 90 - Math.abs(pitch);
		return {
			svg: s.svg,
			readouts: [
				["Yaw axis to roll axis", `${gap}°`],
				["Yaw − roll", `${num(yaw - roll, 0)}°`],
				["Nose direction", vec(direction(R, [1, 0, 0]))],
			],
			note:
				gap === 0
					? "Locked. Yaw and roll now turn the aircraft about the same line."
					: gap <= 15
						? "Close to lock. Small changes of attitude need large changes of yaw and roll."
						: "Three separate axes, three ways to turn.",
		};
	},

	sides([heading, turn]) {
		const T = mul(move(1, 3), rotZ(heading));
		const D = mul(move(2, 0), rotZ(turn));
		const [right, left] = [mul(T, D), mul(D, T)];
		const s = new Sketch(flat, 37, [150, 262]);
		s.grid(-4, 9, -1, 7);
		const arc = Array.from({ length: 25 }, (_, k) =>
			point(rotZ((turn * k) / 24), [1, 3, 0]),
		);
		if (turn) s.path(arc, "fl-link");
		s.arrow(point(rotZ(turn), [1, 3, 0]), origin(left), "fl-link");
		s.arrow(origin(T), origin(right), "fl-link");
		s.arrow([0, 0, 0], [1.3, 0, 0], "fl-x", "x");
		s.arrow([0, 0, 0], [0, 1.3, 0], "fl-y", "y");
		s.text([0, 0, 0], "map", -18, 16, "fl-soft");
		for (const [pose, cls, name] of [
			[T, "fl-start", "T"],
			[left, "fl-left", "ΔT"],
			[right, "fl-right", "TΔ"],
		] as [M4, string, string][]) {
			const c = (x: number, y: number) => point(pose, [x, y, 0]);
			s.path(
				[c(0.75, 0), c(-0.45, 0.42), c(-0.2, 0), c(-0.45, -0.42)],
				cls,
				true,
			);
			if (name === "T") s.text(origin(T), name, 24, 24, "fl-name");
			else s.text(c(-0.85, 0), name, 0, 5, "fl-name");
		}
		return {
			svg: s.svg,
			readouts: [
				["T, start", vec(origin(T).slice(0, 2))],
				["TΔ, car's own axes", vec(origin(right).slice(0, 2))],
				["ΔT, map axes", vec(origin(left).slice(0, 2))],
			],
			note:
				turn === 0
					? "Without a turn, Δ is a 2 m step along x. TΔ follows the car's x axis, ΔT follows the map's."
					: `Both results face ${heading + turn}°. They stand in different places.`,
		};
	},

	tree([from, to]) {
		const [source, target] = [frames[from], frames[to]];
		const { hops, T } = route(target, source);
		const at: Record<string, [number, number]> = {
			map: [240, 26],
			odom: [240, 80],
			base_link: [240, 134],
			lidar: [120, 190],
			camera_link: [350, 190],
			camera_optical: [350, 246],
		};
		let svg = "";
		for (const [child, { parent }] of Object.entries(tree)) {
			const hop = hops.find(
				(h) =>
					(h.from === child && h.to === parent) ||
					(h.to === child && h.from === parent),
			);
			const [a, b] = [at[parent], at[child]];
			svg += `<path d="M${a[0]},${a[1] + 15}L${b[0]},${b[1] - 15}" class="fl-edge ${hop ? "fl-used" : ""}"/>`;
			if (hop)
				svg += label(
					(a[0] + b[0]) / 2 + (b[0] < a[0] ? -58 : b[0] > a[0] ? 62 : 46),
					(a[1] + b[1]) / 2 + 5,
					hop.inverse ? "↓ inverse" : "↑ stored",
					"fl-soft",
				);
		}
		for (const [name, [x, y]] of Object.entries(at)) {
			const cls = name === source ? "fl-src" : name === target ? "fl-dst" : "";
			svg += `<rect x="${x - 74}" y="${y - 15}" width="148" height="30" rx="6" class="fl-node ${cls}"/>${label(x, y + 5, name)}`;
		}
		const product = hops
			.map((h) => `T[${h.to} ← ${h.from}]`)
			.reverse()
			.join(" · ");
		return {
			svg,
			readouts: [
				[`Origin of ${source} in ${target}`, `${vec(origin(T))} m`],
				[
					"Stored / inverted",
					`${hops.filter((h) => !h.inverse).length} / ${hops.filter((h) => h.inverse).length}`,
				],
			],
			note:
				product || "Same frame at both ends, so the transform is the identity.",
		};
	},

	lidar([stage, ms], view) {
		const c = lidarChain(ms);
		const [C0, C1] = [mapTcar(0), mapTcar(ms)];
		const active = [mul(C0, carTlidar), C0, move(0, 0), C1, mul(C1, carTcam)][
			stage
		];
		const coords = [c.lidar, c.car0, c.map, c.car1, c.cam][stage];
		const s = new Sketch(view, 24, [236, 176], [7.6, 4.8, 0.6]);
		s.grid(0, 16, 0, 10, 2);
		if (stage >= 3) car(s, C0, "fl-ghost");
		car(s, stage >= 3 ? C1 : C0, "fl-car");
		cone(s, c.map);
		s.steps(active, coords);
		s.frame(active, 2, "xyz", "fl-on");
		s.dot(c.map, 4.5, "fl-mark");
		const name = ["lidar", "car, t₀", "map", "car, t₁", "camera"][stage];
		// Image crop: 2 screen units per pixel, centred on column 720, row 540.
		const u = (p: [number, number]) => 240 + 1.9 * (p[0] - 720);
		const w = (p: [number, number]) => 366 + 1.9 * (p[1] - 540);
		const [a, b] = [c.pixel, c.naive];
		const crop = `<rect x="12" y="308" width="456" height="112" rx="4" class="fl-image"/>${label(80, 327, "image crop", "fl-soft")}<circle cx="${u(a).toFixed(1)}" cy="${w(a).toFixed(1)}" r="8" class="fl-hit"/><path d="M${(u(b) - 6).toFixed(1)},${(w(b) - 6).toFixed(1)}l12,12m0,-12l-12,12" class="fl-miss"/>${label(u(a) + 74, w(a) + 5, "both poses", "fl-soft")}${label(u(b) - 66, w(b) + 5, "one pose", "fl-soft")}`;
		return {
			svg: `${s.svg}${label(240, 22, `Axes shown: ${name}`, "fl-name")}${crop}`,
			readouts: [
				[`Point in ${name}`, `${vec(coords)} m`],
				["Pixel, both poses", vec(a, 1)],
				["Pixel, one pose", vec(b, 1)],
				["Horizontal miss", `${num(Math.abs(a[0] - b[0]), 1)} px`],
			],
			note: [
				"The lidar's y axis points forwards on this mount, so 12 m ahead is the second number.",
				"The mount transform turns the axes and moves the origin to the car.",
				"The map is where the cone stands still while the car moves.",
				"The same map point seen from where the car is when the camera fires.",
				"Camera axes: x right, y down, z forward. Divide by z to get the pixel.",
			][stage],
		};
	},

	arm([yaw, shoulder, elbow], view) {
		const a = arm(yaw, shoulder, elbow);
		const inCam = point(inv(a.cam), cube);
		const back = point(a.cam, inCam);
		const s = new Sketch(view, 290, [212, 208], [0.42, 0.06, 0.12]);
		s.grid(-0.2, 1, -0.4, 0.6, 0.2);
		s.path([[0, 0, 0], origin(a.top)], "fl-limb");
		s.path([origin(a.top), origin(a.mid), origin(a.grip)], "fl-limb");
		for (const T of [a.top, a.mid]) s.dot(origin(T), 7, "fl-joint");
		s.path([origin(a.grip), origin(a.cam)], "fl-hull");
		s.box(
			move(cube[0], cube[1], cube[2]),
			[-0.05, -0.05, -0.05],
			[0.05, 0.05, 0.05],
			"fl-cone",
		);
		s.path([origin(a.cam), cube], "fl-link");
		camera(s, a.cam, 0.05);
		s.frame(move(0, 0), 0.18, "xyz");
		s.frame(a.cam, 0.15, "xyz", "fl-on");
		s.text([0, 0, 0], "base", -26, 14, "fl-soft");
		s.text(origin(a.cam), "camera", 26, -20, "fl-soft");
		return {
			svg: s.svg,
			readouts: [
				["Cube in camera", vec(inCam)],
				["Camera in base", vec(origin(a.cam))],
				["Cube in base", vec(back)],
			],
			note:
				inCam[2] <= 0
					? "The cube is behind the camera in this pose. The chain still gives its position."
					: "The camera reading changes with every joint. The product of the chain does not.",
		};
	},

	cameras([ahead, right, up], view) {
		const body: V3 = [ahead, -right, up];
		const list: [string, M4][] = [
			["Body (ROS)", move(0, 0)],
			["OpenCV", bodyTcv],
			["OpenGL", mul(bodyTcv, cvTgl)],
		];
		const svg = list
			.map(([name, T], i) => {
				const x = 78 + 162 * i;
				const s = new Sketch(view, 38, [x, 134], [0.8, 0, 0]);
				s.path([[0, 0, 0], body], "fl-link");
				camera(s, bodyTcv, 0.38);
				s.frame(T, 1.15, "xyz", "fl-on");
				s.dot(body, 5.5, "fl-mark");
				return s.svg + label(x, 20, name, "fl-name");
			})
			.join("");
		return {
			svg,
			readouts: list.map(([name, T]) => [name, vec(point(inv(T), body))]),
			note: "x forward, y left, z up. Then x right, y down, z forward. Then x right, y up, z backward.",
		};
	},
};

export const scene = (mode: Mode, values: number[], view?: View): Scene =>
	draw[mode](values, view ?? specs[mode].view ?? flat);
