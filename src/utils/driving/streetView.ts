// A metre-scale street. Project the measurement layer through the same
// camera as the meshes so even hidden paths and interior points stay legible.
import * as T from "three";
import { v } from "../lidar/yard";
import { spec32 } from "./driving";
import {
	type StreetFrame,
	type XYZ,
	available,
	bumper,
	car,
	cell,
	origin,
	person,
	rear,
	start,
	van,
} from "./lidarGeometry";
import { pedestrian, road, setVehicleLength, vehicle } from "./streetModels";

const navy = "#0f2537";
const ice = "#78edff";
const amber = "#ffbe53";
const white = "#fffefa";
const metres = (n: number) => `${n.toFixed(1)} m`;

function annotate(
	g: CanvasRenderingContext2D,
	camera: T.Camera,
	frame: StreetFrame,
	width: number,
	height: number,
) {
	const small = width < 470;
	const project = (a: XYZ): [number, number] => {
		const p = v(...a).project(camera);
		return [((1 + p.x) * width) / 2, ((1 - p.y) * height) / 2];
	};
	g.clearRect(0, 0, width, height);
	g.lineCap = "round";
	const line = (a: XYZ, b: XYZ, colour: string, weight = 1, dashed = false) => {
		g.beginPath();
		g.moveTo(...project(a));
		g.lineTo(...project(b));
		g.strokeStyle = colour;
		g.lineWidth = weight;
		g.setLineDash(dashed ? [4, 5] : []);
		g.stroke();
	};
	const dot = (a: XYZ, r: number, colour: string) => {
		g.beginPath();
		g.arc(...project(a), r, 0, 2 * Math.PI);
		g.fillStyle = colour;
		g.fill();
	};
	const tile = (x: number, y: number, w: number, h: number, colour: string) => {
		g.beginPath();
		g.moveTo(...project([x, y, 0]));
		g.lineTo(...project([x + w, y, 0]));
		g.lineTo(...project([x + w, y + h, 0]));
		g.lineTo(...project([x, y + h, 0]));
		g.fillStyle = colour;
		g.fill();
	};
	const occupied: { x: number; y: number; half: number }[] = [];
	// Offset from the anchor, avoiding the canvas edges and previously placed labels.
	const label = (a: XYZ, text: string, dy: number, colour = white) => {
		const [u, t] = project(a);
		g.font = `600 ${small ? 11 : 13}px system-ui, sans-serif`;
		const half = Math.ceil(g.measureText(text).width / 2) + 8;
		const x = T.MathUtils.clamp(u, half + 5, width - half - 5);
		const y = [0, 27, -27, 54, -54, 81, -81]
			.map((offset) => T.MathUtils.clamp(t + dy + offset, 17, height - 17))
			.find((c) =>
				occupied.every(
					(o) =>
						Math.abs(o.y - c) > 24 || Math.abs(o.x - x) > half + o.half + 3,
				),
			);
		if (y === undefined) return;
		occupied.push({ x, y, half });
		g.beginPath();
		g.moveTo(u, t);
		g.lineTo(x, y);
		g.setLineDash([]);
		g.lineWidth = 2.5;
		g.strokeStyle = navy;
		g.stroke();
		g.lineWidth = 1.25;
		g.strokeStyle = colour;
		g.stroke();
		dot(a, 3.5, navy);
		dot(a, 2.4, colour);
		g.fillStyle = navy;
		g.beginPath();
		g.roundRect(x - half, y - 11, 2 * half, 22, 4);
		g.fill();
		g.textAlign = "center";
		g.textBaseline = "middle";
		g.fillStyle = colour;
		g.fillText(text, x, y + 0.5);
	};
	if (frame.mode === "visibility") {
		const sensor: XYZ = [frame.distance, 0, spec32.height];
		for (const { hit, end } of frame.fan) {
			const at: XYZ = [hit.x, hit.y, hit.z];
			line(sensor, at, "#412c1788", 3.4);
			line(sensor, at, amber, 1.8);
			if (hit.obj !== 1) {
				const behind: XYZ = [end.x, end.y, end.z];
				line(at, behind, "#412c1799", 3, true);
				line(at, behind, white, 1.6, true);
			}
		}
		let count = 0;
		for (const p of frame.actual) {
			if (p.obj === 0) count++;
			const r = p.obj === 1 ? 2.4 : small ? 0.95 : 1.5;
			const at: XYZ = [p.x, p.y, p.z];
			dot(at, r + 0.55, "#112435aa");
			dot(at, r, p.obj === 1 ? amber : ice);
		}
		label([person.x, person.y, 0], `Person · ${frame.seen} hits`, 34, amber);
		label(sensor, `x = ${metres(frame.distance)}`, -42);
		label([car.x, car.y, car.h], `Car · ${count} hits`, -33, ice);
		if (frame.parked)
			label(
				[van.x, van.y - van.w / 2, 0.08],
				`Van · ${frame.blocked} blocked`,
				33,
			);
	} else if (frame.mode === "centre") {
		const { box, points, pillars, target } = frame;
		const edge = (i: number) => origin + i * cell;
		for (let i = 76; i <= 89; i++)
			line([edge(i), -2.4, 0], [edge(i), 2.4, 0], "#d9f0ff59");
		for (let j = 61; j <= 67; j++)
			line([edge(76), edge(j), 0], [edge(89), edge(j), 0], "#d9f0ff59");
		for (const p of pillars)
			tile(edge(p.ix), edge(p.iy), cell, cell, "#0bbcffad");
		tile(edge(target.cell[0]), edge(target.cell[1]), cell, cell, "#ff9b25da");
		const centre: XYZ = [box.x, box.y, box.h / 2];
		const start: XYZ = [rear, box.y, box.h / 2];
		line(start, centre, navy, 4);
		line(start, centre, amber, 2.5);
		line(centre, [box.x, box.y, 0], amber, 2, true);
		dot(centre, 6, navy);
		dot(centre, 4.5, amber);
		for (const p of points) {
			const at: XYZ = [p.x, p.y, p.z];
			dot(at, small ? 2 : 3, navy);
			dot(at, small ? 1.4 : 2.1, ice);
		}
		label(
			[rear, box.y, box.h],
			`Rear · ${metres(rear)}`,
			small ? -38 : -56,
			ice,
		);
		label(centre, `Centre · ${metres(box.x)}`, small ? 46 : 78, amber);
		label(
			[rear + box.l, box.y, 0.6],
			`L = ${metres(box.l)}`,
			small ? -39 : -54,
		);
	} else {
		const { coast, brake, stop } = frame;
		tile(bumper, -0.58, coast, 1.16, "#29c6f6c9");
		tile(bumper + coast, -0.58, brake, 1.16, "#ffac31c9");
		line([person.x, -5.2, 0], [person.x, 1.8, 0], white, 2.5, true);
		line([bumper + stop, -1.1, 0], [bumper + stop, 1.1, 0], amber, 4);
		label([person.x, -1.4, 0], `Line · ${metres(available)}`, 34);
		label([bumper + stop, 1.1, 0], `Stop · ${metres(stop)}`, -40, amber);
		label([bumper + coast / 2, 0, 0], `Delay · ${metres(coast)}`, -40, ice);
	}
}

export function makeStreet(
	canvas: HTMLCanvasElement,
	overlay: HTMLCanvasElement,
	mode: StreetFrame["mode"],
) {
	const context = canvas.getContext("webgl2", { antialias: true });
	const g = overlay.getContext("2d");
	if (!context || !g) return;
	const renderer = new T.WebGLRenderer({ canvas, context, antialias: true });
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = T.PCFShadowMap;
	renderer.shadowMap.autoUpdate = false;
	const scene = new T.Scene();
	scene.background = new T.Color(0xcedde4);
	const sky = new T.HemisphereLight(0xe2f2ff, 0xbeb3a6, 1.85);
	sky.position.set(0, 0, 1);
	const sun = new T.DirectionalLight(0xfff1d8, 2.65);
	sun.position.set(0, -12, 21);
	sun.target.position.set(10, 0, 0);
	sun.castShadow = true;
	Object.assign(sun.shadow.camera, {
		left: -16,
		right: 16,
		top: 16,
		bottom: -16,
		near: 1,
		far: 60,
	});
	sun.shadow.mapSize.set(1024, 1024);
	sun.shadow.bias = -0.00025;
	sun.shadow.normalBias = 0.014;
	scene.add(sky, sun, sun.target, road());
	const close = mode === "centre";
	const ego = close ? null : vehicle("ego");
	const blue = mode === "braking" ? null : vehicle("car");
	const parked = close ? null : vehicle("van");
	if (blue) {
		scene.add(blue);
		blue.position.set(car.x, car.y, 0);
	}
	if (ego && parked) {
		const walker = pedestrian();
		walker.position.set(person.x, person.y, 0);
		parked.position.set(van.x, van.y, 0);
		scene.add(ego, parked, walker);
	}

	const perspective = new T.PerspectiveCamera(33, 1, 0.1, 140);
	perspective.up.set(0, 0, 1);
	const plan = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 80);
	let yaw = 0;
	let tilt = 0;
	let top = false;
	let data: StreetFrame;
	let w = 0;
	let h = 0;
	const reset = (above: boolean) => {
		top = above;
		yaw = close ? 0.58 : 0.32;
		tilt = close ? 0.55 : 0.72;
	};
	reset(false);

	function draw() {
		if (!w || !h || !data || !g) return;
		const right =
			data.mode === "braking"
				? Math.max(person.x + 1.3, bumper + data.stop + 1)
				: close
					? 20
					: 16.6;
		const left = close ? 10.2 : mode === "braking" ? 2.5 : -2.6;
		const mid = (left + right) / 2;
		const focus = v(mid, close ? 0 : -1.95, top ? 0 : 0.75);
		const camera = top ? plan : perspective;
		if (top) {
			plan.right = Math.max(
				(right - left) * 0.56,
				((close ? 3.5 : 5.2) * w) / h,
			);
			plan.left = -plan.right;
			plan.top = (plan.right * h) / w;
			plan.bottom = -plan.top;
			plan.position.set(focus.x, focus.y, 30);
		} else {
			// Fit a box around the road users, including their projected heights.
			const axis = v(
				-Math.sin(yaw) * Math.cos(tilt),
				-Math.cos(yaw) * Math.cos(tilt),
				Math.sin(tilt),
			);
			const horizontal = v(Math.cos(yaw), -Math.sin(yaw), 0);
			const vertical = axis.clone().cross(horizontal);
			const slope = Math.tan(T.MathUtils.degToRad(perspective.fov / 2));
			perspective.aspect = w / h;
			let d = 0;
			const fit = (x: number, y: number, z: number) => {
				const delta = v(x, y, z).sub(focus);
				const half = Math.max(
					Math.abs(delta.dot(horizontal)) / perspective.aspect,
					Math.abs(delta.dot(vertical)),
				);
				d = Math.max(d, delta.dot(axis) + half / (0.9 * slope));
			};
			for (const x of [left, right]) {
				for (const y of [-1.2, 1.2]) {
					fit(x, y, 0);
					fit(x, y, 2);
				}
			}
			if (!close)
				for (const x of [5.3, 13.8]) {
					fit(x, -5.5, 0);
					fit(x, -5.5, 2.3);
				}
			perspective.position.copy(focus).addScaledVector(axis, d);
			perspective.lookAt(focus);
		}
		camera.updateProjectionMatrix();
		renderer.render(scene, camera);
		annotate(g, camera, data, w, h);
	}
	return {
		resize() {
			w = canvas.clientWidth;
			h = canvas.clientHeight;
			const ratio = Math.min(2, window.devicePixelRatio);
			renderer.setPixelRatio(ratio);
			renderer.setSize(w, h, false);
			overlay.width = Math.round(w * ratio);
			overlay.height = Math.round(h * ratio);
			g.setTransform(ratio, 0, 0, ratio, 0, 0);
			draw();
		},
		orbit(dx: number, dy: number) {
			if (top) reset(false);
			yaw = T.MathUtils.clamp(yaw + dx * 0.006, 0, 1.38);
			tilt = T.MathUtils.clamp(tilt + dy * 0.006, 0.24, 1.46);
			draw();
		},
		reset,
		update(frame: StreetFrame, hideBody: boolean) {
			data = frame;
			if (ego)
				ego.position.x = frame.mode === "visibility" ? frame.distance : start;
			if (parked) parked.visible = frame.mode !== "visibility" || frame.parked;
			if (blue && frame.mode === "centre") {
				blue.visible = !hideBody;
				blue.position.x = frame.box.x;
				setVehicleLength(blue, frame.box.l);
			}
			renderer.shadowMap.needsUpdate = true;
			draw();
		},
	};
}
