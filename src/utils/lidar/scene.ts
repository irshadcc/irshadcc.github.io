// The camera can move independently of the instrument. Re-render only when
// controls, animation or viewport change. All measurements use optics.ts.
import * as T from "three";
import { type Mode, fixed, formula } from "./diagrams";
import {
	HEIGHT,
	POST,
	RAD,
	WALL,
	flight,
	mixedEcho,
	scanPatch,
	wallHit,
} from "./optics";
import { ball, bar, buildYard, placeBar, v } from "./yard";

const mint = 0x67ffaf;
const cyan = 0x65f3ff;
const gold = 0xffd064;

const solid = (color: number) => new T.MeshBasicMaterial({ color });
const transparent = (color: number, opacity: number) =>
	new T.MeshBasicMaterial({
		color,
		opacity,
		transparent: true,
		depthWrite: false,
		side: T.DoubleSide,
	});

function triangle(group: T.Group, mat: T.Material) {
	const geo = new T.BufferGeometry();
	geo.setAttribute(
		"position",
		new T.Float32BufferAttribute(new Float32Array(9), 3),
	);
	const mesh = new T.Mesh(geo, mat);
	mesh.frustumCulled = false;
	group.add(mesh);
	return (a: T.Vector3, b: T.Vector3, c: T.Vector3) => {
		geo.attributes.position.setXYZ(0, a.x, a.y, a.z);
		geo.attributes.position.setXYZ(1, b.x, b.y, b.z);
		geo.attributes.position.setXYZ(2, c.x, c.y, c.z);
		geo.attributes.position.needsUpdate = true;
	};
}

function points(group: T.Group, color: number, size: number) {
	const geo = new T.BufferGeometry();
	const attr = new T.BufferAttribute(new Float32Array(49 * 13 * 3), 3);
	geo.setAttribute("position", attr);
	const obj = new T.Points(
		geo,
		new T.PointsMaterial({ color, size, sizeAttenuation: false }),
	);
	obj.frustumCulled = false;
	obj.position.x = -0.008;
	group.add(obj);
	return (coords: number[]) => {
		attr.set(coords);
		attr.needsUpdate = true;
		geo.setDrawRange(0, coords.length / 3);
	};
}

type Tag = (p: T.Vector3, text: string, dx?: number, dy?: number) => void;
type Update = (a: number, b: number, tag: Tag, cloud: boolean) => void;
const origin = v(0, 0, HEIGHT);
const flat = v(WALL, 0, HEIGHT);

function timeOfFlight(group: T.Group, equations: boolean): Update {
	const core = solid(cyan);
	const aura = transparent(cyan, 0.32);
	const rail = bar(group, aura, origin, flat, 0.049);
	const beam = bar(group, core, origin, flat, 0.028);
	const dot = ball(group, solid(0xffffff), origin, 0.112);
	const glow = ball(group, aura, origin, 0.21);
	const hit = ball(group, solid(gold), flat, 0.105);
	return (r, t, tag) => {
		const f = flight(r, t);
		const end = v(r, 0, HEIGHT);
		const point = v(f.x, 0, HEIGHT);
		const scale = Math.max(0.72, r / WALL);
		placeBar(rail, origin, end, 0.047 * scale);
		placeBar(beam, origin, end, 0.027 * scale);
		core.color.setHex(t > 50 ? gold : cyan);
		aura.color.copy(core.color);
		hit.position.copy(end);
		dot.position.copy(point);
		glow.position.copy(point);
		dot.scale.setScalar(0.115 * scale);
		glow.scale.setScalar(0.24 * scale);
		tag(origin, "LiDAR", 0, -36);
		tag(end, equations ? `${formula.range} = ${r} m` : `Wall · ${r} m`, 0, 28);
		tag(point, `${fixed(f.elapsed)} ns`, 0, -30);
	};
}

function edge(group: T.Group): Update {
	const rays: {
		start: T.Vector3;
		end: T.Vector3;
		line: T.Mesh;
		halo: T.Mesh;
		mark: T.Mesh;
	}[] = [];
	const gates = solid(gold);
	const walls = solid(cyan);
	const gateHalo = transparent(gold, 0.17);
	const wallHalo = transparent(cyan, 0.17);
	for (let i = -4; i <= 4; i++) {
		if (!i) continue;
		const y = (i - Math.sign(i) * 0.5) * 0.023;
		const start = v(9.5, y, HEIGHT);
		const end = v(WALL, y, HEIGHT);
		const material = i > 0 ? gates : walls;
		const line = bar(group, material, start, end, 0.003);
		const halo = bar(group, i > 0 ? gateHalo : wallHalo, start, end, 0.013);
		const mark = ball(group, material, end, 0.009);
		rays.push({ start, end, line, halo, mark });
	}
	const markers = [0, 1].map(() => ball(group, solid(mint), flat, 0.024));
	return (gap, width, tag) => {
		const e = mixedEcho(gap, width);
		const k = Math.max(1, gap);
		for (const { start, end, line, halo, mark } of rays) {
			end.x = WALL - (start.y > 0 ? gap : 0) - 0.002;
			placeBar(line, start, end, 0.003 * k);
			placeBar(halo, start, end, 0.013 * k);
			mark.position.copy(end);
		}
		markers.forEach((mark, i) => {
			mark.visible = i < e.peaks.length;
			if (mark.visible) {
				mark.position.set(e.peaks[i], 0, HEIGHT);
				mark.scale.setScalar(0.024 * k);
			}
		});
		tag(v(WALL - gap, 0.07, HEIGHT), `Gate · ${fixed(WALL - gap)} m`, -15, -57);
		tag(v(WALL, -0.08, HEIGHT), "Wall · 12 m", 10, -52);
		tag(
			v(WALL - gap / 2, 0, HEIGHT),
			e.peaks.length === 1 ? `Peak · ${fixed(e.peaks[0])} m` : "Two peaks",
			0,
			45,
		);
	};
}

function triangles(group: T.Group, equations: boolean): Update {
	const floor = triangle(group, transparent(0x2875bf, 0.34));
	const slice = triangle(group, transparent(0x11bcbd, 0.28));
	const beam = bar(group, solid(cyan), origin, flat, 0.045);
	const base = bar(group, solid(gold), origin, flat, 0.034);
	const side = bar(group, solid(gold), origin, flat, 0.034);
	const rise = bar(group, solid(mint), origin, flat, 0.04);
	const hit = ball(group, solid(0xffffff), flat, 0.122);
	const edge = v(WALL - 0.02, 0, HEIGHT);
	bar(group, solid(gold), origin, edge, 0.035);
	const arc = (color: number) => {
		const geo = new T.BufferGeometry();
		const attr = new T.BufferAttribute(new Float32Array(33 * 3), 3);
		geo.setAttribute("position", attr);
		const line = new T.Line(geo, new T.LineBasicMaterial({ color }));
		line.frustumCulled = false;
		group.add(line);
		return (fn: (u: number) => T.Vector3) => {
			for (let j = 0; j <= 32; j++) attr.setXYZ(j, ...fn(j / 32).toArray());
			attr.needsUpdate = true;
		};
	};
	const yaw = arc(gold);
	const pitch = arc(cyan);
	return (a, b, tag) => {
		const p = wallHit(a, b);
		const q = v(WALL - 0.02, p.y, HEIGHT);
		const end = v(WALL - 0.02, p.y, HEIGHT + p.z);
		floor(origin, edge, q);
		slice(origin, q, end);
		placeBar(beam, origin, end, 0.044);
		placeBar(base, origin, q, 0.032);
		placeBar(side, edge, q, 0.032);
		placeBar(rise, q, end, 0.036);
		hit.position.copy(end);
		yaw((u) =>
			origin
				.clone()
				.addScaledVector(v(Math.cos(a * RAD * u), Math.sin(a * RAD * u), 0), 4),
		);
		pitch((u) =>
			origin
				.clone()
				.addScaledVector(
					v(
						Math.cos(a * RAD) * Math.cos(b * RAD * u),
						Math.sin(a * RAD) * Math.cos(b * RAD * u),
						Math.sin(b * RAD * u),
					),
					6,
				),
		);
		tag(
			origin.clone().lerp(edge, 0.58),
			equations ? formula.x : "x · 12 m",
			0,
			22,
		);
		tag(origin.clone().lerp(end, 0.44), `R · ${fixed(p.range)} m`, 0, -25);
		if (a !== 0)
			tag(
				edge.clone().lerp(q, 0.5),
				equations ? formula.y : `y · ${fixed(p.y)} m`,
				equations ? 30 : 10,
				equations ? -6 : 22,
			);
		if (b !== 0)
			tag(end, equations ? formula.z : `z · ${fixed(p.z)} m`, 0, -22);
		if (equations && a !== 0 && b !== 0)
			tag(origin.clone().lerp(q, 0.65), formula.h, 0, 5);
	};
}

function sampling(group: T.Group): Update {
	const walls = points(group, 0x70e4ff, 4);
	const post = points(group, 0xffb344, 6);
	const incoming = transparent(cyan, 0.42);
	const intercepted = solid(gold);
	const rays = Array.from({ length: 49 }, () =>
		bar(group, incoming, origin, flat, 0.004),
	);
	return (step, phase, tag, cloud) => {
		const s = scanPatch(step, phase);
		walls(s.wall);
		post(s.post);
		rays.forEach((line, i) => {
			const r = s.rays[i];
			line.visible = !!r && !cloud;
			if (!line.visible) return;
			const end = v(r.x, r.y, HEIGHT);
			line.material = r.hit ? intercepted : incoming;
			placeBar(
				line,
				origin.clone().lerp(end, 7.8 / r.x),
				end,
				r.hit ? 0.009 : 0.004,
			);
		});
		if (!cloud) {
			tag(v(POST, 0, HEIGHT), "Post · 10 m", 0, 48);
			tag(v(WALL, 0, HEIGHT), "Wall · 12 m", 0, -45);
		}
	};
}

const views = {
	flight: { yaw: 32, pitch: 16, draw: timeOfFlight },
	edge: { yaw: 40, pitch: 23, draw: edge },
	angles: { yaw: 24, pitch: 32, draw: triangles },
	scan: { yaw: 46, pitch: 22, draw: sampling },
};

export function createView(
	canvas: HTMLCanvasElement,
	labels: HTMLElement,
	mode: Mode,
	equations = false,
) {
	const context = canvas.getContext("webgl2", {
		antialias: true,
		alpha: false,
	});
	if (!context) return;
	const renderer = new T.WebGLRenderer({ canvas, context, antialias: true });
	renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = T.PCFShadowMap;
	renderer.shadowMap.autoUpdate = false;
	renderer.shadowMap.needsUpdate = true;
	const scene = new T.Scene();
	const sky = new T.Color(0xc8e1ef);
	const cloudBackground = new T.Color(0x102433);
	scene.fog = new T.FogExp2(
		sky,
		mode === "flight" || mode === "angles" ? 0.016 : 0,
	);
	const perspective = new T.PerspectiveCamera(33, 1, 0.03, 180);
	perspective.up.set(0, 0, 1);
	const plan = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 40);
	let camera: T.Camera = perspective;
	const hemi = new T.HemisphereLight(0xdceeff, 0xc6b6a6, 1.85);
	hemi.position.set(0, 0, 1);
	const sun = new T.DirectionalLight(0xffeed5, 2.7);
	sun.position.set(-9, -9, 16);
	sun.target.position.set(7, 0, 0);
	sun.castShadow = true;
	const radius = mode === "edge" ? 3 : mode === "scan" ? 6 : 18;
	if (radius < 10) sun.target.position.x = 11;
	Object.assign(sun.shadow.camera, {
		left: -radius,
		right: radius,
		top: radius,
		bottom: -radius,
		near: 0.5,
		far: 65,
	});
	sun.shadow.mapSize.set(1024, 1024);
	sun.shadow.normalBias = 0.012;
	sun.shadow.bias = -0.00035;
	scene.add(hemi, sun, sun.target);
	const { yard, wall, gate } = buildYard(
		mode === "edge",
		mode === "scan",
		mode === "flight",
	);
	const guide = new T.Group();
	scene.add(yard, guide);
	const preset = views[mode];
	const draw = preset.draw(guide, equations);
	const focus = v(0, 0, 0);
	let yaw = preset.yaw;
	let pitch = preset.pitch;
	let a = 0;
	let b = 0;
	let cloud = false;
	let w = 0;
	let h = 0;
	const tags: HTMLSpanElement[] = [];
	const occupied: { x: number; y: number; half: number }[] = [];
	const tag: Tag = (p, text, dx = 0, dy = 0) => {
		const pt = p.clone().project(camera);
		if (Math.abs(pt.x) > 1.05 || Math.abs(pt.y) > 1.05 || pt.z > 1) return;
		const i = occupied.length;
		if (!tags[i]) {
			tags[i] = document.createElement("span");
			labels.append(tags[i]);
		}
		const el = tags[i];
		el.hidden = false;
		el.textContent = text;
		const half = el.offsetWidth / 2;
		const x = T.MathUtils.clamp(
			((1 + pt.x) * w) / 2 + dx,
			half + 5,
			w - half - 5,
		);
		const raw = ((1 - pt.y) * h) / 2 + dy;
		const y = [0, 26, -26, 52, -52, 78, -78]
			.map((d) => T.MathUtils.clamp(raw + d, 16, h - 16))
			.find((y) =>
				occupied.every(
					(o) =>
						Math.abs(y - o.y) > 23 || Math.abs(x - o.x) > half + o.half + 3,
				),
			);
		if (y === undefined) {
			el.hidden = true;
			return;
		}
		el.style.left = `${x}px`;
		el.style.top = `${y}px`;
		occupied.push({ x, y, half });
	};
	function render() {
		if (!w || !h) return;
		const top = pitch > 85;
		let span: number;
		switch (mode) {
			case "flight":
				span = Math.max(8, a * (top ? 1.35 : 1.25));
				focus.set(a * (top ? 0.5 : 0.44), 0, 1.36);
				break;
			case "angles":
				span = top
					? Math.max(17, ((Math.abs(wallHit(a, b).y) + 3.4) * w) / h)
					: 20;
				focus.set(6.5, top ? wallHit(a, b).y / 2 : 0, 2.4);
				break;
			case "edge":
				span = Math.max(1.18, 1.2 * a + 0.78);
				focus.set(WALL - a / 2 - 0.09, 0, HEIGHT);
				break;
			case "scan":
				span = top
					? Math.max(4.4, (3.1 * w) / h)
					: Math.max(5.1, (3.85 * w) / h);
				focus.set(10.9, 0, HEIGHT);
				break;
		}
		if (top) {
			// A true plan view keeps rays at different heights aligned.
			camera = plan;
			plan.right = span / 2;
			plan.left = -plan.right;
			plan.top = (span * h) / (2 * w);
			plan.bottom = -plan.top;
			plan.position.set(focus.x, focus.y, 15);
			plan.updateProjectionMatrix();
		} else {
			camera = perspective;
			const phi = pitch * RAD;
			const theta = yaw * RAD;
			const outward = v(
				-Math.sin(theta) * Math.cos(phi),
				-Math.cos(theta) * Math.cos(phi),
				Math.sin(phi),
			);
			const right = v(Math.cos(theta), -Math.sin(theta), 0);
			const up = outward.clone().cross(right);
			const slope = Math.tan((perspective.fov * RAD) / 2);
			let distance = span / (2 * perspective.aspect * slope);
			// Back up if the user turns a triangle or the tripod out of frame.
			const fit = (p: T.Vector3) => {
				const d = p.clone().sub(focus);
				const offset = Math.max(
					Math.abs(d.dot(right)) / perspective.aspect,
					Math.abs(d.dot(up)),
				);
				distance = Math.max(distance, d.dot(outward) + offset / (0.88 * slope));
			};
			if (mode === "angles" || mode === "flight") {
				fit(v(0, 0, 0));
				fit(origin);
				if (mode === "angles") {
					const hit = wallHit(a, b);
					fit(flat);
					fit(v(WALL, hit.y, HEIGHT));
					fit(v(WALL, hit.y, HEIGHT + hit.z));
				} else fit(v(a, 0, HEIGHT));
			} else if (mode === "scan") {
				for (const x of [POST, WALL])
					for (const y of [-1.27, 1.27])
						for (const z of [-1.27, 1.27]) fit(v(x, y, z + HEIGHT));
			}
			camera.position.copy(focus).addScaledVector(outward, distance);
			camera.lookAt(focus);
		}
		camera.updateMatrixWorld();
		occupied.length = 0;
		draw(a, b, tag, cloud);
		for (let i = occupied.length; i < tags.length; i++) tags[i].hidden = true;
		renderer.render(scene, camera);
	}
	return {
		update(first: number, second: number, onlyPoints: boolean) {
			if (
				((mode === "flight" || mode === "edge") && first !== a) ||
				cloud !== onlyPoints
			)
				renderer.shadowMap.needsUpdate = true;
			a = first;
			b = second;
			cloud = onlyPoints;
			wall.position.x = mode === "flight" ? a : WALL;
			gate.position.x = WALL - a;
			yard.visible = !cloud;
			scene.background = cloud ? cloudBackground : sky;
			render();
		},
		reset(above: boolean) {
			yaw = above ? 0 : preset.yaw;
			pitch = above ? 89.95 : preset.pitch;
			render();
		},
		orbit(dx: number, dy: number) {
			yaw = T.MathUtils.clamp(yaw + dx * 0.35, 2, 77);
			pitch = T.MathUtils.clamp(pitch + dy * 0.3, 5, 83);
			render();
		},
		resize() {
			const { clientWidth, clientHeight } = labels;
			if (!clientWidth || !clientHeight) return;
			w = clientWidth;
			h = clientHeight;
			perspective.aspect = w / h;
			perspective.updateProjectionMatrix();
			renderer.setSize(w, h, false);
			render();
		},
	};
}
