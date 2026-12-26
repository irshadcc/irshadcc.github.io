// Procedural set for the four views. One Three.js unit is one metre, z is up.
// The shutter and the front of the gate sit on the planes used in optics.ts.
import * as T from "three";
import { rng } from "../waves/waves";
import { HALF_WIDTH, HEIGHT, POST, WALL } from "./optics";

export const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
const steel = 0x354958;
const amber = 0xffaa24;
const ivory = 0xf3efe3;
const up = v(0, 0, 1);
const cube = new T.BoxGeometry();
const tube = new T.CylinderGeometry(1, 1, 1, 24);
const sphere = new T.SphereGeometry(1, 24, 16);
const rubber = 0x1f2c34;
const paint = new Map<number, T.MeshStandardMaterial>();

function material(col: number) {
	let mat = paint.get(col);
	if (!mat) {
		mat = new T.MeshStandardMaterial({ color: col, roughness: 0.78 });
		paint.set(col, mat);
	}
	return mat;
}
type Finish = number | T.Material;

function piece(
	parent: T.Object3D,
	geo: T.BufferGeometry,
	finish: Finish,
	pos: T.Vector3,
) {
	const lit =
		typeof finish === "number" || finish instanceof T.MeshStandardMaterial;
	const obj = new T.Mesh(
		geo,
		typeof finish === "number" ? material(finish) : finish,
	);
	obj.position.copy(pos);
	obj.castShadow = lit;
	obj.receiveShadow = lit;
	parent.add(obj);
	return obj;
}

export function box(
	parent: T.Object3D,
	finish: Finish,
	pos: T.Vector3,
	x: number,
	y: number,
	z: number,
) {
	const obj = piece(parent, cube, finish, pos);
	obj.scale.set(x, y, z);
	return obj;
}
export function bar(
	parent: T.Object3D,
	finish: Finish,
	p: T.Vector3,
	q: T.Vector3,
	r: number,
) {
	const obj = piece(parent, tube, finish, p.clone().lerp(q, 0.5));
	return placeBar(obj, p, q, r);
}
const axis = v(0, 1, 0);
export function placeBar(obj: T.Mesh, p: T.Vector3, q: T.Vector3, r: number) {
	const dir = q.clone().sub(p);
	obj.visible = dir.lengthSq() > 1e-12;
	if (obj.visible) {
		obj.position.copy(p).lerp(q, 0.5);
		obj.scale.set(r, dir.length(), r);
		obj.quaternion.setFromUnitVectors(axis, dir.normalize());
	}
	return obj;
}
export function ball(
	parent: T.Object3D,
	finish: Finish,
	pos: T.Vector3,
	r: number,
) {
	const obj = piece(parent, sphere, finish, pos);
	obj.scale.setScalar(r);
	return obj;
}

function surface(
	w: number,
	h: number,
	draw: (ctx: CanvasRenderingContext2D) => void,
	grain = 12,
) {
	const canvas = document.createElement("canvas");
	canvas.width = w;
	canvas.height = h;
	const c = canvas.getContext("2d");
	if (!c) throw new Error("Canvas unavailable");
	draw(c);
	const random = rng(31);
	const frame = c.getImageData(0, 0, w, h);
	for (let i = 0; i < frame.data.length; i += 4) {
		const d = (random() - 0.5) * grain;
		for (let channel = 0; channel < 3; channel++) frame.data[i + channel] += d;
	}
	c.putImageData(frame, 0, 0);
	const texture = new T.CanvasTexture(canvas);
	texture.colorSpace = T.SRGBColorSpace;
	texture.anisotropy = 4;
	texture.wrapS = texture.wrapT = T.RepeatWrapping;
	return new T.MeshStandardMaterial({ map: texture, roughness: 0.88 });
}

// The plane faces the scanner. Its texture runs right to left along world y.
function facade(
	group: T.Group,
	mat: T.Material,
	x: number,
	y: number,
	z: number,
	w: number,
	h: number,
) {
	const mesh = piece(group, new T.PlaneGeometry(w, h), mat, v(x, y, z));
	mesh.quaternion.setFromRotationMatrix(
		new T.Matrix4().makeBasis(v(0, -1, 0), up, v(-1, 0, 0)),
	);
	return mesh;
}

function shutter() {
	return surface(
		1024,
		1024,
		(c) => {
			c.fillStyle = "#56768b";
			c.fillRect(0, 0, 1024, 1024);
			for (let i = 0; i < 1024; i += 32) {
				c.fillStyle = "#7998ab";
				c.fillRect(0, i + 3, 1024, 3);
				c.fillStyle = "#344e60";
				c.fillRect(0, i, 1024, 3);
				c.fillStyle = "#466273";
				c.fillRect(0, i + 28, 1024, 4);
			}
			const shade = c.createLinearGradient(0, 0, 1024, 0);
			shade.addColorStop(0, "#16273499");
			shade.addColorStop(0.06, "#16273400");
			shade.addColorStop(0.91, "#16273400");
			shade.addColorStop(1, "#16273499");
			c.fillStyle = shade;
			c.fillRect(0, 0, 1024, 1024);
			c.fillStyle = "#deeced";
			c.textAlign = "center";
			c.font = "bold 154px sans-serif";
			c.fillText("04", 512, 224);
			c.fillRect(437, 250, 150, 8);
			for (const col of [25, 999]) {
				for (let i = 16; i < 1024; i += 64) {
					c.fillStyle = "#2b3b49";
					c.beginPath();
					c.arc(col, i, 4, 0, Math.PI * 2);
					c.fill();
				}
			}
		},
		25,
	);
}

function warehouse(group: T.Group, close: boolean) {
	// The trim stays behind x = 0 (in depth) except for accents outside
	// the surveyed patch. The broad front face is the mathematical wall.
	const cladding = surface(
		512,
		512,
		(c) => {
			c.fillStyle = "#cecac0";
			c.fillRect(0, 0, 512, 512);
			c.fillStyle = "#aaa99f";
			c.fillRect(0, 0, 512, 3);
			c.fillRect(0, 0, 3, 512);
			c.fillStyle = "#e3dfd5";
			c.fillRect(0, 4, 512, 2);
			for (const x of [40, 472])
				for (const y of [36, 476]) {
					c.fillStyle = "#9c998f";
					c.beginPath();
					c.arc(x, y, 4, 0, Math.PI * 2);
					c.fill();
				}
		},
		28,
	);
	cladding.map?.repeat.set(13, 4);
	facade(group, cladding, 0.012, 0, 4, 26, 8);
	box(group, steel, v(4.04, 0, 4), 8, 26, 8);
	facade(group, shutter(), 0, 0, 2.5, 5, 5);
	if (close) return;
	for (const s of [-1, 1]) {
		box(group, steel, v(-0.04, 2.55 * s, 2.5), 0.09, 0.095, 5);
		box(group, steel, v(0, 8 * s, 0.3), 0.018, 10, 0.6);
		for (const y of [4.1, 6.4, 8.7, 11]) {
			box(group, steel, v(-0.025, s * y, 6.57), 0.09, 2.14, 1.22);
			box(group, 0x7695a1, v(-0.08, s * y, 6.58), 0.04, 2.02, 1.06);
			box(group, steel, v(-0.12, s * y, 6.55), 0.06, 0.055, 1.15);
		}
		box(group, steel, v(-0.025, 10.4 * s, 2.5), 0.055, 3.8, 5);
		for (let j = 0; j < 6; j++)
			box(
				group,
				0x8397a3,
				v(-0.07, 10.4 * s, 0.42 + j * 0.82),
				0.04,
				3.62,
				0.78,
			);
	}
	box(group, steel, v(-0.09, 0, 8), 0.25, 26.45, 0.17);
	box(group, 0xbd5831, v(-0.05, 0, 7.72), 0.14, 26, 0.2);
	box(group, steel, v(-0.13, 0, 5.1), 0.3, 5.3, 0.18);
	box(group, ivory, v(-0.24, 0, 5.27), 0.12, 2.2, 0.11);
}

function floor(group: T.Group) {
	const concrete = surface(
		512,
		512,
		(c) => {
			c.fillStyle = "#aaa79f";
			c.fillRect(0, 0, 512, 512);
			c.fillStyle = "#77746d";
			c.fillRect(0, 0, 2, 512);
			c.fillRect(0, 0, 512, 2);
			const random = rng(62);
			for (let i = 0; i < 700; i++) {
				c.fillStyle = `rgba(58,58,52,${random() * 0.15})`;
				c.fillRect(random() * 512, random() * 512, random() * 6, random() * 5);
			}
		},
		38,
	);
	concrete.map?.repeat.set(26, 26);
	const slab = piece(
		group,
		new T.PlaneGeometry(104, 104),
		concrete,
		v(0, 0, 0),
	);
	slab.castShadow = false;
	for (const y of [-2.12, 2.12]) {
		box(group, ivory, v(6, y, 0.003), 42, 0.072, 0.004);
		box(group, 0xc68124, v(6, y + 0.13, 0.003), 42, 0.075, 0.004);
	}
	for (let x = -4; x < 27; x += 2)
		box(group, ivory, v(x, 5.2, 0.003), 1.05, 0.1, 0.004);
}

function tripod(group: T.Group) {
	for (let i = 0; i < 3; i++) {
		const a = 2 * Math.PI * (i / 3 + 0.03);
		const foot = v(0.68 * Math.cos(a), 0.68 * Math.sin(a), 0.024);
		const top = v(0.12 * Math.cos(a), 0.12 * Math.sin(a), 1.36);
		bar(group, rubber, foot, top, 0.035);
		bar(group, amber, foot.clone().lerp(top, 0.25), top, 0.052);
		bar(
			group,
			steel,
			foot.clone().lerp(top, 0.21),
			foot.clone().lerp(top, 0.27),
			0.064,
		);
		bar(group, steel, v(0, 0, 0.61), foot.clone().lerp(top, 0.47), 0.015);
		ball(group, rubber, foot, 0.055);
	}
	bar(group, steel, v(0, 0, 0.6), v(0, 0, 1.33), 0.028);
	for (const [a, b, r, col] of [
		[1.3, 1.4, 0.22, amber],
		[1.4, 1.46, 0.15, steel],
		[1.46, 1.525, 0.21, ivory],
		[1.525, 1.68, 0.196, rubber],
		[1.68, 1.72, 0.21, ivory],
		[1.72, 1.74, 0.17, steel],
	]) {
		bar(group, col, v(0, 0, a), v(0, 0, b), r);
	}
	for (let i = 0; i < 12; i++) {
		const a = (i * Math.PI) / 6;
		ball(
			group,
			0x35a49a,
			v(0.195 * Math.cos(a), 0.195 * Math.sin(a), HEIGHT),
			0.023,
		);
	}
}

function scenery(group: T.Group) {
	// Distant loading yards behind the instrument.
	const rand = rng(7);
	for (let i = -5; i <= 6; i++) {
		const h = 3 + rand() * 7;
		box(
			group,
			i % 2 ? 0xc1b7a4 : 0x8a9da2,
			v(i * 5, 19 + rand() * 7, h / 2),
			4.95,
			6,
			h,
		);
		box(group, steel, v(i * 5, 19 + rand() * 7, h + 0.2), 2, 2, 0.4);
	}
	for (let i = 0; i < 8; i++) {
		const x = rand() * 24 - 12;
		const y = 11 + rand() * 3;
		const h = 2 + rand() * 2;
		bar(group, 0x635749, v(x, y, 0), v(x, y, h), 0.13);
		for (let j = 0; j < 6; j++) {
			const crown = piece(
				group,
				new T.IcosahedronGeometry(1, 1),
				[0x64794b, 0x77885a, 0x475e48][j % 3],
				v(x + rand() * 2 - 1, y + rand() * 2 - 1, h + rand()),
			);
			crown.scale.set(1.18, 1.24, 1.42);
		}
	}
}

function safetyPost(group: T.Group, x: number, y: number) {
	box(group, steel, v(x, y, 0.04), 0.31, 0.31, 0.08);
	bar(group, amber, v(x, y, 0.08), v(x, y, 1.1), 0.12);
	for (const z of [0.54, 0.81])
		bar(group, rubber, v(x, y, z), v(x, y, z + 0.145), 0.121);
	ball(group, amber, v(x, y, 1.1), 0.12);
}

function slidingGate(group: T.Group) {
	const panels = surface(
		512,
		512,
		(c) => {
			c.fillStyle = "#ce5622";
			c.fillRect(0, 0, 512, 512);
			for (let i = 0; i < 512; i += 64) {
				c.fillStyle = "#863612";
				c.fillRect(i, 0, 5, 512);
				c.fillStyle = "#ed753b";
				c.fillRect(i + 6, 0, 6, 512);
			}
			c.fillStyle = "#eb671e";
			c.fillRect(470, 0, 42, 512);
			for (let i = 18; i < 512; i += 60) {
				c.beginPath();
				c.arc(490, i, 4, 0, Math.PI * 2);
				c.fillStyle = "#4d433e";
				c.fill();
			}
		},
		22,
	);
	facade(group, panels, 0, 1.4, 1.6, 2.8, 3.2);
	box(group, 0x994519, v(0.024, 1.4, 1.6), 0.045, 2.8, 3.2);
	box(group, 0x733921, v(0.018, 0.006, 1.6), 0.035, 0.012, 3.2);
}

export function buildYard(close: boolean, scan: boolean, flight: boolean) {
	const yard = new T.Group();
	const wall = new T.Group();
	const gate = new T.Group();
	yard.add(wall);
	wall.position.x = WALL;
	warehouse(wall, close);
	if (close) {
		floor(yard);
		slidingGate(gate);
		yard.add(gate);
	} else {
		floor(yard);
		if (scan) {
			box(yard, 0xee7a23, v(POST + 0.012, 0, 1.5), 0.024, 2 * HALF_WIDTH, 3);
			for (const z of [0.18, 0.34, 2.64, 2.8])
				box(
					yard,
					ivory,
					v(POST + 0.012, 0, z),
					0.025,
					2 * HALF_WIDTH + 0.001,
					0.07,
				);
			box(yard, steel, v(POST + 0.012, 0, 0.045), 0.25, 0.25, 0.09);
		} else {
			tripod(yard);
			scenery(yard);
			for (const y of flight ? [-2.82, 2.82] : [-8.5, 8.5])
				safetyPost(wall, -0.5, y);
			if (flight)
				for (let i = 0; i <= 24; i++)
					box(
						yard,
						ivory,
						v(i, -0.95, 0.005),
						0.038,
						i % 5 === 0 ? 0.48 : 0.22,
						0.006,
					);
		}
	}
	return { yard, wall, gate };
}
