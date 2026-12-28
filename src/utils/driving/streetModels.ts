// Street furniture and road users for the driving figures. Metres, z up.
// These are display meshes. The scanner uses the simpler boxes in driving.ts.
import * as T from "three";
import { bar, box, v } from "../lidar/yard";
import { rng } from "../waves/waves";

const dark = 0x18212c;
const glass = 0x253d52;
const silver = 0xb9c8d2;
const red = 0xe62b22;
const white = 0xfaf6ea;

// Batch the painted details into one draw call per rigid part.
// Vertex colours allow tyres, glass, trim and paint to share a material.
function painted(parts: T.Group) {
	const indices: number[] = [];
	const positions = [];
	const normals = [];
	const colours = [];
	const position = v(0, 0, 0);
	const normal = v(0, 0, 0);
	for (const part of parts.children) {
		if (!(part instanceof T.Mesh)) continue;
		part.updateMatrix();
		const m = new T.Matrix3().getNormalMatrix(part.matrix);
		const { index, attributes } = part.geometry;
		const { r, g, b } = part.material.color;
		const offset = positions.length / 3;
		for (let i = 0; i < (index ?? attributes.position).count; i++)
			indices.push(offset + (index ? index.getX(i) : i));
		for (let j = 0; j < attributes.position.count; j++) {
			position
				.fromBufferAttribute(attributes.position, j)
				.applyMatrix4(part.matrix);
			normal.fromBufferAttribute(attributes.normal, j).applyNormalMatrix(m);
			positions.push(position.x, position.y, position.z);
			normals.push(normal.x, normal.y, normal.z);
			colours.push(r, g, b);
		}
	}
	const geo = new T.BufferGeometry();
	geo.setIndex(indices);
	geo.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
	geo.setAttribute("normal", new T.Float32BufferAttribute(normals, 3));
	geo.setAttribute("color", new T.Float32BufferAttribute(colours, 3));
	const mesh = new T.Mesh(
		geo,
		new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.57 }),
	);
	mesh.castShadow = mesh.receiveShadow = true;
	return new T.Group().add(mesh);
}

function contact(g: T.Group, length: number, width: number) {
	const mesh = new T.Mesh(
		new T.PlaneGeometry(length, width, 16, 8),
		new T.MeshBasicMaterial({
			transparent: true,
			vertexColors: true,
			depthWrite: false,
		}),
	);
	const uv = mesh.geometry.attributes.uv;
	const colours = [];
	for (let i = 0; i < uv.count; i++) {
		const x = 2 * uv.getX(i) - 1;
		const y = 2 * uv.getY(i) - 1;
		colours.push(0, 0, 0, 0.68 * (1 - x ** 6) * (1 - y ** 4));
	}
	mesh.geometry.setAttribute("color", new T.Float32BufferAttribute(colours, 4));
	mesh.position.z = 0.012;
	g.add(mesh);
}

const sphere = new T.SphereGeometry(1, 12, 8);
function oval(
	g: T.Group,
	colour: number,
	p: T.Vector3,
	x: number,
	y: number,
	z: number,
) {
	const mesh = new T.Mesh(sphere, new T.MeshLambertMaterial({ color: colour }));
	mesh.scale.set(x, y, z);
	mesh.position.copy(p);
	g.add(mesh);
}

// Join successive rounded rectangles. Changing their extents gives the
// bonnet, beltline and roof their different profiles.
type Section = [
	z: number,
	rear: number,
	front: number,
	halfWidth: number,
	corner: number,
];
function shell(g: T.Group, colour: number, ...sections: Section[]) {
	const vertices = [];
	const faces = [];
	const n = 20;
	for (const [i, [z, rear, front, w, r]] of sections.entries()) {
		for (let j = 0; j < n; j++) {
			const q = Math.floor(j / 5);
			const a = ((q + (j % 5) / 4) * Math.PI) / 2;
			const x = q === 0 || q === 3 ? front - r : rear + r;
			vertices.push(
				x + r * Math.cos(a),
				(q < 2 ? w - r : r - w) + r * Math.sin(a),
				z,
			);
			if (!i) {
				if (colour === dark && j > 0 && j < n - 1) faces.push(0, j + 1, j);
				continue;
			}
			const b = i * n + j;
			const c = i * n + ((j + 1) % n);
			faces.push(b - n, c - n, c, b - n, c, b);
			if (i === sections.length - 1 && j > 0 && j < n - 1)
				faces.push(i * n, b, c);
		}
	}
	const geo = new T.BufferGeometry();
	geo.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
	geo.setIndex(faces);
	geo.computeVertexNormals();
	g.add(new T.Mesh(geo, new T.MeshLambertMaterial({ color: colour })));
}

function wheel(g: T.Group, x: number, y: number, r: number) {
	const p = (d: number) => v(x, y - Math.sign(y) * d, r);
	// Wheel arch, tyre, alloy rim, recessed centre and spokes.
	for (const [a, b, f, c] of [
		[0.02, 0.24, 1.13, dark],
		[0.01, 0.22, 1, 0x0d121b],
		[0.007, 0.06, 0.69, silver],
		[0.005, 0.04, 0.58, dark],
		[0, 0.04, 0.24, silver],
	]) {
		const offset = v(0, 0, Math.max(f - 1, 0) * r);
		bar(g, c, p(a).add(offset), p(b).add(offset), r * f);
	}
	for (let i = 0; i < 5; i++) {
		const a = (i * 2 * Math.PI) / 5;
		bar(
			g,
			silver,
			p(0.028),
			p(0.028).add(v(Math.sin(a), 0, Math.cos(a)).multiplyScalar(0.63 * r)),
			r * 0.068,
		);
	}
}

export function vehicle(kind: "ego" | "car" | "van", length?: number): T.Group {
	const g = new T.Group();
	const van = kind === "van";
	const wheels = new T.Group();
	const paint = van ? 0xdcd7c8 : kind === "ego" ? 0xf8fafc : 0x1570d5;
	const l = van ? 2.7 : 2.3;
	const w = van ? 1.05 : 0.95;
	const z = van ? 1.16 : 0.94;
	shell(
		g,
		dark,
		[0.17, -l + 0.2, l - 0.2, w - 0.14, 0.2],
		[0.32, -l + 0.08, l - 0.08, w - 0.07, 0.23],
	);
	shell(
		g,
		paint,
		[0.27, -l + 0.09, l - 0.06, w - 0.08, 0.22],
		[0.43, -l, l, w - 0.05, 0.26],
		[z - 0.16, -l + 0.02, l - 0.07, w - 0.045, 0.24],
		[z, -l + 0.08, l - 0.45, w - 0.08, 0.21],
		[z + 0.04, -l + 0.12, l - 0.57, w - 0.12, 0.19],
	);
	const belt: Section = [
		z,
		van ? -2.61 : -1.93,
		van ? 2.1 : 1.4,
		w - 0.085,
		0.21,
	];
	const roof: Section = van
		? [2.2, -2.54, 1.35, 0.91, 0.19]
		: [1.5, -1.07, 0.53, 0.72, 0.18];
	shell(g, glass, belt, roof);
	if (van) {
		shell(
			g,
			paint,
			[0.97, -2.65, 0.61, 1.01, 0.12],
			[1.95, -2.62, 0.57, 0.97, 0.1],
			[2.22, -2.55, 0.56, 0.93, 0.13],
		);
		box(g, dark, v(-2.66, 0, 1.24), 0.02, 0.024, 1.92);
	}
	const [height, rear, front, half] = roof;
	shell(
		g,
		paint,
		roof,
		[height + 0.065, rear + 0.09, front - 0.08, half - 0.065, 0.2],
		[
			height + (kind === "ego" ? 0.1 : 0.093),
			rear + 0.2,
			front - 0.18,
			half - 0.16,
			0.2,
		],
	);
	for (const s of [-1, 1]) {
		const y = (d: number) => s * (w - d);
		const p = (x: number, d: number, h: number) => v(x, y(d), h);
		wheel(wheels, 0, s * w, van ? 0.4 : 0.34);
		// A and B pillars, window trim, mirrors and door fittings.
		bar(
			g,
			paint,
			p(belt[2] - 0.055, 0.139, z),
			v(front - 0.055, s * (half - 0.055), height),
			0.052,
		);
		bar(
			g,
			van ? paint : dark,
			p(van ? 0.59 : -0.22, 0.096, z),
			v(van ? 0.59 : -0.29, s * half, height),
			0.057,
		);
		if (!van)
			bar(g, paint, p(-1.84, 0.12, z), v(-0.99, s * 0.68, height), 0.092);
		bar(
			g,
			silver,
			p(van ? 0.51 : -1.79, 0.078, z),
			p(belt[2] - 0.21, 0.078, z),
			0.02,
		);
		const mx = belt[2] - 0.43;
		oval(g, dark, p(mx, 0.064, z + 0.065), 0.104, 0.064, 0.065);
		oval(g, paint, p(mx, 0.063, z + 0.09), 0.108, 0.063, 0.048);
		for (const x of van ? [-0.5, 0.93] : [-0.96, 0.05]) {
			box(g, van ? dark : silver, p(x, 0.042, z - 0.14), 0.18, 0.032, 0.041);
		}
		if (van) {
			box(g, dark, p(0.49, 0.063, 1.31), 0.017, 0.017, 1.45);
			box(g, 0xa09d95, p(-1.21, 0.058, 1.38), 2.31, 0.02, 0.038);
			box(g, 0xb3ac9e, v(-0.64, s * 0.55, 2.29), 3.24, 0.05, 0.02);
			box(g, glass, v(-2.644, 0.414 * s, 1.61), 0.025, 0.753, 0.67);
		}
		box(g, dark, p(-0.12, 0.046, 0.358), van ? 2.18 : 1.86, 0.034, 0.072);
		// The headlamps wrap around the rounded nose.
		const head = z - 0.225;
		bar(g, dark, p(l - 0.085, 0.68, head), p(l - 0.104, 0.212, head), 0.078);
		bar(g, white, p(l - 0.057, 0.67, head), p(l - 0.075, 0.193, head), 0.057);
		bar(
			g,
			white,
			p(l - 0.069, 0.235, head),
			p(l - 0.26, 0.065, head + 0.05),
			0.053,
		);
		if (van) {
			box(g, red, p(-l + 0.045, 0.218, 0.917), 0.09, 0.156, 0.676);
		} else {
			bar(
				g,
				red,
				p(-l + 0.062, 0.7, 0.736),
				p(-l + 0.062, 0.195, 0.736),
				0.062,
			);
			bar(g, red, p(-l + 0.061, 0.21, 0.736), p(-l + 0.24, 0.066, 0.76), 0.062);
			const trim = kind === "car" ? 0x24558c : 0xaab2b6;
			for (const x of [-0.208, 0.984])
				bar(g, trim, p(x, 0.049, 0.42), p(x, 0.05, 0.87), 0.012);
		}
	}
	box(g, dark, v(l - 0.041, 0, 0.44), 0.081, 1.22, 0.184);
	box(g, dark, v(-l + 0.041, 0, 0.343), 0.076, 1.33, 0.126);
	box(g, white, v(-l + 0.022, 0, 0.533), 0.044, 0.49, 0.125);
	box(g, silver, v(l - 0.015, 0, 0.452), 0.03, 0.427, 0.09);
	if (kind === "car") box(g, glass, v(-0.265, 0, 1.591), 1.081, 1.046, 0.018);
	if (kind === "ego") {
		for (const [start, end, r, colour] of [
			[1.57, 1.64, 0.24, dark],
			[1.64, 1.72, 0.196, silver],
			[1.72, 1.88, 0.172, dark],
			[1.88, 1.925, 0.196, white],
			[1.925, 1.94, 0.149, dark],
		]) {
			bar(g, colour, v(0, 0, start), v(0, 0, end), r);
		}
	}
	const model = painted(g);
	contact(model, 2 * l + 0.72, 2 * w + 0.58);
	const axle = painted(wheels);
	axle.name = "axle";
	axle.position.x = van ? 1.69 : 1.4;
	const back = axle.clone();
	back.position.x = -axle.position.x;
	model.add(axle, back);
	model.userData.length = 2 * l;
	if (length !== undefined) setVehicleLength(model, length);
	return model;
}

/** Stretch the body and wheelbase together while keeping the tyres round. */
export function setVehicleLength(model: T.Group, length: number) {
	model.scale.x = length / model.userData.length;
	for (const part of model.children) {
		if (part.name === "axle") part.scale.x = 1 / model.scale.x;
	}
}

/** Person at the edge of the parking lane, facing the road (+y). */
export function pedestrian(): T.Group {
	const g = new T.Group();
	const coat = 0xff5916;
	const skin = 0xb6764c;
	const jeans = 0x233356;
	for (const side of [-1, 1]) {
		const x = side * 0.115;
		const foot = v(x, 0.13 * side, 0.09);
		const knee = v(x, 0.09 * side + 0.054, 0.47);
		bar(g, jeans, foot, knee, 0.074);
		bar(g, jeans, knee, v(x, 0, 0.93), 0.089);
		oval(g, white, v(x, foot.y + 0.046, 0.07), 0.087, 0.158, 0.07);
		const shoulder = v(side * 0.186, 0, 1.355);
		const elbow = v(side * 0.265, -0.097 * side, 1.11);
		const hand = v(side * 0.264, -side * 0.158 + 0.072, 0.925);
		oval(g, coat, shoulder, 0.087, 0.092, 0.089);
		bar(g, coat, shoulder, elbow, 0.085);
		oval(g, coat, elbow, 0.084, 0.082, 0.08);
		bar(g, coat, elbow, hand, 0.067);
		oval(g, skin, hand, 0.055, 0.052, 0.076);
	}
	shell(
		g,
		coat,
		[0.862, -0.221, 0.221, 0.163, 0.111],
		[0.99, -0.209, 0.209, 0.155, 0.108],
		[1.355, -0.216, 0.216, 0.151, 0.101],
		[1.45, -0.118, 0.118, 0.093, 0.082],
	);
	oval(g, 0xe2390c, v(0, -0.081, 1.394), 0.187, 0.141, 0.135);
	oval(g, skin, v(0, 0.018, 1.584), 0.113, 0.124, 0.144);
	oval(g, 0x432920, v(0, -0.021, 1.623), 0.126, 0.129, 0.127);
	const person = painted(g);
	contact(person, 0.82, 0.63);
	return person;
}

function asphalt() {
	const canvas = document.createElement("canvas");
	const n = 1024;
	canvas.width = canvas.height = n;
	const c = canvas.getContext("2d");
	if (!c) throw new Error("Canvas unavailable");
	const random = rng(91);
	const frame = c.createImageData(n, n);
	for (let y = 0; y < n; y++) {
		// Faint wheel tracks in each direction of travel.
		const lane = 5.65 - (11.3 * y) / n;
		const rut = Math.abs(Math.abs(lane - (lane > 1.8 ? 3.6 : 0)) - 0.79);
		const tint = 85 - 11 * Math.max(0, 1 - 3 * rut);
		for (let x = 0; x < n; x++) {
			const i = 4 * (y * n + x);
			const value = tint + (random() - 0.5) * 35;
			frame.data[i] = value - 9;
			frame.data[i + 1] = value;
			frame.data[i + 2] = value + 7;
			frame.data[i + 3] = 255;
		}
	}
	c.putImageData(frame, 0, 0);
	const texture = new T.CanvasTexture(canvas);
	texture.colorSpace = T.SRGBColorSpace;
	texture.anisotropy = 4;
	texture.wrapS = T.RepeatWrapping;
	texture.repeat.x = 12;
	return new T.Mesh(
		new T.PlaneGeometry(144, 11.3),
		new T.MeshStandardMaterial({ map: texture, roughness: 0.94 }),
	);
}

export function road(): T.Group {
	const g = new T.Group();
	const random = rng(61);
	// Driving lanes at y = 0 and 3.6 m. Parking lies to the right.
	for (const y of [1.71, 1.89])
		box(g, 0xffc457, v(10, y, 0.004), 144, 0.085, 0.006);
	for (let x = -60; x <= 81; x += 3)
		box(g, white, v(x, -2, 0.004), 1.52, 0.11, 0.007);
	box(g, white, v(10, 5.22, 0.004), 144, 0.097, 0.006);
	for (let x = -16.5; x < 44; x += 7) {
		box(g, white, v(x, -4.79, 0.004), 0.08, 1.38, 0.006);
		box(g, white, v(x, -2.53, 0.004), 0.08, 0.56, 0.006);
		box(g, white, v(x, -2.29, 0.004), 0.92, 0.09, 0.006);
	}
	for (const side of [-1, 1]) {
		box(g, 0x8f918f, v(10, side * 25.65, -0.008), 144, 40, 0.25);
		// A mown verge beyond the paving keeps portrait views on the ground.
		for (let i = 0; i < 17; i++)
			box(
				g,
				i % 2 ? 0x778c5c : 0x819467,
				v(10, side * (12.95 + 2 * i), 0.12),
				144,
				2,
				0.034,
			);
		for (let x = -25; x < 47; x += 2) {
			box(g, 0xddd8ca, v(x, side * 5.77, 0.079), 1.98, 0.25, 0.153);
			for (const y of [6.9, 8.92, 10.94])
				box(g, 0xc8c3b7, v(x, side * y, 0.12), 1.975, 1.99, 0.048);
		}
	}
	for (let x = -13; x < 42; x += 14) {
		box(g, dark, v(x, -5.41, 0.009), 0.72, 0.36, 0.012);
		for (let i = -4; i <= 4; i++)
			box(g, 0x62635d, v(x + i * 0.073, -5.41, 0.019), 0.026, 0.36, 0.008);
	}
	// Keep all street furniture on the far pavement to preserve sight lines.
	const leaves = new T.IcosahedronGeometry(1, 1);
	for (let x = -13; x < 44; x += 7) {
		const y = 7;
		box(g, 0x516337, v(x, y, 0.143), 2.24, 1.56, 0.041);
		bar(g, 0x674b3a, v(x, y, 0.15), v(x, y, 3.3), 0.125);
		for (let j = 0; j < 9; j++) {
			const a = j * 2.4;
			const mesh = new T.Mesh(
				leaves,
				new T.MeshLambertMaterial({
					color: [0x52753e, 0x819850, 0x67864a][j % 3],
				}),
			);
			mesh.scale.set(0.91 + random() * 0.4, 1.1, 1.2);
			mesh.position.set(
				x + Math.sin(a),
				y + Math.cos(a) * 0.69,
				3.25 + random() * 1.5,
			);
			g.add(mesh);
		}
	}
	for (let x = -16; x < 44; x += 8) {
		const h = 6 + random() * 5;
		box(g, random() > 0.5 ? 0xc9b8a0 : 0xdddcd0, v(x, 13, h / 2), 7.98, 6, h);
		box(g, 0xb7ad9f, v(x, 9.85, 3.3), 7.98, 0.34, 0.23);
		for (let j = -1; j <= 1; j++) {
			const a = x + j * 2.51;
			for (let z = 1.65; z < h - 0.7; z += 3.12) {
				box(g, 0x344152, v(a, 9.95, z), 2.19, 0.12, 2.41);
				box(g, 0x5c7888, v(a, 9.872, z), 2.02, 0.065, 2.26);
				box(g, 0x344152, v(a, 9.82, z), 0.064, 0.049, 2.32);
			}
		}
	}
	const scene = painted(g);
	const ground = asphalt();
	ground.position.x = 10;
	ground.receiveShadow = true;
	return scene.add(ground);
}
