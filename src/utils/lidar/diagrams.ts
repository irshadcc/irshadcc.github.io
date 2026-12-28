// Compact, server-renderable projections also used when WebGL is unavailable.
// Only numeric control values and fixed strings go into the SVG markup.
import { C_LIGHT } from "../waves/waves.ts";
import { WALL, flight, mixedEcho, scanPatch, wallHit } from "./optics.ts";

export type Mode = "flight" | "edge" | "angles" | "scan";
export const fixed = (v: number, n = 2) => v.toFixed(n);

// The labels in the 3D view and the worked examples share the same notation.
export const formula = {
	range: "R = c Δt / 2",
	h: "h = R cos φ",
	z: "z = R sin φ",
	x: "x = h cos θ",
	y: "y = h sin θ",
};

export function workedEquations(mode: Mode, a: number, b: number) {
	if (mode === "flight") {
		const { roundTrip } = flight(a, b);
		return [
			[
				"Range",
				formula.range,
				`≈ ${C_LIGHT / 1e9} m/ns × ${fixed(roundTrip)} ns / 2`,
				`≈ ${fixed(a)} m`,
			],
		];
	}
	if (mode !== "angles") return [];
	const p = wallHit(a, b);
	// Keep enough digits to reproduce each result to the nearest centimetre.
	const project = (
		length: number,
		fn: string,
		angle: number,
		value: number,
	) => [`≈ ${fixed(length, 5)} m × ${fn}(${angle}°)`, `≈ ${fixed(value)} m`];
	return [
		["Horizontal", formula.h, ...project(p.range, "cos", b, p.horizontal)],
		["Up", formula.z, ...project(p.range, "sin", b, p.z)],
		["Forward", formula.x, ...project(p.horizontal, "cos", a, p.x)],
		["Left", formula.y, ...project(p.horizontal, "sin", a, p.y)],
	];
}

export function readouts(mode: Mode, a: number, b: number) {
	switch (mode) {
		case "flight": {
			const f = flight(a, b);
			return [
				[f.phase, `${fixed(f.elapsed)} ns`],
				["Path travelled", `${fixed(f.path)} m`],
				["Round trip", `${fixed(f.roundTrip)} ns`],
			];
		}
		case "edge": {
			const e = mixedEcho(a, b);
			return [
				["Echo delay gap", `${fixed(e.delay)} ns`],
				["Split above", `${fixed(2 * e.sigma, 3)} m`],
				[
					e.peaks.length === 1 ? "One peak" : "Two peaks",
					`${e.peaks.map((p) => fixed(p, 3)).join(" / ")} m`,
				],
			];
		}
		case "angles": {
			const p = wallHit(a, b);
			return [
				["Range", `${fixed(p.range)} m`],
				["Horizontal", `${fixed(p.horizontal)} m`],
				["Sensor (x, y, z) in m", `(12, ${fixed(p.y)}, ${fixed(p.z)})`],
			];
		}
		case "scan": {
			const s = scanPatch(a, b);
			return [
				["Centred gap", `${fixed(s.spacing * 100, 1)} cm`],
				["Post columns", `${s.hits} of ${s.rays.length}`],
				["Post points", String(s.post.length / 3)],
			];
		}
	}
}

const text = (x: number, y: number, s: string) =>
	`<text x="${x}" y="${y}" text-anchor="middle" fill="currentColor">${s}</text>`;
const line = (
	x: number,
	y: number,
	u: number,
	v: number,
	color = "var(--accent)",
) =>
	`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="2" />`;
const dot = (x: number, y: number) =>
	`<circle cx="${x}" cy="${y}" r="4" fill="var(--smp-q)" />`;

export function projection(mode: Mode, a: number, b: number) {
	switch (mode) {
		case "flight": {
			const f = flight(a, b);
			const x = 45 + (300 * a) / 24;
			return (
				line(45, 85, x, 85) +
				line(x, 38, x, 132, "currentColor") +
				dot(45 + (300 * f.x) / 24, 85) +
				text(45, 148, "Sensor") +
				text(x, 148, "Wall") +
				text(200, 22, `${a} m one way`)
			);
		}
		case "edge": {
			const x = 330 - 160 * a;
			const e = mixedEcho(a, b);
			return (
				line(x, 85, x, 25, "var(--smp-q)") +
				line(330, 25, 330, 145) +
				line(18, 75, x, 75) +
				line(18, 95, 330, 95) +
				text(x - 18, 18, "Gate") +
				text(330, 161, "Wall") +
				e.peaks.map((p) => dot(330 - (WALL - p) * 160, 85)).join("")
			);
		}
		case "angles": {
			const p = wallHit(a, b);
			const y = 85 - 10 * p.y;
			const z = 90 - 12 * p.z;
			return (
				text(100, 18, "From above") +
				text(295, 18, "Along the vertical slice") +
				line(20, 85, 170, 85, "var(--muted)") +
				line(170, 85, 170, y) +
				line(20, 85, 170, y, "var(--smp-q)") +
				dot(170, y) +
				line(213, 90, 373, 90, "var(--muted)") +
				line(373, 90, 373, z) +
				line(213, 90, 373, z, "var(--smp-q)") +
				dot(373, z) +
				text(100, 165, `Azimuth ${a}°`) +
				text(295, 165, `Elevation ${b}°`)
			);
		}
		case "scan": {
			const scan = scanPatch(a, b);
			return (
				line(340, 15, 340, 165) +
				line(190, 87, 190, 93, "currentColor") +
				scan.rays
					.map((r) =>
						line(
							12,
							90 - (r.y * 48 * (r.x - 4.4)) / r.x,
							r.hit ? 190 : 340,
							90 - r.y * 48,
							r.hit ? "var(--smp-q)" : "var(--smp-hist)",
						),
					)
					.join("") +
				text(180, 30, "Post at 10 m") +
				text(315, 12, "Wall")
			);
		}
	}
}

// Independent axis units keep horizontal distance (m) separate from signal height.
export function waveform(gap: number, width: number) {
	const e = mixedEcho(gap, width);
	const x = (r: number) => 25 + (r - 10) * 150;
	const y = (amp: number) => 110 - amp * 47;
	const curve = (fn: (r: number) => number, color: string, dash = "") => {
		const d = Array.from(
			{ length: 451 },
			(_, i) => `${i ? "L" : "M"}${25 + i},${fixed(y(fn(10 + i / 150)))}`,
		).join("");
		return `<path d="${d}" stroke="${color}" fill="none" stroke-width="2" stroke-dasharray="${dash}" />`;
	};
	return (
		[10, 10.5, 11, 11.5, 12, 12.5, 13]
			.map(
				(r) =>
					line(x(r), 10, x(r), 110, "var(--faint)") + text(x(r), 130, `${r}`),
			)
			.join("") +
		line(25, 110, 475, 110, "var(--muted)") +
		curve(e.gate, "var(--smp-q)", "6 3") +
		curve(e.wall, "var(--accent)", "2 2") +
		curve(e.total, "currentColor") +
		e.peaks
			.map(
				(r) =>
					`${line(x(r), y(e.total(r)), x(r), 110, "var(--smp-ok)")}<circle cx="${x(r)}" cy="${y(e.total(r))}" r="4" fill="var(--smp-ok)" />`,
			)
			.join("") +
		text(250, 150, "Range inferred from delay (m)")
	);
}
