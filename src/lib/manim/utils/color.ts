// Colour helpers (after manimlib/utils/color.py). Colours are "#RRGGBB" strings; any CSS
// colour that is not a 6-digit hex is passed through unchanged and blends by switching halfway.

export type Color = string;
export type Rgb = [number, number, number];

export function hexToRgb(hex: Color): Rgb | null {
	const m = /^#?([0-9a-f]{6}|[0-9a-f]{3})$/i.exec(hex.trim());
	if (!m) return null;
	let h = m[1];
	if (h.length === 3)
		h = h
			.split("")
			.map((c) => c + c)
			.join("");
	return [
		Number.parseInt(h.slice(0, 2), 16) / 255,
		Number.parseInt(h.slice(2, 4), 16) / 255,
		Number.parseInt(h.slice(4, 6), 16) / 255,
	];
}

export function rgbToHex(rgb: Rgb): Color {
	const c = (v: number) =>
		Math.round(Math.min(1, Math.max(0, v)) * 255)
			.toString(16)
			.padStart(2, "0");
	return `#${c(rgb[0])}${c(rgb[1])}${c(rgb[2])}`.toUpperCase();
}

export function interpolateColor(a: Color, b: Color, alpha: number): Color {
	if (a === b) return a;
	const ra = hexToRgb(a);
	const rb = hexToRgb(b);
	if (!ra || !rb) return alpha < 0.5 ? a : b;
	return rgbToHex([
		ra[0] + (rb[0] - ra[0]) * alpha,
		ra[1] + (rb[1] - ra[1]) * alpha,
		ra[2] + (rb[2] - ra[2]) * alpha,
	]);
}

/** `n` colours spread evenly along the piecewise-linear path through `colors`. */
export function colorGradient(colors: Color[], n: number): Color[] {
	if (n <= 0) return [];
	if (colors.length === 1 || n === 1) return new Array(n).fill(colors[0]);
	const out: Color[] = [];
	for (let i = 0; i < n; i++) {
		const x = (i / (n - 1)) * (colors.length - 1);
		const k = Math.min(Math.floor(x), colors.length - 2);
		out.push(interpolateColor(colors[k], colors[k + 1], x - k));
	}
	return out;
}

/** CSS rgba() string for a colour at an opacity. */
export function toRgba(color: Color, opacity: number): string {
	const rgb = hexToRgb(color);
	if (!rgb) return color;
	return `rgba(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)}, ${opacity})`;
}

/** Mix a colour towards black by `factor` (0 keeps it, 1 is black). */
export function darken(color: Color, factor = 0.5): Color {
	return interpolateColor(color, "#000000", factor);
}

/** Mix a colour towards white by `factor`. */
export function lighten(color: Color, factor = 0.5): Color {
	return interpolateColor(color, "#FFFFFF", factor);
}
