// Colour maps as stops sampled at equal spacing from matplotlib's maps (viridis, plasma,
// magma, inferno, cividis and the diverging coolwarm at t = 0, 0.1, ..., 1). The chart bakes a
// map into a 256 × 1 texture, so the surface colour is looked up per pixel.

export type ColormapName =
	| "viridis"
	| "plasma"
	| "magma"
	| "inferno"
	| "cividis"
	| "coolwarm";

export const COLORMAPS: Record<ColormapName, string[]> = {
	viridis: [
		"#440154",
		"#482475",
		"#414487",
		"#355f8d",
		"#2a788e",
		"#21918c",
		"#22a884",
		"#44bf70",
		"#7ad151",
		"#bddf26",
		"#fde725",
	],
	plasma: [
		"#0d0887",
		"#41049d",
		"#6a00a8",
		"#8f0da4",
		"#b12a90",
		"#cc4778",
		"#e16462",
		"#f2844b",
		"#fca636",
		"#fcce25",
		"#f0f921",
	],
	magma: [
		"#000004",
		"#140e36",
		"#3b0f70",
		"#641a80",
		"#8c2981",
		"#b73779",
		"#de4968",
		"#f7705c",
		"#fe9f6d",
		"#fecf92",
		"#fcfdbf",
	],
	inferno: [
		"#000004",
		"#160b39",
		"#420a68",
		"#6a176e",
		"#932667",
		"#bc3754",
		"#dd513a",
		"#f37819",
		"#fca50a",
		"#f6d746",
		"#fcffa4",
	],
	cividis: [
		"#00224e",
		"#083370",
		"#35456c",
		"#4f576c",
		"#666970",
		"#7d7c78",
		"#948e77",
		"#aea371",
		"#c8b866",
		"#e5cf52",
		"#fee838",
	],
	coolwarm: [
		"#3b4cc0",
		"#5977e3",
		"#7b9ff9",
		"#9ebeff",
		"#c0d4f5",
		"#dddcdc",
		"#f2cbb7",
		"#f7ac8e",
		"#ee8468",
		"#d65244",
		"#b40426",
	],
};

export function hexToRgb(hex: string): [number, number, number] {
	const h = hex.replace("#", "");
	const full =
		h.length === 3
			? h
					.split("")
					.map((c) => c + c)
					.join("")
			: h;
	const n = Number.parseInt(full, 16);
	return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Colour at t ∈ [0, 1] of a map given as equally spaced stops, as 0–255 RGB. */
export function sampleStops(
	stops: string[],
	t: number,
): [number, number, number] {
	const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
	const i = Math.min(stops.length - 2, Math.floor(x));
	const f = x - i;
	const a = hexToRgb(stops[i]);
	const b = hexToRgb(stops[i + 1]);
	return [
		a[0] + (b[0] - a[0]) * f,
		a[1] + (b[1] - a[1]) * f,
		a[2] + (b[2] - a[2]) * f,
	];
}

/** 256 RGBA texels of a map, for a 256 × 1 texture. */
export function colormapTexels(map: ColormapName | string[]): Uint8Array {
	const stops = Array.isArray(map) ? map : COLORMAPS[map];
	const out = new Uint8Array(256 * 4);
	for (let i = 0; i < 256; i++) {
		const [r, g, b] = sampleStops(stops, i / 255);
		out[i * 4] = Math.round(r);
		out[i * 4 + 1] = Math.round(g);
		out[i * 4 + 2] = Math.round(b);
		out[i * 4 + 3] = 255;
	}
	return out;
}
