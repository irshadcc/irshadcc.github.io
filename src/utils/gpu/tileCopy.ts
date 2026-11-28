// Geometry and labels for TileCopyDiagram.astro: a global (M, K) row-major matrix cut into
// (BM, BK) tiles, drawn to scale, one selected tile, and that tile enlarged as it lands in
// shared memory. Pure functions so the build-time render and the click handler share them.

export interface TileCopySpec {
	M: number;
	K: number;
	BM: number;
	BK: number;
	/** Bytes per element (2 for fp16). */
	bytes: number;
}

export interface Rect {
	x: number;
	y: number;
	w: number;
	h: number;
}

export interface TileCopyGeometry {
	width: number;
	height: number;
	/** y of the midline both rectangles are centred on. */
	mid: number;
	tilesM: number;
	tilesK: number;
	/** The whole global matrix. */
	global: Rect;
	/** The shared-memory tile, enlarged. */
	shared: Rect;
	/** Size in px of one tile inside `global`. */
	tileW: number;
	tileH: number;
}

/** Lay out the figure: global matrix on the left (at most 320 × 320 px), shared tile on the right.
 *  `rightMargin` is the space kept right of the shared tile (more when its corners are labelled). */
export function tileCopyGeometry(
	s: TileCopySpec,
	rightMargin = 56,
): TileCopyGeometry {
	if (s.M % s.BM || s.K % s.BK) throw new Error("tile must divide the matrix");
	const width = 680;
	const top = 60;
	const sScale = Math.min(240 / s.BM, 200 / s.BK);
	const sw = s.BK * sScale;
	const sh = s.BM * sScale;
	// Leave at least 210 px between the matrix and the shared tile for the arrow and labels.
	const maxGW = Math.min(320, width - 64 - rightMargin - sw - 210);
	const gScale = Math.min(320 / s.M, maxGW / s.K);
	const gw = s.K * gScale;
	const gh = s.M * gScale;
	// Both rectangles are centred on one horizontal midline.
	const mid = top + Math.max(gh, sh) / 2;
	const global = { x: 64, y: mid - gh / 2, w: gw, h: gh };
	const shared = { x: width - rightMargin - sw, y: mid - sh / 2, w: sw, h: sh };
	return {
		width,
		height: top + Math.max(gh, sh) + 44,
		mid,
		tilesM: s.M / s.BM,
		tilesK: s.K / s.BK,
		global,
		shared,
		tileW: s.BK * gScale,
		tileH: s.BM * gScale,
	};
}

/** Rectangle of tile (bm, bk) inside the global matrix. */
export function tileRect(g: TileCopyGeometry, bm: number, bk: number): Rect {
	return {
		x: g.global.x + bk * g.tileW,
		y: g.global.y + bm * g.tileH,
		w: g.tileW,
		h: g.tileH,
	};
}

/** Text describing tile (bm, bk): rows, columns, TMA box corner (dim 0 first) and byte offset. */
export function tileLabels(s: TileCopySpec, bm: number, bk: number) {
	const r0 = bm * s.BM;
	const c0 = bk * s.BK;
	return {
		name: `CTA (${bm},${bk})`,
		rows: `rows ${r0}–${r0 + s.BM - 1}`,
		cols: `columns ${c0}–${c0 + s.BK - 1}`,
		corner: `(${c0}, ${r0})`,
		offset: (r0 * s.K + c0) * s.bytes,
	};
}

/** Zoom lines from the selected tile's right corners to the shared tile's left corners. */
export function zoomLines(
	g: TileCopyGeometry,
	bm: number,
	bk: number,
): [number, number, number, number][] {
	const t = tileRect(g, bm, bk);
	const s = g.shared;
	return [
		[t.x + t.w, t.y, s.x, s.y],
		[t.x + t.w, t.y + t.h, s.x, s.y + s.h],
	];
}

export type Corner = "tl" | "tr" | "bl" | "br";

/** The four corner elements of tile (bm, bk): position (m, k) in the tile, TMA coordinate
 *  (dimension 0, dimension 1) = gA(m, k) = tAgA(i), and index i = k + BK·m, which is also the
 *  element offset tAsA(i) = sA + i of a row-major shared tile. */
export function cornerLabels(s: TileCopySpec, bm: number, bk: number) {
	const r0 = bm * s.BM;
	const c0 = bk * s.BK;
	const at = (pos: Corner, m: number, k: number) => {
		const i = k + s.BK * m;
		const coord = `(${c0 + k},${r0 + m})`;
		return {
			pos,
			m,
			k,
			i,
			lines: [
				`gA(${m},${k}) = ${coord}`,
				`tAgA(${i}) = ${coord}`,
				`tAsA(${i}) = sA + ${i}`,
			],
		};
	};
	return [
		at("tl", 0, 0),
		at("tr", 0, s.BK - 1),
		at("bl", s.BM - 1, 0),
		at("br", s.BM - 1, s.BK - 1),
	];
}

/** Layout of the `corners` figure: the global matrix, the selected tile enlarged as it sits in
 *  global memory (gA / tAgA labels), and the same tile in shared memory (sA / tAsA labels).
 *  Corner labels go above (top corners) and below (bottom corners) each enlarged tile. */
export interface CornerGeometry {
	width: number;
	height: number;
	global: Rect;
	tileW: number;
	tileH: number;
	tilesM: number;
	tilesK: number;
	/** The selected tile, enlarged, in global memory. */
	gTile: Rect;
	/** The tile in shared memory. */
	sTile: Rect;
}

export function cornerGeometry(s: TileCopySpec): CornerGeometry {
	if (s.M % s.BM || s.K % s.BK) throw new Error("tile must divide the matrix");
	const width = 680;
	const scale = Math.min(240 / s.BM, 120 / s.BK);
	const tw = s.BK * scale;
	const th = s.BM * scale;
	const top = 84; // room for titles and three label lines above the tiles
	const mid = top + th / 2;
	const gScale = Math.min(320 / s.M, 170 / s.K);
	const gw = s.K * gScale;
	const gh = s.M * gScale;
	const global = { x: 64, y: mid - gh / 2, w: gw, h: gh };
	const sTile = { x: width - 20 - tw, y: top, w: tw, h: th };
	// enlarged global tile between the matrix and the shared tile, leaving room for the arrow
	const gx =
		global.x + gw + Math.max(36, (sTile.x - (global.x + gw) - 2 * tw) / 2);
	const gTile = { x: gx, y: top, w: tw, h: th };
	return {
		width,
		height: Math.max(top + th + 70, global.y + gh + 50),
		global,
		tileW: s.BK * gScale,
		tileH: s.BM * gScale,
		tilesM: s.M / s.BM,
		tilesK: s.K / s.BK,
		gTile,
		sTile,
	};
}

/** Selected tile (bm, bk) inside the matrix of a corner figure. */
export function cornerTileRect(
	g: CornerGeometry,
	bm: number,
	bk: number,
): Rect {
	return {
		x: g.global.x + bk * g.tileW,
		y: g.global.y + bm * g.tileH,
		w: g.tileW,
		h: g.tileH,
	};
}

/** Zoom lines from the selected tile's right corners to the enlarged global tile's left corners. */
export function cornerZoom(
	g: CornerGeometry,
	bm: number,
	bk: number,
): [number, number, number, number][] {
	const t = cornerTileRect(g, bm, bk);
	return [
		[t.x + t.w, t.y, g.gTile.x, g.gTile.y],
		[t.x + t.w, t.y + t.h, g.gTile.x, g.gTile.y + g.gTile.h],
	];
}

/** Label lines for each corner, ordered top to bottom as drawn. Global side: gA(m,k), tAgA(i) and
 *  the coordinate; shared side: sA(m,k), tAsA(i) and the element offset i. The value line sits
 *  next to the corner (last line above a top corner, first line below a bottom corner):
 *  index 2 for top corners, 0 for bottom corners. */
export function cornerLines(s: TileCopySpec, bm: number, bk: number) {
	const r0 = bm * s.BM;
	const c0 = bk * s.BK;
	return cornerLabels(s, bm, bk).map((c) => {
		const top = c.pos.startsWith("t");
		const coord = `(${c0 + c.k},${r0 + c.m})`;
		const g = [`gA(${c.m},${c.k})`, `tAgA(${c.i})`];
		const sh = [`sA(${c.m},${c.k})`, `tAsA(${c.i})`];
		return {
			pos: c.pos,
			global: top ? [...g, coord] : [coord, ...g],
			shared: top ? [...sh, `sA + ${c.i}`] : [`sA + ${c.i}`, ...sh],
		};
	});
}
