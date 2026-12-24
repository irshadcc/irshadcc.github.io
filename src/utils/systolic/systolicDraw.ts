// SVG strings for the systolic-array figures. Used at build time for the first paint and in the
// browser for every later step, so both always agree.
import {
	type Compressor,
	type PeInput,
	type PeRegs,
	type Simulation,
	type Stage,
	WIDTH,
} from "./systolic";

const txt = (x: number, y: number, s: string | number, cls: string) =>
	`<text x="${x}" y="${y}" class="${cls}">${s}</text>`;
const minus = (v: number) => (v < 0 ? `−${-v}` : `${v}`);
const paren = (v: number) => (v < 0 ? `(${minus(v)})` : `${v}`);

const dot = (x: number, y: number) =>
	`<circle cx="${x}" cy="${y}" r="3" fill="var(--text)"/>`;

const PITCH = 100;
const BOX = 82;
const HOP = 27;

/** The array, the operands queued at its edges and the result matrix at one step. */
export function drawArray(sim: Simulation, step: number): string {
	const f = sim.frames[step];
	const n = sim.n;
	const ws = sim.flow === "ws";
	const rows = sim.result.length;
	const maxLeft = Math.max(
		...sim.frames.flatMap((x) => x.left.map((c) => c.wait)),
	);
	const maxTop = Math.max(
		1,
		...sim.frames.flatMap((x) => x.top.map((c) => c.wait)),
	);
	const x0 = maxLeft * HOP + 34;
	const y0 = maxTop * HOP + 30;
	const side = n * PITCH - (PITCH - BOX);
	const outX = x0 + side + 42;
	const width = outX + n * 36 + 10;
	const height = y0 + side + 30;
	const p: string[] = [
		`<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Systolic array at step ${step + 1}">`,
		'<defs><marker id="sys-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--muted)"/></marker></defs>',
	];
	for (let i = 0; i < n; i++)
		for (let j = 0; j < n; j++) {
			const x = x0 + j * PITCH;
			const y = y0 + i * PITCH;
			const c = f.cells[i][j];
			const on = c.wave >= 0;
			const m = BOX / 2;
			const gap = PITCH - BOX;
			p.push(
				`<path class="wire" marker-end="url(#sys-arrow)" d="M${x - gap + 1} ${y + m}H${x - 1}"/>`,
				`<path class="wire" marker-end="url(#sys-arrow)" d="M${x + m} ${y - gap + 1}V${y - 1}"/>`,
			);
			if (ws && i === n - 1)
				p.push(
					`<path class="wire" marker-end="url(#sys-arrow)" d="M${x + m} ${y + BOX + 1}v${gap - 2}"/>`,
				);
			p.push(
				`<g data-cell="${i},${j}"><rect class="pe-box ${on ? `on wv${c.wave % 5}` : ""}" x="${x}" y="${y}" width="${BOX}" height="${BOX}" rx="7"/>`,
			);
			if (ws) {
				const w = f.weights[i][j];
				p.push(
					txt(x + m, y + 15, w === null ? "w = ·" : `w = ${minus(w)}`, "eq"),
				);
			}
			if (on) {
				const eq = `${minus(c.before)} + ${paren(c.a)}·${paren(c.b)}`;
				p.push(
					txt(x + m, y + (ws ? 36 : 28), eq, "eq"),
					txt(x + m, y + (ws ? 58 : 52), minus(c.after), "num"),
				);
			} else if (!ws && f.out[i][j] !== null)
				p.push(txt(x + m, y + 52, minus(c.after), "num"));
			p.push("</g>");
		}
	const chip = (x: number, y: number, v: number, wave: number) =>
		`<g class="${wave >= 0 ? `wv${wave % 5}` : ""}"><rect class="chip" x="${x - 11.5}" y="${y - 10}" width="23" height="20" rx="5"/>${txt(x, y + 0.5, minus(v), "num")}</g>`;
	for (const c of f.left)
		p.push(
			chip(
				x0 - 16 - c.wait * HOP + 8,
				y0 + c.lane * PITCH + BOX / 2,
				c.value,
				c.wave,
			),
		);
	for (const c of f.top)
		p.push(
			chip(
				x0 + c.lane * PITCH + BOX / 2,
				y0 - 16 - c.wait * HOP + 8,
				c.value,
				c.wave,
			),
		);
	p.push(txt(6, 14, ws ? "inputs A →" : "A → (rows), B ↓ (columns)", "lab"));
	if (ws && f.phase === "load")
		p.push(txt(x0 + side + 8, 14, "weights W ↓", "lab"));
	const oy = y0 + side / 2 - (rows * 30) / 2;
	p.push(txt(outX + (n * 36) / 2, oy - 10, "Y", "lab mid"));
	f.out.forEach((r, i) =>
		r.forEach((v, j) => {
			const x = outX + j * 36 + 18;
			const y = oy + i * 30 + 14;
			p.push(
				v === null
					? `<rect class="chip empty" x="${x - 16}" y="${y - 12}" width="32" height="24" rx="5"/>`
					: `<g class="${ws ? `wv${i % 5}` : ""}"><rect class="chip" x="${x - 16}" y="${y - 12}" width="32" height="24" rx="5"/>${txt(x, y + 0.5, minus(v), "num")}</g>`,
			);
		}),
	);
	p.push("</svg>");
	return p.join("");
}

/** What happened in a step, in words. */
export function describeStep(sim: Simulation, step: number): string {
	const f = sim.frames[step];
	const ws = sim.flow === "ws";
	if (f.phase === "load") {
		const row = sim.n - 1 - f.cycle;
		return `<b>Load cycle ${f.cycle}:</b> row ${row} of W enters at the top; rows already inside shift down one PE.${row === 0 ? " Every PE now holds its weight." : ""}`;
	}
	const active = f.cells.flat().filter((c) => c.wave >= 0);
	const waves = [...new Set(active.map((c) => c.wave))].sort((a, b) => a - b);
	const what = ws ? "input vector" : "inner index k =";
	const done: string[] = [];
	const prev = sim.frames[step - 1]?.out;
	f.out.forEach((r, i) =>
		r.forEach((v, j) => {
			if (v !== null && (prev?.[i][j] ?? null) === null)
				done.push(`Y[${i}][${j}] = ${minus(v)}`);
		}),
	);
	return `<b>Compute cycle ${f.cycle}:</b> ${active.length} of ${f.cells.flat().length} PEs work, on ${what}${waves.length > 1 && ws ? "s" : ""} ${waves.join(", ")}.${done.length ? ` Finished: ${done.join(", ")}.` : ""}`;
}

/** The PE circuit with the values on its wires in one cycle. */
export function drawPe(r: PeRegs, x: PeInput, next: PeRegs): string {
	const w = x.sel ? r.w1 : r.w0;
	const prod = x.a * w;
	const L = (d: string, hot = true) =>
		`<path class="wire ${hot ? "hot" : ""}" d="${d}"/>`;
	const reg = (
		px: number,
		py: number,
		wd: number,
		name: string,
		v: number,
		hot = false,
	) =>
		`<rect class="part reg ${hot ? "hot" : ""}" x="${px}" y="${py}" width="${wd}" height="38" rx="3"/><path d="M${px + 5} ${py + 38}l5 -7l5 7" class="wire"/>${txt(px + wd / 2, py + 14, name, "lab mid")}${txt(px + wd / 2, py + 27, minus(v), "num")}`;
	const s = x.sel;
	const p = [
		'<svg viewBox="0 0 640 372" width="640" height="372" role="img" aria-label="Datapath of one processing element">',
		'<rect x="78" y="42" width="444" height="286" rx="12" fill="none" stroke="var(--faint)" stroke-width="1.5"/>',
		// w path
		L("M170 18V66H130V82", x.ld === 1 && s === 1),
		L("M170 66H210V82", x.ld === 1 && s === 0),
		reg(98, 82, 64, "w0", r.w0, x.ld === 1 && s === 1),
		reg(178, 82, 64, "w1", r.w1, x.ld === 1 && s === 0),
		L("M130 120V146", s === 0),
		L("M210 120V146", s === 1),
		'<path class="part" d="M112 146H228L212 168H128Z"/>',
		txt(170, 158, "mux", "lab mid"),
		L("M170 168V200"),
		txt(178, 187, `w = ${minus(w)}`, "val"),
		// weight out register (idle bank)
		L("M242 101H262", s === 0),
		L("M130 134H262V101", s === 1),
		L("M262 101H284"),
		reg(284, 82, 60, "w_out", r.w),
		L("M344 101H360V350", false),
		// a path
		L("M18 220H150"),
		L("M96 220V286H420", true),
		reg(420, 267, 64, "a_out", r.a, true),
		L("M484 286H632", false),
		'<circle class="part" cx="170" cy="220" r="20"/>',
		txt(170, 220.5, "×", "num"),
		L("M190 220H420"),
		txt(276, 212, `a·w = ${minus(prod)}`, "val mid"),
		// p path
		L("M440 18V200"),
		'<circle class="part" cx="440" cy="220" r="20"/>',
		txt(440, 220.5, "+", "num"),
		L("M460 220H502V108"),
		`<g transform="translate(-6 0)">${reg(476, 70, 64, "p_out", r.p, true)}</g>`,
		L("M534 89H556V350", false),
		// input labels
		txt(170, 12, `w_in = ${minus(x.w)}`, "val mid"),
		txt(440, 12, `p_in = ${minus(x.p)}`, "val mid"),
		txt(4, 210, `a_in = ${minus(x.a)}`, "val"),
		txt(466, 238, `${minus(next.p)}`, "val"),
		txt(360, 364, "w_out ↓", "lab mid"),
		txt(556, 364, "p_out ↓", "lab mid"),
		txt(632, 278, "a_out →", "lab end"),
		...[
			[96, 220],
			[170, 66],
			[262, 101],
		].map(([cx, cy]) => dot(cx, cy)),
		dot(130, 134),
		txt(262, 160, `sel = ${s}`, "val"),
		L("M258 157H222", false),
		"</svg>",
	];
	return p.join("");
}

/** Digital waveforms of the PE's inputs and registers; `at` marks the current cycle. */
export function drawWaves(
	regs: PeRegs[],
	inputs: PeInput[],
	at: number,
): string {
	const cw = 76;
	const rh = 27;
	const x0 = 62;
	const n = inputs.length;
	const rows: [string, (c: number) => number, boolean][] = [
		["sel", (c) => inputs[c].sel, true],
		["ld", (c) => inputs[c].ld, true],
		["a_in", (c) => inputs[c].a, false],
		["p_in", (c) => inputs[c].p, false],
		["w_in", (c) => inputs[c].w, false],
		["w0", (c) => regs[c].w0, false],
		["w1", (c) => regs[c].w1, false],
		["p_out", (c) => regs[c].p, false],
	];
	const W = x0 + n * cw + 8;
	const H = (rows.length + 1) * rh + 8;
	const p = [
		`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Waveforms">`,
		`<rect x="${x0 + at * cw}" y="2" width="${cw}" height="${H - 4}" fill="var(--accent-soft)"/>`,
		txt(x0 - 8, 19, "clk", "lab end"),
	];
	let d = "";
	for (let c = 0; c < n; c++)
		d += `M${x0 + c * cw} 24V8H${x0 + (c + 0.5) * cw}V24H${x0 + (c + 1) * cw}`;
	p.push(`<path class="wire" d="${d}"/>`);
	rows.forEach(([name, get, single], k) => {
		const top = (k + 1) * rh + 6;
		p.push(txt(x0 - 8, top + 13, name, "lab end"));
		let last: number | undefined;
		for (let c = 0; c < n; c++) {
			const x = x0 + c * cw;
			const v = get(c);
			if (single) {
				const y = v ? top + 2 : top + 18;
				if (last !== undefined && last !== v)
					p.push(`<path class="wire" d="M${x} ${top + 2}V${top + 18}"/>`);
				p.push(`<path class="wire" d="M${x} ${y}h${cw}"/>`);
			} else
				p.push(
					`<path class="wire" d="M${x} ${top + 10}l4 -8H${x + cw - 4}l4 8l-4 8H${x + 4}z"/>`,
					txt(x + cw / 2, top + 10.5, minus(v), "num"),
				);
			last = v;
		}
	});
	p.push("</svg>");
	return p.join("");
}

/** One stage of the compressor tree as a dot diagram; the last one also shows the final sum. */
export function drawBits(stage: Stage, value: number, final: boolean): string {
	const CW = 28;
	const RH = 21;
	const maxRows = 9;
	const W = WIDTH * CW + 12;
	const H = 24 + maxRows * RH + 8;
	const cx = (c: number) => 6 + (WIDTH - 1 - c) * CW + CW / 2;
	const cy = (k: number) => 34 + k * RH;
	const p = [
		`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Bits to add, by column">`,
	];
	for (let c = 0; c < WIDTH; c++) p.push(txt(cx(c), 13, c, "t-small mid"));
	const group = (g: Compressor) => {
		const y = cy(g.from[0]) - 9.5;
		const h = (g.from.length - 1) * RH + 19;
		return `<rect class="grp ${g.from.length === 2 ? "half" : ""}" x="${cx(g.col) - 10.5}" y="${y}" width="21" height="${h}" rx="8"/>`;
	};
	p.push(...stage.compressors.map(group));
	stage.cols.forEach((col, c) =>
		col.forEach((b, k) => {
			const one = b.v ? "one" : "";
			p.push(
				`<g class="k-${b.kind}"><title>column ${c}: ${b.label} = ${b.v}</title><circle class="bitc ${one}" cx="${cx(c)}" cy="${cy(k)}" r="7.5"/><text class="bitt ${one}" x="${cx(c)}" y="${cy(k) + 0.5}">${b.v}</text></g>`,
			);
		}),
	);
	if (final) {
		const y = cy(3.4);
		p.push(
			`<path class="wire" d="M6 ${cy(2.3)}H${W - 6}"/>`,
			txt(
				W / 2,
				cy(5),
				"carry-propagate adder: one ordinary addition of the two rows",
				"lab mid",
			),
		);
		for (let c = 0; c < WIDTH; c++) {
			const v = Math.floor((value + (value < 0 ? 2 ** WIDTH : 0)) / 2 ** c) % 2;
			p.push(
				`<g class="k-psum"><circle class="bitc ${v ? "one" : ""}" cx="${cx(c)}" cy="${y}" r="7.5"/><text class="bitt ${v ? "one" : ""}" x="${cx(c)}" y="${y + 0.5}">${v}</text></g>`,
			);
		}
	}
	p.push("</svg>");
	return p.join("");
}

/** An n x n array with its skew registers on the left and top and its deskew ones below. */
export function drawSkew(n: number): string {
	const P = 46;
	const B = 32;
	const R = 15;
	const H = 21;
	const x0 = 62 + n * H;
	const y0 = 34 + n * H;
	const p: string[] = [];
	const reg = (x: number, y: number) =>
		`<rect class="part reg" x="${x - R / 2}" y="${y - R / 2}" width="${R}" height="${R}" rx="2"/>`;
	const end = n * P - (P - B);
	const bottom = y0 + end + 14 + n * H;
	for (let i = 0; i < n; i++) {
		const c = i * P + B / 2;
		p.push(
			`<path class="wire" d="M52 ${y0 + c}H${x0 + end}"/>`,
			`<path class="wire" d="M${x0 + c} 24V${bottom}"/>`,
			txt(46, y0 + c + 4, `a[${i}]`, "lab end"),
			txt(x0 + c, 16, `w[${i}]`, "lab mid"),
			txt(x0 + c, bottom + 14, `y[${i}]`, "lab mid"),
		);
		for (let k = 0; k < i; k++)
			p.push(reg(x0 - 16 - k * H, y0 + c), reg(x0 + c, y0 - 16 - k * H));
		for (let k = 0; k < n - 1 - i; k++)
			p.push(reg(x0 + c, y0 + end + 18 + k * H));
	}
	for (let i = 0; i < n; i++)
		for (let j = 0; j < n; j++) {
			const x = x0 + j * P;
			const y = y0 + i * P;
			p.push(
				`<g class="wv${(i + j) % 5}"><rect class="pe-box on" x="${x}" y="${y}" width="${B}" height="${B}" rx="5"/>${txt(x + B / 2, y + B / 2 + 0.5, `+${i + j}`, "num")}</g>`,
			);
		}
	const W = x0 + end + 20;
	const HH = bottom + 24;
	return `<svg viewBox="0 0 ${W} ${HH}" width="${W}" height="${HH}" role="img" aria-label="Array with skew and deskew registers">${p.join("")}</svg>`;
}

/** A full adder at gate level for three input bits. */
export function drawFullAdder(a: number, b: number, c: number): string {
	const x1 = a ^ b;
	const sum = x1 ^ c;
	const g1 = a & b;
	const g2 = x1 & c;
	const w = (d: string, v: number) =>
		`<path class="wire ${v ? "hot" : ""}" d="${d}"/>`;
	const xor = (x: number, y: number) =>
		`<path class="part" d="M${x} ${y}q10 17 0 34q26 0 40 -17q-14 -17 -40 -17z"/><path class="wire" style="stroke:var(--text)" d="M${x - 5} ${y}q10 17 0 34"/>${txt(x + 18, y + 21, "XOR", "t-small mid")}`;
	const and = (x: number, y: number) =>
		`<path class="part" d="M${x} ${y}h18a16 16 0 0 1 0 32h-18z"/>${txt(x + 16, y + 20, "AND", "t-small mid")}`;
	const or = (x: number, y: number) =>
		`<path class="part" d="M${x} ${y}q9 16 0 32q26 0 38 -16q-12 -16 -38 -16z"/>${txt(x + 18, y + 20, "OR", "t-small mid")}`;
	return [
		'<svg viewBox="0 0 490 200" width="490" height="200" role="img" aria-label="Full adder">',
		w("M40 32H118", a),
		w("M40 52H118", b),
		w("M158 42H258", x1),
		w("M40 80H226V60H258", c),
		w("M298 51H410", sum),
		w("M226 80V108H250", c),
		w("M196 42V124H250", x1),
		w("M284 116H332V136H350", g2),
		w("M92 32V152H250", a),
		w("M72 52V168H250", b),
		w("M284 160H332V148H350", g1),
		w("M385 142H410", g1 | g2),
		xor(118, 25),
		xor(258, 34),
		and(250, 100),
		and(250, 144),
		or(346, 126),
		...[
			[92, 32],
			[72, 52],
			[196, 42],
			[226, 80],
		].map(([x, y]) => dot(x, y)),
		txt(36, 36, `a = ${a}`, "val end"),
		txt(36, 56, `b = ${b}`, "val end"),
		txt(36, 84, `c = ${c}`, "val end"),
		txt(416, 55, `sum = ${sum}`, "val"),
		txt(416, 146, `carry = ${g1 | g2}`, "val"),
		"</svg>",
	].join("");
}
