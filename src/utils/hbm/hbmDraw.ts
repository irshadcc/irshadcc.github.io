// SVG strings for the HBM figures: the DRAM cell circuit and its waveforms (CellSteps), the
// command timeline of a pseudo-channel (BankTimeline) and the cross-section of an HBM package
// (StackSteps). Classes are styled in hbm.css.
import {
	CELL_MODES,
	type CellRun,
	type CellStep,
	VDD,
	sampleAt,
} from "./dramCell";
import { type Served, T, burstNs, groupOf, utilisation } from "./pseudoChannel";

const f = (x: number) => Math.round(x * 100) / 100;
const mv = (v: number) => `${Math.abs(Math.round(v * 1000))} mV`;
const text = (x: number, y: number, s: string, cls = "h-t", anchor = "start") =>
	`<text class="${cls}" x="${f(x)}" y="${f(y)}" text-anchor="${anchor}">${s}</text>`;
const line = (pts: number[][], cls = "h-wire", style = "") =>
	`<polyline class="${cls}" style="${style}" points="${pts.map((p) => p.map(f).join(",")).join(" ")}"/>`;

/** Wire colour from blue (0 V) through grey (VDD/2) to orange (VDD). */
function volt(v: number): string {
	const x = Math.max(-1, Math.min(1, (v / VDD) * 2 - 1));
	const p = Math.round(Math.abs(x) ** 0.6 * 100);
	return `color-mix(in oklab, var(--h-${x >= 0 ? "hi" : "lo"}) ${p}%, var(--h-mid))`;
}

export function drawCircuit(run: CellRun, step: CellStep): string {
	const s = sampleAt(run, step.t);
	const on = (k: CellStep["on"][number]) => (step.on.includes(k) ? " on" : "");
	const c = (v: number) => `stroke:${volt(v)}`;
	const xb = 290;
	const xr = 430;
	let o = `<svg viewBox="0 0 680 330" role="img" aria-label="DRAM cell, bitline pair and sense amplifier">`;
	// bitlines
	o += line(
		[
			[xb, 22],
			[xb, 262],
		],
		"h-bl",
		c(s.bl),
	);
	o += line(
		[
			[xr, 22],
			[xr, 262],
		],
		"h-bl",
		c(s.ref),
	);
	o += text(xb, 14, "bitline (BL)", "h-t", "middle");
	o += text(xr, 14, "reference bitline (/BL)", "h-t", "middle");
	o += text(xb + 9, 34, mv(s.bl), "h-v");
	o += text(xr + 9, 34, mv(s.ref), "h-v");
	// wordline and access transistor
	o += line(
		[
			[24, 48],
			[xb + 24, 48],
		],
		`h-ctl${on("wl")}`,
	);
	o += text(
		24,
		40,
		`wordline: ${step.on.includes("wl") ? "high (row open)" : "low"}`,
		"h-t",
	);
	o += line(
		[
			[205, 48],
			[205, 64],
		],
		`h-ctl${on("wl")}`,
	);
	o += line(
		[
			[190, 64],
			[220, 64],
		],
		`h-ctl${on("wl")}`,
	);
	o += line(
		[
			[188, 70],
			[222, 70],
		],
		`h-chan${on("wl")}`,
	);
	o += line(
		[
			[222, 70],
			[222, 84],
			[xb, 84],
		],
		"h-wire",
		c(s.bl),
	);
	o += `<circle class="h-dot" cx="${xb}" cy="84" r="3"/>`;
	o += line(
		[
			[188, 70],
			[188, 84],
			[110, 84],
			[110, 98],
		],
		"h-wire",
		c(s.cell),
	);
	o += text(205, 100, "access transistor", "h-s", "middle");
	// capacitor
	const h = 34 * (s.cell / VDD);
	o += `<rect class="h-cap" x="82" y="98" width="56" height="38" rx="2"/>`;
	o += `<rect x="84" y="${f(100 + 34 - h)}" width="52" height="${f(h)}" style="fill:${volt(VDD)}" opacity=".75"/>`;
	o += line(
		[
			[110, 136],
			[110, 148],
		],
		"h-wire",
	);
	o += line(
		[
			[98, 148],
			[122, 148],
		],
		"h-wire",
	);
	o += text(74, 113, "cell", "h-t", "end");
	o += text(74, 128, mv(s.cell), "h-v", "end");
	// blocks between the bitlines
	const block = (
		y: number,
		hh: number,
		k: CellStep["on"][number],
		a: string,
		b: string,
	) =>
		`<rect class="h-blk${on(k)}" x="${xb + 12}" y="${y}" width="${xr - xb - 24}" height="${hh}" rx="5"/>${line(
			[
				[xb, y + hh / 2],
				[xb + 12, y + hh / 2],
			],
			"h-wire",
			c(s.bl),
		)}${line(
			[
				[xr - 12, y + hh / 2],
				[xr, y + hh / 2],
			],
			"h-wire",
			c(s.ref),
		)}${text((xb + xr) / 2, y + hh / 2 - 2, a, "h-t", "middle")}${text((xb + xr) / 2, y + hh / 2 + 11, b, "h-s", "middle")}`;
	o += block(104, 34, "eq", "equaliser", "ties both to VDD/2");
	// sense amplifier: two cross-coupled inverters
	const saY = 156;
	o += `<rect class="h-blk${on("sa")}" x="${xb + 12}" y="${saY}" width="${xr - xb - 24}" height="62" rx="5"/>`;
	const tri = (x1: number, x2: number, y: number) =>
		`<path class="h-inv${on("sa")}" d="M${x1} ${y - 9}V${y + 9}L${x2} ${y}Z"/><circle class="h-inv${on("sa")}" cx="${x2 + (x2 > x1 ? 3.5 : -3.5)}" cy="${y}" r="3"/>`;
	o += tri(xb + 48, xb + 68, saY + 15) + tri(xr - 48, xr - 68, saY + 46);
	for (const [y, a, b] of [
		[saY + 15, xb + 48, xb + 75],
		[saY + 46, xb + 65, xr - 48],
	]) {
		o += line(
			[
				[xb, y],
				[a, y],
			],
			"h-wire",
			c(s.bl),
		);
		o += line(
			[
				[b, y],
				[xr, y],
			],
			"h-wire",
			c(s.ref),
		);
	}
	o += text(xr + 14, saY + 27, "sense amplifier:", "h-t");
	o += text(xr + 14, saY + 40, "two inverters, each", "h-s");
	o += text(xr + 14, saY + 52, "driving the other's input", "h-s");
	// column switches and I/O
	const colOn = step.on.includes("csl");
	for (const [x, v] of [
		[xb, s.bl],
		[xr, s.ref],
	]) {
		o += line([[x, 262], colOn ? [x, 282] : [x + 13, 279]], `h-sw${on("csl")}`);
		o += line(
			[
				[x, 282],
				[x, 300],
			],
			"h-wire",
			colOn ? c(v) : "",
		);
	}
	o += text(xb - 12, 276, "column switch", "h-t", "end");
	o += text(
		xb - 12,
		289,
		colOn ? "closed: this column selected" : "open",
		"h-s",
		"end",
	);
	const drv = step.on.includes("drv");
	o += `<rect class="h-blk${colOn ? " on" : ""}" x="${xb - 30}" y="300" width="${xr - xb + 60}" height="24" rx="5"/>`;
	o += text(
		(xb + xr) / 2,
		316,
		drv
			? "write driver → bitlines"
			: colOn
				? "I/O lines → data bus"
				: "I/O lines and write driver",
		"h-t",
		"middle",
	);
	return `${o}</svg>`;
}

export function drawWave(run: CellRun, step: CellStep): string {
	const W = 680;
	const L = 46;
	const R = 92;
	const y0 = 26;
	const H = 120;
	const sx = (t: number) => L + ((t - run.t0) / (46 - run.t0)) * (W - L - R);
	const sy = (v: number) => y0 + H * (1 - v / VDD);
	let o = `<svg viewBox="0 0 ${W} 186" role="img" aria-label="Voltages over time">`;
	for (const [v, l] of [
		[0, "0 V"],
		[VDD / 2, "0.6 V"],
		[VDD, "1.2 V"],
	] as const)
		o += `<line class="h-grid" x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/>${text(L - 5, sy(v) + 3, l, "h-s", "end")}`;
	const isWrite = run.edges.col > 14;
	for (const [t, l] of [
		[0, "ACT"],
		[run.edges.col, isWrite ? "WR data" : "RD"],
		[run.edges.pre, "PRE"],
	] as const)
		o += `<line class="h-cmd" x1="${f(sx(t))}" x2="${f(sx(t))}" y1="14" y2="${y0 + H}"/>${text(sx(t), 10, l, "h-t", "middle")}`;
	const past = run.samples.filter((s) => s.t <= step.t + 0.05);
	const pick = (g: (s: (typeof past)[number]) => number, all: typeof past) =>
		all.filter((_, i) => i % 2 === 0).map((s) => [sx(s.t), sy(g(s))]);
	for (const [cls, g] of [
		["ref", (s: (typeof past)[number]) => s.ref],
		["bl", (s: (typeof past)[number]) => s.bl],
		["cell", (s: (typeof past)[number]) => s.cell],
	] as const)
		o +=
			line(pick(g, run.samples), `h-w ${cls} ghost`) +
			line(pick(g, past), `h-w ${cls}`);
	o += `<line class="h-cur" x1="${f(sx(step.t))}" x2="${f(sx(step.t))}" y1="${y0 - 6}" y2="${y0 + H + 4}"/>`;
	for (let t = 0; t <= 40; t += 10)
		o += text(sx(t), y0 + H + 16, `${t}`, "h-s", "middle");
	o += text(
		(L + W - R) / 2,
		y0 + H + 31,
		"ns after the activate command",
		"h-s",
		"middle",
	);
	["cell", "bl", "ref"].forEach((k, i) => {
		const y = y0 + 34 + i * 18;
		o += `<line class="h-w ${k}" x1="${W - R + 10}" x2="${W - R + 28}" y1="${y}" y2="${y}"/>`;
		o += text(W - R + 33, y + 3, ["cell", "BL", "/BL"][i], "h-t");
	});
	return `${o}</svg>`;
}

export const modeLabel = (k: string) =>
	CELL_MODES.find((m) => m.key === k)?.label ?? k;

export function drawTimeline(s: readonly Served[], gbps: number): string {
	const banks = [...new Set(s.map((r) => r.bank))].sort((a, b) => a - b);
	const end = s[s.length - 1].dataEnd;
	const W = 700;
	const L = 92;
	const sx = (t: number) => L + (t / end) * (W - L - 8);
	const rowH = banks.length > 4 ? 11 : 17;
	const yRow = 8;
	const yCol = 30;
	const yBank = 58;
	const yData = yBank + banks.length * (rowH + 2) + 8;
	const H = yData + 48;
	let o = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Command timeline">`;
	const lane = (y: number, h: number, l: string) =>
		`<rect class="h-lane" x="${L}" y="${y}" width="${W - L - 8}" height="${h}"/>${text(L - 6, y + h / 2 + 3.5, l, "h-s", "end")}`;
	o += lane(yRow, 17, "row commands") + lane(yCol, 17, "column commands");
	banks.forEach((b, i) => {
		o += lane(yBank + i * (rowH + 2), rowH, `bank ${b} (BG ${groupOf(b)})`);
	});
	o += lane(yData, 20, "data bus");
	const g = (b: number) => `bg${groupOf(b)}`;
	const by = (b: number) => yBank + banks.indexOf(b) * (rowH + 2);
	const bar = (
		a: number,
		b: number,
		y: number,
		h: number,
		cls: string,
		tip: string,
	) =>
		`<rect class="${cls}" x="${f(sx(a))}" y="${y}" width="${f(Math.max(0.8, sx(b) - sx(a) - 0.4))}" height="${h}"><title>${tip}</title></rect>`;
	// bank states
	for (const b of banks) {
		const mine = s.filter((r) => r.bank === b);
		mine.forEach((r, i) => {
			if (r.pre !== undefined)
				o += bar(
					r.pre,
					r.pre + T.rp,
					by(b),
					rowH,
					"h-pre",
					`precharge, ${T.rp} ns`,
				);
			if (r.act === undefined) return;
			const ready = r.act + (r.write ? T.rcdWr : T.rcd);
			const next = mine.slice(i + 1).find((x) => x.pre !== undefined);
			o += bar(
				r.act,
				ready,
				by(b),
				rowH,
				"h-act",
				`opening row ${r.row}: tRCD`,
			);
			o += bar(
				ready,
				Math.min(next?.pre ?? end, end),
				by(b),
				rowH,
				`h-open ${g(b)}`,
				`row ${r.row} open`,
			);
		});
	}
	const tick = (t: number, y: number, cls: string, tip: string) =>
		`<rect class="${cls}" x="${f(sx(t))}" y="${y + 1}" width="2.6" height="15"><title>${tip}</title></rect>`;
	const nActs = s.filter((r) => r.act !== undefined).length;
	for (const r of s) {
		if (r.pre !== undefined) {
			o += tick(r.pre, yRow, "h-pre", `PRE bank ${r.bank} at ${f(r.pre)} ns`);
			if (nActs <= 6) o += text(sx(r.pre) + 5, yRow + 12, "PRE", "h-s");
		}
		if (r.act !== undefined) {
			o += tick(
				r.act,
				yRow,
				"h-act",
				`ACT bank ${r.bank} row ${r.row} at ${f(r.act)} ns`,
			);
			if (nActs === 1 || r.pre !== undefined || r === s[0])
				if (nActs <= 6) o += text(sx(r.act) + 5, yRow + 12, "ACT", "h-s");
		}
		o += tick(
			r.col,
			yCol,
			`h-col ${g(r.bank)}`,
			`${r.write ? "WR" : "RD"} bank ${r.bank} at ${f(r.col)} ns`,
		);
		o += bar(
			r.data,
			r.dataEnd,
			yData,
			20,
			`h-data ${g(r.bank)}${r.write ? " wr" : ""}`,
			`${r.write ? "write" : "read"} data, bank ${r.bank}, ${f(r.data)}–${f(r.dataEnd)} ns`,
		);
	}
	const st = end > 120 ? 20 : 10;
	for (let t = 0; t <= end; t += st)
		o += text(sx(t), yData + 33, `${t}`, "h-s", "middle");
	o += text((L + W) / 2, yData + 45, "ns", "h-s", "middle");
	return `${o}</svg>`;
}

export function timelineReadout(s: readonly Served[], gbps: number): string {
	const u = utilisation(s, gbps);
	const peak = (gbps * 32) / 8;
	return (
		`${s.length} bursts of 32 bytes, ${f(burstNs(gbps))} ns each. First data after ${f(s[0].data)} ns. ` +
		`From the first burst on, the data bus is busy <strong>${(u * 100).toFixed(1)}%</strong> of the time: ` +
		`${(u * peak).toFixed(1)} of ${peak.toFixed(1)} GB/s per pseudo-channel.`
	);
}

export type StackPart =
	| "ctl"
	| "phy"
	| "ipo"
	| "base"
	| "tsvUp"
	| "bank"
	| "col"
	| "tsvDown";

export function drawStack(on: readonly StackPart[], dies = 12): string {
	const is = (k: StackPart) => (on.includes(k) ? " on" : "");
	const W = 700;
	const dh = 13;
	const top = 18;
	const xh = 392;
	const wh = 214;
	const yBase = top + dies * (dh + 3) + 4;
	const yIpo = yBase + 34;
	const ySub = yIpo + 34;
	const pick = 7; // the die that serves the example read
	const yDie = (i: number) => top + (dies - 1 - i) * (dh + 3);
	let o = `<svg viewBox="0 0 ${W} ${ySub + 38}" role="img" aria-label="Cross-section of a GPU and an HBM stack on an interposer">`;
	// substrate, interposer
	o += `<rect class="h-sub" x="10" y="${ySub + 8}" width="${W - 20}" height="22" rx="3"/>${text(W / 2, ySub + 23, "package substrate", "h-s", "middle")}`;
	o += `<rect class="h-ipo${is("ipo")}" x="40" y="${yIpo}" width="${W - 80}" height="24" rx="2"/>`;
	o += text(54, yIpo + 15, "silicon interposer", "h-s");
	for (let x = 60; x < W - 50; x += 32)
		o += `<circle class="h-ball" cx="${x}" cy="${ySub - 1}" r="5"/>`;
	// GPU
	const yg = yBase - 26;
	const hg = 52;
	o += `<rect class="h-die gpu" x="60" y="${yg}" width="250" height="${hg}" rx="3"/>${text(118, yg + 30, "GPU die", "h-t", "middle")}`;
	o += `<rect class="h-blk${is("ctl")}" x="172" y="${yg + 8}" width="62" height="36" rx="3"/>${text(203, yg + 24, "memory", "h-s", "middle")}${text(203, yg + 35, "controller", "h-s", "middle")}`;
	o += `<rect class="h-blk${is("phy")}" x="244" y="${yg + 8}" width="58" height="36" rx="3"/>${text(273, yg + 30, "PHY", "h-t", "middle")}`;
	// HBM base die
	o += `<rect class="h-die base${is("base")}" x="${xh}" y="${yBase}" width="${wh}" height="26" rx="2"/>`;
	o += text(xh + 160, yBase + 17, "base die", "h-t", "middle");
	o += `<rect class="h-blk${is("phy")}" x="${xh + 6}" y="${yBase + 5}" width="46" height="16" rx="3"/>${text(xh + 29, yBase + 17, "PHY", "h-s", "middle")}`;
	for (let x = 70; x <= 300; x += 10)
		o += `<circle class="h-ub" cx="${x}" cy="${yIpo - 3.5}" r="2.4"/>`;
	for (let x = xh + 6; x < xh + wh; x += 10)
		o += `<circle class="h-ub" cx="${x}" cy="${yIpo - 3.5}" r="2.4"/>`;
	// core dies
	for (let i = 0; i < dies; i++) {
		const hot = i === pick && (on.includes("bank") || on.includes("col"));
		o += `<rect class="h-die core${hot ? " on" : ""}" x="${xh}" y="${yDie(i)}" width="${wh}" height="${dh}" rx="1.5"/>`;
	}
	const yp = yDie(pick);
	for (const x of [xh + 14, xh + 142])
		for (let k = 0; k < 4; k++)
			o += `<rect class="h-bank${k === 1 && x > xh + 20 ? is("bank") + is("col") : ""}" x="${x + k * 15}" y="${yp + 2.5}" width="12" height="8"/>`;
	// TSVs through every die, in the middle of the die
	const tx = [0, 1, 2, 3, 4, 5].map((k) => xh + 84 + k * 9);
	for (const x of tx)
		o += `<line class="h-tsv" x1="${x}" x2="${x}" y1="${yDie(dies - 1) + 2}" y2="${yBase + 6}"/>`;
	o += text(W - 90, yDie(dies - 1) + 10, `${dies} DRAM dies`, "h-t");
	o += text(W - 90, yp + 10, "this die answers", "h-s");
	o +=
		text(xh - 8, yDie(4) + 9, "through-silicon", "h-s", "end") +
		text(xh - 8, yDie(4) + 21, "vias (TSVs)", "h-s", "end");
	o += line(
		[
			[xh - 6, yDie(4) + 10],
			[tx[0] - 2, yDie(4) + 10],
		],
		"h-lead",
	);
	o += text(W - 90, yBase + 17, "microbumps ↓", "h-s");
	// the route
	const y1 = yIpo + 12;
	const up: string[] = [];
	const cmd = (pts: number[][], k: StackPart) => {
		if (on.includes(k)) up.push(line(pts, "h-route"));
	};
	const xCmd = tx[1];
	const xDat = tx[4];
	cmd(
		[
			[203, yg + 44],
			[203, y1 - 14 + 4],
			[273, y1 - 14 + 4],
			[273, y1],
			[xh + 29, y1],
			[xh + 29, yBase + 21],
		],
		"ipo",
	);
	cmd(
		[
			[xCmd, yBase + 8],
			[xCmd, yp + 6],
		],
		"tsvUp",
	);
	cmd(
		[
			[xDat, yp + 6],
			[xDat, yBase + 8],
		],
		"tsvDown",
	);
	cmd(
		[
			[xh + 164, yp + 6],
			[xDat, yp + 6],
		],
		"col",
	);
	return `${o}${up.join("")}</svg>`;
}
