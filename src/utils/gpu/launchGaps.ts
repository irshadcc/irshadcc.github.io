// A toy model of asynchronous kernel launches, for LaunchGaps.astro. One CPU thread launches the
// kernels of a step one after another, each taking `launch` µs. The GPU runs them in order: a
// kernel starts when its launch has finished and the kernel before it is done. Fusing k kernels
// replaces them by one launch and one kernel of k times the length, so no GPU work is saved:
// any gain comes from the launches alone.
// The functions are pure so they can be tested with `node --experimental-strip-types`.

export interface Span {
	start: number;
	end: number;
}

export interface Trace {
	cpu: Span[];
	gpu: Span[];
	/** When the last kernel ends. */
	total: number;
	/** GPU busy share from the start of the first kernel to the end of the last. */
	busy: number;
}

export function launchTrace(
	kernels: number,
	launch: number,
	duration: number,
	fuse = 1,
): Trace {
	const cpu: Span[] = [];
	const gpu: Span[] = [];
	for (let i = 0; i * fuse < kernels; i++) {
		const size = Math.min(fuse, kernels - i * fuse);
		const ready = (i + 1) * launch;
		const start = Math.max(ready, gpu[i - 1]?.end ?? 0);
		cpu.push({ start: i * launch, end: ready });
		gpu.push({ start, end: start + size * duration });
	}
	const total = gpu[gpu.length - 1].end;
	const work = kernels * duration;
	return { cpu, gpu, total, busy: work / (total - gpu[0].start) };
}

const r = (v: number) => String(Math.round(v * 10) / 10);

/** SVG of both lanes on a time axis of `span` µs, `width` px wide. Height 128. */
export function drawTrace(t: Trace, span: number, width: number): string {
	const left = 40;
	const X = (v: number) => left + (v / span) * (width - left - 12);
	const out: string[] = [];
	const step = [10, 20, 50, 100, 200, 500].find((s) => span / s <= 8) ?? 1000;
	for (let v = 0; v <= span; v += step)
		out.push(
			`<line class="smp-grid" x1="${r(X(v))}" x2="${r(X(v))}" y1="10" y2="98"/>` +
				`<text class="smp-tick" x="${r(X(v))}" y="112" text-anchor="middle">${v}</text>`,
		);
	out.push(
		`<text class="smp-label" x="${r((left + width) / 2)}" y="125" text-anchor="middle">time (µs)</text>`,
		'<text class="smp-label" x="6" y="36">CPU</text><text class="smp-label" x="6" y="80">GPU</text>',
		`<rect class="lg-idle" x="${r(X(t.gpu[0].start))}" y="60" width="${r(X(t.total) - X(t.gpu[0].start))}" height="32"/>`,
	);
	const bar = (s: Span, y: number, cls: string, name: string) =>
		out.push(
			`<rect class="${cls}" x="${r(X(s.start))}" y="${y}" width="${r(Math.max(1, X(s.end) - X(s.start)))}" height="32"><title>${name}: ${r(s.start)} to ${r(s.end)} µs</title></rect>`,
		);
	t.cpu.forEach((s, i) => bar(s, 16, "lg-cpu", `launch ${i + 1}`));
	t.gpu.forEach((s, i) => bar(s, 60, "lg-gpu", `kernel ${i + 1}`));
	return out.join("");
}
