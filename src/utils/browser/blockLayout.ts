// Block layout of the example page in the style of Blink's LayoutNG: build the layout tree from
// the DOM and computed styles (display: none and collapsible whitespace get no layout object),
// then lay out each block box with a constraint space (available inline size) and a margin strut
// that carries adjoining margins down and up the tree until a border, padding, line or fixed size
// "resolves" them (BlockLayoutAlgorithm + MarginStrut). Inline content is a single line here:
// text runs are placed left to right with widths measured by Chrome (HarfBuzz shaping), and each
// text box is centred in the line height. Every step records what the algorithm did, for the
// LayoutSteps figure. Fragment rectangles match Chrome 158's DOMSnapshot layout bounds.

import type { DomNode } from "./htmlParse";
import type { ElementStyle } from "./styleResolve";

export interface LayoutBox {
	id: number;
	kind: "view" | "block" | "inline" | "text";
	name: string;
	node?: DomNode;
	style?: ElementStyle["computed"];
	children: LayoutBox[];
	text?: string;
	/** Result: border-box rectangle in page coordinates. */
	rect?: { x: number; y: number; w: number; h: number };
}

/** Text run size measured by Chrome for this page (width, text-box height). */
export interface TextMetrics {
	w: number;
	h: number;
}

export interface MarginStrut {
	positive: number;
	negative: number;
}

export interface LayoutStep {
	box: number;
	title: string;
	note: string;
	/** Available inline size of the constraint space, if this step enters a box. */
	available?: number;
	strut: MarginStrut;
	/** Block offset where the cursor stands after the step. */
	cursor: number;
	/** Rectangles known after this step. */
	rects: {
		id: number;
		x: number;
		y: number;
		w: number;
		h: number;
		text?: string;
	}[];
}

const px = (v: string | undefined) =>
	v === undefined || v === "auto" ? 0 : Number.parseFloat(v);
const strutSum = (s: MarginStrut) => s.positive + s.negative;
const append = (s: MarginStrut, m: number): MarginStrut =>
	m >= 0
		? { positive: Math.max(s.positive, m), negative: s.negative }
		: { positive: s.positive, negative: Math.min(s.negative, m) };
const EMPTY: MarginStrut = { positive: 0, negative: 0 };

export function labelOf(n: DomNode): string {
	if (n.type === "text") return `"${n.text}"`;
	const cls = n.attrs.find(([k]) => k === "class")?.[1];
	const id = n.attrs.find(([k]) => k === "id")?.[1];
	return `${n.name}${id ? `#${id}` : ""}${cls ? `.${cls}` : ""}`;
}

/** Builds the layout tree: which DOM nodes get a LayoutObject. */
export function buildLayoutTree(
	doc: DomNode,
	styles: ElementStyle[],
): { root: LayoutBox; skipped: { node: DomNode; why: string }[] } {
	const styleOf = new Map(styles.map((s) => [s.node, s.computed]));
	const skipped: { node: DomNode; why: string }[] = [];
	let id = 0;
	const isBlockLevel = (n: DomNode) =>
		n.type === "element" && styleOf.get(n)?.display.value === "block";
	const visit = (n: DomNode): LayoutBox | undefined => {
		if (n.type === "doctype") return undefined;
		if (n.type === "text") {
			const parent = n.parent as DomNode;
			const blockSiblings = parent.children.some(isBlockLevel);
			if (/^\s*$/.test(n.text) && (blockSiblings || parent.name === "html")) {
				skipped.push({ node: n, why: "collapsible whitespace between blocks" });
				return undefined;
			}
			return {
				id: id++,
				kind: "text",
				name: labelOf(n),
				node: n,
				children: [],
				text: n.text,
			};
		}
		const st = styleOf.get(n);
		if (st && st.display.value === "none") {
			skipped.push({ node: n, why: "display: none" });
			return undefined;
		}
		const box: LayoutBox = {
			id: id++,
			kind:
				n.type === "document"
					? "view"
					: st?.display.value === "block"
						? "block"
						: "inline",
			name: n.type === "document" ? "LayoutView" : labelOf(n),
			node: n,
			style: st,
			children: [],
		};
		for (const c of n.children) {
			const b = visit(c);
			if (b) box.children.push(b);
		}
		return box;
	};
	return { root: visit(doc) as LayoutBox, skipped };
}

export function layoutPage(
	root: LayoutBox,
	viewport: { width: number; height: number },
	metrics: Record<string, TextMetrics>,
): LayoutStep[] {
	const steps: LayoutStep[] = [];
	const rects = new Map<number, LayoutStep["rects"][number]>();
	const snap = () => [...rects.values()].map((r) => ({ ...r }));
	const push = (
		box: LayoutBox,
		title: string,
		note: string,
		strut: MarginStrut,
		cursor: number,
		available?: number,
	) =>
		steps.push({
			box: box.id,
			title,
			note,
			strut: { ...strut },
			cursor,
			available,
			rects: snap(),
		});

	root.rect = { x: 0, y: 0, w: viewport.width, h: viewport.height };
	rects.set(root.id, { id: root.id, ...root.rect });
	push(
		root,
		"LayoutView",
		`The viewport is ${viewport.width} × ${viewport.height}. The root element gets a constraint space with an available inline size of ${viewport.width}px.`,
		EMPTY,
		0,
		viewport.width,
	);

	interface Result {
		bottom: number;
		strut: MarginStrut;
		top: number;
	}

	/**
	 * Lays out a block box whose margin-box top edge is at `cursor` with `strut` pending.
	 * `isRoot` boxes establish a block formatting context, so margins never cross their edges.
	 */
	const layoutBlock = (
		box: LayoutBox,
		x: number,
		cursor: number,
		strutIn: MarginStrut,
		available: number,
		isRoot: boolean,
	): Result => {
		const s = box.style as ElementStyle["computed"];
		const mt = px(s["margin-top"].value);
		const mb = px(s["margin-bottom"].value);
		const ml = px(s["margin-left"].value);
		const bw =
			s["border-top-style"].value === "none"
				? 0
				: px(s["border-top-width"].value);
		const pad = px(s["padding-top"].value);
		const width =
			s.width.value === "auto"
				? available - 2 * ml - 2 * bw - 2 * pad
				: px(s.width.value);
		const fixedH = s.height.value === "auto" ? undefined : px(s.height.value);
		const bx = x + ml;
		const contentW = width;
		const borderBoxW = width + 2 * pad + 2 * bw;
		const blocks = box.children.filter((c) => c.kind === "block");
		const inlines = box.children.filter((c) => c.kind !== "block");
		let strut = isRoot ? EMPTY : append(strutIn, mt);
		const resolvesAtTop =
			isRoot ||
			bw > 0 ||
			pad > 0 ||
			inlines.length > 0 ||
			fixedH !== undefined ||
			blocks.length === 0;
		let top: number | undefined;
		const why = isRoot
			? "the root element"
			: bw > 0
				? "a border"
				: pad > 0
					? "padding"
					: inlines.length
						? "a line of text"
						: "a fixed height";
		const strutBefore = strut;
		if (resolvesAtTop) {
			top = cursor + strutSum(strut);
			strut = EMPTY;
			rects.set(box.id, { id: box.id, x: bx, y: top, w: borderBoxW, h: 0 });
		}
		push(
			box,
			`enter ${box.name}`,
			`Constraint space: available inline size ${available}px${s.width.value === "auto" ? `, so width = ${contentW}px` : `; width is fixed at ${contentW}px`}. ${
				isRoot
					? "The root element starts a block formatting context, so its margins never collapse with its children's; it sits at y = 0."
					: `Its margin-top (${mt}px) joins the margin strut, now +${strutSum(strutBefore)}px. ${
							resolvesAtTop
								? `It has ${why} at its top edge, so the strut resolves: y = ${cursor} + ${strutSum(strutBefore)} = ${top}.`
								: "It has no border, padding or line at its top edge, so the strut is passed down to its first child and its own y is not known yet."
						}`
			}`,
			strut,
			top !== undefined ? top : cursor,
			contentW,
		);
		let inner = top !== undefined ? top + bw + pad : cursor;
		if (inlines.length) {
			const lineTop = inner;
			const lh = px(s["line-height"].value);
			let lx = bx + bw + pad;
			const placeText = (t: LayoutBox, owner: LayoutBox) => {
				const m = metrics[t.text as string];
				if (!m) throw new Error(`no metrics for ${t.text}`);
				const r = {
					id: t.id,
					x: lx,
					y: lineTop + Math.floor((lh - m.h) / 2),
					w: m.w,
					h: m.h,
					text: t.text,
				};
				rects.set(t.id, r);
				if (owner !== box)
					rects.set(owner.id, { id: owner.id, x: lx, y: r.y, w: m.w, h: m.h });
				lx += m.w;
			};
			for (const c of inlines) {
				if (c.kind === "text") placeText(c, c);
				else for (const t of c.children) placeText(t, c);
			}
			const runs = inlines.flatMap((c) =>
				c.kind === "text" ? [c] : c.children,
			);
			const used = runs.reduce((a, r) => a + metrics[r.text as string].w, 0);
			inner = lineTop + lh;
			const r = rects.get(box.id);
			if (r) r.h = inner + pad + bw - (top as number);
			push(
				box,
				`line box in ${box.name}`,
				`Inline formatting context: ${runs.map((r) => `"${r.text}" (${metrics[r.text as string].w}px)`).join(" + ")} = ${+used.toFixed(4)}px fits in ${contentW}px, so one line. The line is line-height ${lh}px tall; each text box is centred in it (half-leading).`,
				strut,
				inner,
			);
		}
		for (const c of blocks) {
			const res = layoutBlock(c, bx + bw + pad, inner, strut, contentW, false);
			if (top === undefined) {
				top = res.top;
				const entered = steps.find((st) => st.box === c.id);
				if (entered)
					entered.note += ` Its parent ${box.name} gets the same y (${top}): the two top margins collapsed into one.`;
				rects.set(box.id, { id: box.id, x: bx, y: top, w: borderBoxW, h: 0 });
			}
			inner = res.bottom;
			strut = res.strut;
			const r = rects.get(box.id);
			if (r) r.h = inner - r.y;
		}
		// Bottom edge: border, padding, fixed height or a BFC root stops the trailing margins.
		let contentBottom: number;
		let note: string;
		const topY = top as number;
		if (fixedH !== undefined) {
			contentBottom = topY + bw + pad + fixedH;
			note = `Fixed height ${fixedH}px.`;
		} else if (isRoot || bw > 0 || pad > 0) {
			contentBottom = inner + strutSum(strut);
			note = `${isRoot ? "The root keeps" : "Its padding and border keep"} the trailing margin strut (+${strutSum(strut)}px) inside: content ends at ${inner} + ${strutSum(strut)} = ${inner + strutSum(strut)}.`;
			strut = EMPTY;
		} else {
			contentBottom = inner;
			note = `No border or padding at the bottom: the trailing strut (+${strutSum(strut)}px) passes through to collapse with its own margin-bottom.`;
		}
		const bottom = contentBottom + pad + bw;
		const h = bottom - topY;
		rects.set(box.id, { id: box.id, x: bx, y: topY, w: borderBoxW, h });
		strut = isRoot ? EMPTY : append(strut, mb);
		box.rect = { x: bx, y: topY, w: borderBoxW, h };
		push(
			box,
			`exit ${box.name}`,
			`${note} Border box ${borderBoxW} × ${h} at (${bx}, ${topY}).${isRoot ? "" : ` Margin-bottom ${mb}px joins the strut: +${strutSum(strut)}px.`}`,
			strut,
			bottom,
		);
		return { bottom, strut, top: topY };
	};

	const html = root.children[0];
	layoutBlock(html, 0, 0, EMPTY, viewport.width, true);
	// Record rects on the boxes.
	const walk = (b: LayoutBox) => {
		const r = rects.get(b.id);
		if (r) b.rect = { x: r.x, y: r.y, w: r.w, h: r.h };
		for (const c of b.children) walk(c);
	};
	walk(root);
	return steps;
}

export function flatten(root: LayoutBox): LayoutBox[] {
	const out: LayoutBox[] = [];
	const walk = (b: LayoutBox) => {
		out.push(b);
		for (const c of b.children) walk(c);
	};
	walk(root);
	return out;
}
