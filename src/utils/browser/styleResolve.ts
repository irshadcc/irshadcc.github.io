// Style resolution for the post's example page, in the order Blink does it: style sheets are
// parsed into rules, every selector is filed in one bucket of a RuleSet (by its rightmost
// compound: id, then class, then tag, else universal, as RuleSet::FindBestRuleSetAndAdd does),
// and for each element the candidate buckets are matched right to left (SelectorChecker), the
// matching declarations are sorted by the cascade (origin, specificity, order of appearance) and
// the winners, plus inherited and initial values, become the computed style.
//
// Only what the example needs is modelled: type, class and id selectors joined by descendant
// combinators; the shorthands margin, padding, border, font, background; px / em lengths; hex
// colours. The user-agent rules are the ones in Blink's html.css that match the page.
// Computed values were checked against Chrome 158 (CSS.getComputedStyleForNode) for every element.

import type { DomNode } from "./htmlParse";

export type Origin = "user-agent" | "author";

export interface Compound {
	tag?: string;
	ids: string[];
	classes: string[];
}

export interface Selector {
	text: string;
	/** Compounds left to right, joined by descendant combinators. */
	compounds: Compound[];
	specificity: [number, number, number];
}

export interface Rule {
	origin: Origin;
	/** Position in its sheet, for the "order of appearance" tie-break. */
	order: number;
	selectorText: string;
	selectors: Selector[];
	/** Longhand declarations after shorthand expansion. */
	decls: [string, string][];
	/** The declarations as written. */
	written: string;
}

/** The user-agent rules from Blink's html.css (Chrome 158) that can match the example page. */
export const UA_CSS = `html { display: block; }
head, script, style, title { display: none; }
body { display: block; margin: 8px; }
p { display: block; margin-block-start: 1em; margin-block-end: 1em; margin-inline-start: 0; margin-inline-end: 0; }
div { display: block; }
h1 { display: block; font-size: 2em; margin-block-start: 0.67em; margin-block-end: 0.67em; margin-inline-start: 0; margin-inline-end: 0; font-weight: bold; }
`;

export const INHERITED = new Set([
	"color",
	"font-family",
	"font-size",
	"font-weight",
	"line-height",
]);

/** Initial values (font-family: Chrome's default standard font on macOS). */
export const INITIAL: Record<string, string> = {
	display: "inline",
	color: "rgb(0, 0, 0)",
	"font-family": "Times",
	"font-size": "16px",
	"font-weight": "400",
	"line-height": "normal",
	"margin-top": "0px",
	"margin-right": "0px",
	"margin-bottom": "0px",
	"margin-left": "0px",
	"padding-top": "0px",
	"padding-right": "0px",
	"padding-bottom": "0px",
	"padding-left": "0px",
	"border-top-width": "0px",
	"border-top-style": "none",
	"border-top-color": "currentcolor",
	width: "auto",
	height: "auto",
	"background-color": "rgba(0, 0, 0, 0)",
	"will-change": "auto",
};

const SIDES = ["top", "right", "bottom", "left"];

function boxSides(
	prefix: string,
	value: string,
	suffix = "",
): [string, string][] {
	const v = value.split(/\s+/);
	const [t, r = t, b = t, l = r] = v;
	return [t, r, b, l].map((x, i) => [`${prefix}-${SIDES[i]}${suffix}`, x]);
}

/** Expands the shorthands the example uses into longhands. */
export function expand(prop: string, value: string): [string, string][] {
	switch (prop) {
		case "margin":
		case "padding":
			return boxSides(prop, value);
		case "margin-block-start":
			return [["margin-top", value]];
		case "margin-block-end":
			return [["margin-bottom", value]];
		case "margin-inline-start":
			return [["margin-left", value]];
		case "margin-inline-end":
			return [["margin-right", value]];
		case "border": {
			const [w, s, c] = value.split(/\s+/);
			return [
				...boxSides("border", w, "-width"),
				...boxSides("border", s, "-style"),
				...boxSides("border", c, "-color"),
			];
		}
		case "font": {
			// font: <size>[/<line-height>] <family>; the other font longhands reset to initial.
			const m = value.match(/^(\S+?)(?:\/(\S+))?\s+(.+)$/);
			if (!m) throw new Error(`font: ${value}`);
			return [
				["font-style", "normal"],
				["font-variant", "normal"],
				["font-weight", "normal"],
				["font-size", m[1]],
				["line-height", m[2] ?? "normal"],
				["font-family", m[3]],
			];
		}
		case "background":
			return [["background-color", value]];
		default:
			return [[prop, value]];
	}
}

export function parseSelector(text: string): Selector {
	const compounds = text
		.trim()
		.split(/\s+/)
		.map((part): Compound => {
			const c: Compound = { ids: [], classes: [] };
			for (const m of part.matchAll(/([#.]?)([A-Za-z0-9_-]+)/g)) {
				if (m[1] === "#") c.ids.push(m[2]);
				else if (m[1] === ".") c.classes.push(m[2]);
				else c.tag = m[2].toLowerCase();
			}
			return c;
		});
	const spec: [number, number, number] = [0, 0, 0];
	for (const c of compounds) {
		spec[0] += c.ids.length;
		spec[1] += c.classes.length;
		spec[2] += c.tag ? 1 : 0;
	}
	return { text: text.trim(), compounds, specificity: spec };
}

/** Parses a flat style sheet (no at-rules, no comments). */
export function parseSheet(css: string, origin: Origin, orderBase = 0): Rule[] {
	const rules: Rule[] = [];
	for (const m of css.matchAll(/([^{}]+)\{([^}]*)\}/g)) {
		const selectorText = m[1].trim();
		const written = m[2].trim();
		const decls: [string, string][] = [];
		for (const d of written.split(";")) {
			const i = d.indexOf(":");
			if (i < 0) continue;
			decls.push(...expand(d.slice(0, i).trim(), d.slice(i + 1).trim()));
		}
		rules.push({
			origin,
			order: orderBase + rules.length,
			selectorText,
			selectors: selectorText.split(",").map(parseSelector),
			decls,
			written,
		});
	}
	return rules;
}

export type BucketKind = "id" | "class" | "tag" | "universal";

export interface BucketEntry {
	rule: Rule;
	selector: Selector;
	kind: BucketKind;
	key: string;
}

/** Files every selector under its rightmost compound, as RuleSet::FindBestRuleSetAndAdd does. */
export function buildRuleSet(rules: Rule[]): BucketEntry[] {
	const out: BucketEntry[] = [];
	for (const rule of rules)
		for (const selector of rule.selectors) {
			const last = selector.compounds[selector.compounds.length - 1];
			if (last.ids.length)
				out.push({ rule, selector, kind: "id", key: last.ids[0] });
			else if (last.classes.length)
				out.push({ rule, selector, kind: "class", key: last.classes[0] });
			else if (last.tag)
				out.push({ rule, selector, kind: "tag", key: last.tag });
			else out.push({ rule, selector, kind: "universal", key: "*" });
		}
	return out;
}

const attr = (n: DomNode, k: string) => n.attrs.find(([a]) => a === k)?.[1];
const classesOf = (n: DomNode) =>
	(attr(n, "class") ?? "").split(/\s+/).filter(Boolean);

function matchesCompound(c: Compound, n: DomNode): boolean {
	if (n.type !== "element") return false;
	if (c.tag && c.tag !== n.name) return false;
	if (c.ids.some((id) => attr(n, "id") !== id)) return false;
	const cl = classesOf(n);
	return c.classes.every((x) => cl.includes(x));
}

export interface MatchTrace {
	/** One line per check, right to left. */
	lines: string[];
	matched: boolean;
}

/** Right-to-left matching with a descendant combinator walking up the ancestors. */
export function matchSelector(
	sel: Selector,
	el: DomNode,
	label: (n: DomNode) => string,
): MatchTrace {
	const lines: string[] = [];
	const cs = sel.compounds;
	const text = (c: Compound) =>
		`${c.tag ?? ""}${c.ids.map((i) => `#${i}`).join("")}${c.classes.map((x) => `.${x}`).join("")}`;
	if (!matchesCompound(cs[cs.length - 1], el)) {
		lines.push(`${text(cs[cs.length - 1])} vs ${label(el)}: no`);
		return { lines, matched: false };
	}
	lines.push(`${text(cs[cs.length - 1])} vs ${label(el)}: yes`);
	let at: DomNode | undefined = el;
	for (let i = cs.length - 2; i >= 0; i--) {
		at = at?.parent;
		let found = false;
		while (at && at.type === "element") {
			const ok = matchesCompound(cs[i], at);
			lines.push(
				`  ancestor ${label(at)} vs ${text(cs[i])}: ${ok ? "yes" : "no"}`,
			);
			if (ok) {
				found = true;
				break;
			}
			at = at.parent;
		}
		if (!found) return { lines, matched: false };
	}
	return { lines, matched: true };
}

export interface Declaration {
	prop: string;
	value: string;
	rule: Rule;
	selector: Selector;
	/** Lost the cascade to a later entry for the same property. */
	overridden: boolean;
}

export interface ElementStyle {
	node: DomNode;
	/** Buckets probed for this element and the entries found there. */
	candidates: { entry: BucketEntry; trace: MatchTrace }[];
	/** Matched declarations in cascade order (lowest priority first). */
	cascade: Declaration[];
	/** Computed value and where it came from, per property. */
	computed: Record<
		string,
		{
			value: string;
			source: "cascade" | "inherited" | "initial";
			specified?: string;
		}
	>;
}

const px = (v: string) => Number.parseFloat(v);

function hexToRgb(v: string): string {
	let h = v.slice(1);
	if (h.length === 3) h = [...h].map((c) => c + c).join("");
	const n = Number.parseInt(h, 16);
	return `rgb(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255})`;
}

/** Turns a specified value into a computed value. */
function computeValue(
	prop: string,
	v: string,
	fontSize: number,
	parentFontSize: number,
	color: string,
): string {
	if (v === "currentcolor") return color;
	if (v.startsWith("#")) return hexToRgb(v);
	if (prop === "font-weight")
		return v === "bold" ? "700" : v === "normal" ? "400" : v;
	if (v.endsWith("em")) {
		const base = prop === "font-size" ? parentFontSize : fontSize;
		return `${+(px(v) * base).toFixed(2)}px`;
	}
	if (v === "0") return "0px";
	return v;
}

export const REPORTED = [
	"display",
	"color",
	"font-family",
	"font-size",
	"font-weight",
	"line-height",
	"margin-top",
	"margin-bottom",
	"margin-left",
	"padding-top",
	"border-top-width",
	"border-top-style",
	"border-top-color",
	"width",
	"height",
	"background-color",
	"will-change",
];

const cmpSpec = (a: [number, number, number], b: [number, number, number]) =>
	a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/** Resolves style for every element of `doc` (document order). */
export function resolveStyles(
	doc: DomNode,
	authorCss: string,
	label: (n: DomNode) => string,
): { ruleSet: BucketEntry[]; styles: ElementStyle[] } {
	const ua = parseSheet(UA_CSS, "user-agent");
	const author = parseSheet(authorCss, "author", ua.length);
	const ruleSet = buildRuleSet([...ua, ...author]);
	const styles: ElementStyle[] = [];
	const byNode = new Map<DomNode, ElementStyle>();

	const visit = (n: DomNode) => {
		if (n.type === "element") {
			const keys = new Set<string>([
				...(attr(n, "id") ? [`id:${attr(n, "id")}`] : []),
				...classesOf(n).map((c) => `class:${c}`),
				`tag:${n.name}`,
				"universal:*",
			]);
			const candidates = ruleSet
				.filter((e) => keys.has(`${e.kind}:${e.key}`))
				.map((entry) => ({
					entry,
					trace: matchSelector(entry.selector, n, label),
				}));
			const matched = candidates
				.filter((c) => c.trace.matched)
				.map((c) => c.entry);
			const originRank = (o: Origin) => (o === "user-agent" ? 0 : 1);
			matched.sort(
				(a, b) =>
					originRank(a.rule.origin) - originRank(b.rule.origin) ||
					cmpSpec(a.selector.specificity, b.selector.specificity) ||
					a.rule.order - b.rule.order,
			);
			const cascade: Declaration[] = [];
			for (const e of matched)
				for (const [prop, value] of e.rule.decls)
					cascade.push({
						prop,
						value,
						rule: e.rule,
						selector: e.selector,
						overridden: false,
					});
			const winner = new Map<string, Declaration>();
			for (const d of cascade) {
				const prev = winner.get(d.prop);
				if (prev) prev.overridden = true;
				winner.set(d.prop, d);
			}
			const parent = n.parent && byNode.get(n.parent);
			const parentValue = (p: string) =>
				parent?.computed[p]?.value ?? computeInitial(p);
			const parentFontSize = px(parentValue("font-size"));
			const computed: ElementStyle["computed"] = {};
			const order = [
				"font-size",
				"color",
				...REPORTED.filter((p) => p !== "font-size" && p !== "color"),
			];
			for (const p of order) {
				const w = winner.get(p);
				const fs = px(computed["font-size"]?.value ?? parentValue("font-size"));
				const col = computed.color?.value ?? parentValue("color");
				if (w)
					computed[p] = {
						value: computeValue(p, w.value, fs, parentFontSize, col),
						source: "cascade",
						specified: w.value,
					};
				else if (INHERITED.has(p) && parent)
					computed[p] = { value: parentValue(p), source: "inherited" };
				else
					computed[p] = {
						value: computeValue(p, INITIAL[p], fs, parentFontSize, col),
						source: "initial",
					};
			}
			const st: ElementStyle = { node: n, candidates, cascade, computed };
			styles.push(st);
			byNode.set(n, st);
		}
		for (const c of n.children) visit(c);
	};
	const computeInitial = (p: string) => INITIAL[p];
	visit(doc);
	return { ruleSet, styles };
}
