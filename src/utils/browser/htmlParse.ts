// A small HTML tokenizer and tree builder that follow the WHATWG parsing algorithm (and Blink's
// HTMLTokenizer / HTMLTreeBuilder, whose state names are used below) for the subset of HTML the
// post's example page needs: DOCTYPE, start / end tags with quoted attributes, text, RCDATA
// (<title>), RAWTEXT (<style>), script data (<script>, without the escape states) and the
// insertion modes initial → after after body. Character references and comments are not
// handled. Like Blink, a run of characters up to the next '<' is one character token.
//
// parse() returns one Step per token: the tokenizer states that produced it, the token, what
// the tree builder did with it, the insertion mode, the stack of open elements and a snapshot
// of the DOM. A </script> runs the script against a tiny DOM shim (getElementById +
// textContent), so the step after it shows the mutation the real page makes.
// Checked against parse5 7.3.0 and against the DOM Chrome 158 built for the same page.

export type TokenKind = "doctype" | "start" | "end" | "chars" | "eof";

export interface Token {
	kind: TokenKind;
	name?: string;
	attrs?: [string, string][];
	text?: string;
}

export interface DomNode {
	id: number;
	type: "document" | "doctype" | "element" | "text";
	name: string;
	attrs: [string, string][];
	text: string;
	children: DomNode[];
	parent?: DomNode;
}

export interface Step {
	/** Source offsets [from, to) consumed for this token. */
	from: number;
	to: number;
	states: string[];
	token: Token;
	modeBefore: string;
	modeAfter: string;
	/** What the tree builder did, plain text. */
	action: string;
	stack: string[];
	/** Serialized DOM: one line per node with depth and the node id. */
	dom: { depth: number; label: string; id: number }[];
	/** Node ids created or changed by this step. */
	touched: number[];
	/** Tokenizer state the tree builder switched to, if any. */
	switchedTo?: string;
}

const WS = /^[\t\n\f\r ]+$/;
const isWs = (c: string) =>
	c === " " || c === "\n" || c === "\t" || c === "\f" || c === "\r";
const isAlpha = (c: string) => /[A-Za-z]/.test(c);

/** Tokenizer: call next() repeatedly; the tree builder may change `state` between tokens. */
class Tokenizer {
	pos = 0;
	state = "Data";
	/** Tag name the RAWTEXT / RCDATA / script-data end tag must match. */
	lastStartTag = "";
	visited: string[] = [];
	private src: string;
	constructor(src: string) {
		this.src = src;
	}

	private go(s: string) {
		this.state = s;
		if (this.visited[this.visited.length - 1] !== s) this.visited.push(s);
	}

	next(): Token {
		const s = this.src;
		this.visited = [this.state];
		// Text-like states: read up to a matching end tag.
		if (
			this.state === "RCDATA" ||
			this.state === "RAWTEXT" ||
			this.state === "ScriptData"
		) {
			const prefix = this.state;
			const start = this.pos;
			const close = `</${this.lastStartTag}`;
			let i = start;
			while (i < s.length) {
				if (s[i] === "<") {
					if (s.slice(i, i + close.length).toLowerCase() === close) {
						const after = s[i + close.length];
						if (after === ">" || isWs(after) || after === "/") break;
					}
				}
				i++;
			}
			if (i > start) {
				this.pos = i;
				return { kind: "chars", text: s.slice(start, i) };
			}
			// At the end tag: walk the end-tag states for this text kind.
			this.go(`${prefix}LessThanSign`);
			this.go(`${prefix}EndTagOpen`);
			this.go(`${prefix}EndTagName`);
			this.pos = i + close.length;
			while (s[this.pos] !== ">") this.pos++;
			this.pos++;
			this.go("Data");
			return { kind: "end", name: this.lastStartTag };
		}
		if (this.pos >= s.length) return { kind: "eof" };
		if (s[this.pos] !== "<") {
			const start = this.pos;
			while (this.pos < s.length && s[this.pos] !== "<") this.pos++;
			return { kind: "chars", text: s.slice(start, this.pos) };
		}
		// '<'
		this.pos++;
		this.go("TagOpen");
		let c = s[this.pos];
		if (c === "!") {
			this.go("MarkupDeclarationOpen");
			this.pos++;
			if (s.slice(this.pos, this.pos + 7).toUpperCase() !== "DOCTYPE")
				throw new Error("only DOCTYPE declarations are supported");
			this.pos += 7;
			this.go("DOCTYPE");
			while (isWs(s[this.pos])) this.pos++;
			this.go("BeforeDOCTYPEName");
			let name = "";
			this.go("DOCTYPEName");
			while (s[this.pos] !== ">" && !isWs(s[this.pos]))
				name += s[this.pos++].toLowerCase();
			while (s[this.pos] !== ">") this.pos++;
			this.pos++;
			this.go("Data");
			return { kind: "doctype", name };
		}
		let end = false;
		if (c === "/") {
			end = true;
			this.pos++;
			this.go("EndTagOpen");
			c = s[this.pos];
		}
		if (!isAlpha(c)) throw new Error(`unsupported markup at ${this.pos}`);
		this.go("TagName");
		let name = "";
		while (!isWs(s[this.pos]) && s[this.pos] !== ">" && s[this.pos] !== "/")
			name += s[this.pos++].toLowerCase();
		const attrs: [string, string][] = [];
		for (;;) {
			c = s[this.pos];
			if (c === ">") {
				this.pos++;
				this.go("Data");
				break;
			}
			if (c === "/") {
				this.go("SelfClosingStartTag");
				this.pos++;
				continue;
			}
			if (isWs(c)) {
				this.go("BeforeAttributeName");
				this.pos++;
				continue;
			}
			this.go("AttributeName");
			let an = "";
			while (!isWs(s[this.pos]) && s[this.pos] !== "=" && s[this.pos] !== ">")
				an += s[this.pos++].toLowerCase();
			let av = "";
			if (s[this.pos] === "=") {
				this.go("BeforeAttributeValue");
				this.pos++;
				const q = s[this.pos];
				if (q === '"' || q === "'") {
					this.go(
						q === '"'
							? "AttributeValueDoubleQuoted"
							: "AttributeValueSingleQuoted",
					);
					this.pos++;
					while (s[this.pos] !== q) av += s[this.pos++];
					this.pos++;
					this.go("AfterAttributeValueQuoted");
				} else {
					this.go("AttributeValueUnquoted");
					while (!isWs(s[this.pos]) && s[this.pos] !== ">") av += s[this.pos++];
				}
			}
			attrs.push([an, av]);
		}
		return end ? { kind: "end", name } : { kind: "start", name, attrs };
	}
}

const SPECIAL_CLOSE_P = new Set([
	"div",
	"p",
	"h1",
	"h2",
	"h3",
	"h4",
	"h5",
	"h6",
]);
const IMPLIED_END = new Set([
	"p",
	"li",
	"dd",
	"dt",
	"option",
	"optgroup",
	"rb",
	"rp",
	"rt",
	"rtc",
]);

export interface ParseResult {
	steps: Step[];
	document: DomNode;
}

/** Runs the parser over `src`. `runScript` executes a script's text against the document. */
export function parse(
	src: string,
	runScript: (text: string, doc: DomNode) => number[] = runScriptWithShim,
): ParseResult {
	let nextId = 0;
	const make = (
		type: DomNode["type"],
		name: string,
		attrs: [string, string][] = [],
		text = "",
	): DomNode => ({ id: nextId++, type, name, attrs, text, children: [] });
	const document = make("document", "#document");
	const tok = new Tokenizer(src);
	const stack: DomNode[] = [];
	let mode = "initial";
	let originalMode = "";
	const steps: Step[] = [];

	const current = () => stack[stack.length - 1];
	const append = (parent: DomNode, n: DomNode) => {
		n.parent = parent;
		parent.children.push(n);
		return n;
	};
	const insertText = (text: string, touched: number[]) => {
		const parent = current();
		const last = parent.children[parent.children.length - 1];
		if (last && last.type === "text") {
			last.text += text;
			touched.push(last.id);
		} else touched.push(append(parent, make("text", "#text", [], text)).id);
	};
	const insertElement = (t: Token, touched: number[]) => {
		const el = append(
			current(),
			make("element", t.name as string, t.attrs ?? []),
		);
		stack.push(el);
		touched.push(el.id);
		return el;
	};
	const inScope = (name: string) => {
		for (let i = stack.length - 1; i >= 0; i--) {
			if (stack[i].name === name) return true;
			if (
				[
					"html",
					"table",
					"td",
					"th",
					"caption",
					"marquee",
					"object",
					"applet",
					"template",
					"button",
				].includes(stack[i].name)
			)
				return false;
		}
		return false;
	};
	const popUntil = (name: string) => {
		while (stack.length && stack.pop()?.name !== name) {}
	};
	const closeP = () => {
		while (IMPLIED_END.has(current().name) && current().name !== "p")
			stack.pop();
		popUntil("p");
	};

	for (;;) {
		const from = tok.pos;
		const t = tok.next();
		const states = tok.visited.slice();
		const modeBefore = mode;
		const touched: number[] = [];
		let action = "";
		let switchedTo: string | undefined;
		const process = (m: string): void => {
			const ws = t.kind === "chars" && WS.test(t.text as string);
			switch (m) {
				case "initial":
					if (ws) action = "whitespace ignored";
					else if (t.kind === "doctype") {
						touched.push(
							append(document, make("doctype", t.name as string)).id,
						);
						action = "append DocumentType node; no-quirks mode";
						mode = "before html";
					} else throw new Error("expected DOCTYPE");
					return;
				case "before html":
					if (ws) action = "whitespace ignored";
					else if (t.kind === "start" && t.name === "html") {
						const el = append(document, make("element", "html", t.attrs));
						stack.push(el);
						touched.push(el.id);
						action = "create <html>, push it";
						mode = "before head";
					} else throw new Error("unsupported token before html");
					return;
				case "before head":
					if (ws) action = "whitespace ignored";
					else if (t.kind === "start" && t.name === "head") {
						insertElement(t, touched);
						action = "insert <head>, set head element pointer";
						mode = "in head";
					} else throw new Error("unsupported token before head");
					return;
				case "in head":
					if (ws) {
						insertText(t.text as string, touched);
						action = "insert whitespace text";
					} else if (
						t.kind === "start" &&
						(t.name === "title" || t.name === "style" || t.name === "script")
					) {
						insertElement(t, touched);
						switchedTo =
							t.name === "title"
								? "RCDATA"
								: t.name === "style"
									? "RAWTEXT"
									: "ScriptData";
						tok.state = switchedTo;
						tok.lastStartTag = t.name as string;
						originalMode = mode;
						mode = "text";
						action = `insert <${t.name}>, switch tokenizer to ${switchedTo}, remember "${originalMode}"`;
					} else if (t.kind === "end" && t.name === "head") {
						stack.pop();
						action = "pop <head>";
						mode = "after head";
					} else
						throw new Error(`unsupported token in head: ${JSON.stringify(t)}`);
					return;
				case "text":
					if (t.kind === "chars") {
						insertText(t.text as string, touched);
						action = "insert text";
					} else if (t.kind === "end" && t.name === "script") {
						const el = current();
						stack.pop();
						mode = originalMode;
						const changed = runScript(el.children[0]?.text ?? "", document);
						touched.push(...changed);
						action = `pop <script>; parser pauses and V8 runs the script${changed.length ? " (it changes the DOM)" : ""}`;
					} else if (t.kind === "end") {
						stack.pop();
						mode = originalMode;
						action = `pop <${t.name}>, return to "${mode}"`;
					}
					return;
				case "after head":
					if (ws) {
						insertText(t.text as string, touched);
						action = "insert whitespace text (into <html>)";
					} else if (t.kind === "start" && t.name === "body") {
						insertElement(t, touched);
						action = "insert <body>, frameset-ok = not ok";
						mode = "in body";
					} else throw new Error("unsupported token after head");
					return;
				case "in body":
					if (t.kind === "chars") {
						insertText(t.text as string, touched);
						action = ws
							? "insert whitespace text"
							: "reconstruct active formatting elements (none), insert text";
					} else if (
						t.kind === "start" &&
						SPECIAL_CLOSE_P.has(t.name as string)
					) {
						const closed = inScope("p");
						if (closed) closeP();
						insertElement(t, touched);
						action = `${closed ? "close the open <p>, then " : ""}insert <${t.name}>`;
					} else if (t.kind === "start" && t.name === "script") {
						process("in head");
						return;
					} else if (t.kind === "start") {
						insertElement(t, touched);
						action = `insert <${t.name}> (any other start tag)`;
					} else if (t.kind === "end" && t.name === "body") {
						action = "body stays on the stack; switch mode";
						mode = "after body";
					} else if (t.kind === "end" && t.name === "p") {
						closeP();
						action = "generate implied end tags, pop up to <p>";
					} else if (
						t.kind === "end" &&
						SPECIAL_CLOSE_P.has(t.name as string)
					) {
						while (IMPLIED_END.has(current().name)) stack.pop();
						popUntil(t.name as string);
						action = `generate implied end tags, pop up to <${t.name}>`;
					} else if (t.kind === "end") {
						popUntil(t.name as string);
						action = `pop up to <${t.name}> (any other end tag)`;
					} else if (t.kind === "eof") {
						action = "stop parsing";
					} else throw new Error("unsupported token in body");
					return;
				case "after body":
					if (ws) {
						process("in body");
						action += ' (using "in body" rules)';
					} else if (t.kind === "end" && t.name === "html") {
						action = "switch mode";
						mode = "after after body";
					} else if (t.kind === "eof") action = "stop parsing";
					else throw new Error("unsupported token after body");
					return;
				case "after after body":
					if (ws) {
						process("in body");
						action += ' (using "in body" rules)';
					} else if (t.kind === "eof") {
						action = "stop parsing: pop everything, fire DOMContentLoaded";
					} else throw new Error("unsupported token after after body");
					return;
			}
		};
		process(mode);
		steps.push({
			from,
			to: tok.pos,
			states,
			token: t,
			modeBefore,
			modeAfter: mode,
			action,
			stack: stack.map((n) => n.name),
			dom: serialize(document),
			touched,
			switchedTo,
		});
		if (t.kind === "eof") {
			stack.length = 0;
			break;
		}
	}
	return { steps, document };
}

export function nodeLabel(n: DomNode): string {
	if (n.type === "document") return "#document";
	if (n.type === "doctype") return `<!DOCTYPE ${n.name}>`;
	if (n.type === "text") {
		const t = n.text.length > 24 ? `${n.text.slice(0, 22)}…` : n.text;
		return `"${t.replace(/\n/g, "⏎")}"`;
	}
	return `<${n.name}${n.attrs.map(([k, v]) => ` ${k}="${v}"`).join("")}>`;
}

export function serialize(
	doc: DomNode,
): { depth: number; label: string; id: number }[] {
	const out: { depth: number; label: string; id: number }[] = [];
	const walk = (n: DomNode, d: number) => {
		out.push({ depth: d, label: nodeLabel(n), id: n.id });
		for (const c of n.children) walk(c, d + 1);
	};
	walk(doc, 0);
	return out;
}

export function allNodes(doc: DomNode): DomNode[] {
	const out: DomNode[] = [];
	const walk = (n: DomNode) => {
		out.push(n);
		for (const c of n.children) walk(c);
	};
	walk(doc);
	return out;
}

/** Runs a classic script with a minimal DOM: document.getElementById and textContent. */
export function runScriptWithShim(text: string, doc: DomNode): number[] {
	const changed: number[] = [];
	const wrap = (n: DomNode) => ({
		set textContent(v: unknown) {
			const t: DomNode = {
				id: 1000 + n.id,
				type: "text",
				name: "#text",
				attrs: [],
				text: String(v),
				children: [],
				parent: n,
			};
			n.children = [t];
			changed.push(n.id, t.id);
		},
	});
	const shim = {
		getElementById(id: string) {
			const n = allNodes(doc).find((x) =>
				x.attrs.some(([k, v]) => k === "id" && v === id),
			);
			return n ? wrap(n) : null;
		},
	};
	new Function("document", text)(shim);
	return changed;
}
