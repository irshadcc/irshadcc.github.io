// The steps of one speculative round as HTML, for SpecRoundSteps.astro. The same code draws the
// figure at build time and again in the browser when the reader picks another round.
import {
	DRAFT,
	type Round,
	TARGET,
	VOCAB,
	acceptChance,
	before,
	playRound,
	residual,
} from "./speculative";

/** Three rounds after "on the". The coins are chosen so that each ends in a different way. */
export const SCENARIOS: { name: string; round: Round }[] = [
	{
		name: "Third draft fails",
		round: playRound(0, [1, 3, 0], [0.35, 0.6, 0.9], 0.5),
	},
	{
		name: "All drafts kept",
		round: playRound(0, [1, 3, 4], [0.35, 0.6, 0.2], 0.4),
	},
	{
		name: "First draft fails",
		round: playRound(0, [4, 0, 1], [0.8, 0.1, 0.5], 0.3),
	},
];

export type Phase =
	| { kind: "draft"; i: number }
	| { kind: "verify" }
	| { kind: "test"; i: number }
	| { kind: "extra" };

export function phases(r: Round): Phase[] {
	const k = r.drafts.length;
	const out: Phase[] = [];
	for (let i = 0; i < k; i++) out.push({ kind: "draft", i });
	out.push({ kind: "verify" });
	for (let i = 0; i < Math.min(k, r.accepted + 1); i++)
		out.push({ kind: "test", i });
	out.push({ kind: "extra" });
	return out;
}

const word = (w: number) => `“${VOCAB[w]}”`;
const n2 = (v: number) => v.toFixed(2);

function note(r: Round, ph: Phase): string {
	const k = r.drafts.length;
	if (ph.kind === "draft") {
		const prev = before(r, ph.i);
		return `The draft model reads ${word(prev)} and samples ${word(r.drafts[ph.i])}, which it gives a probability of ${n2(DRAFT[prev][r.drafts[ph.i]])}. It cannot know yet whether the target agrees.`;
	}
	if (ph.kind === "verify")
		return `One pass of the target model over the last word and the ${k} drafts. It returns the target’s distribution at all ${k + 1} positions at once.`;
	if (ph.kind === "test") {
		const prev = before(r, ph.i);
		const x = r.drafts[ph.i];
		const a = acceptChance(r, ph.i);
		const kept = ph.i < r.accepted;
		const ratio = `${n2(TARGET[prev][x])} / ${n2(DRAFT[prev][x])} = ${n2(TARGET[prev][x] / DRAFT[prev][x])}`;
		const rule =
			a >= 1
				? "The target likes this word at least as much as the draft model does, so it is always kept."
				: `The random number is ${n2(r.coins[ph.i])}, which is ${kept ? "below" : "above"} that, so the draft is ${kept ? "kept" : "rejected"}.`;
		const after =
			kept || ph.i === k - 1
				? ""
				: " The drafts after it followed a word that is now gone, so they are dropped too.";
		return `Draft ${ph.i + 1}, ${word(x)}: target / draft = ${ratio}. ${rule}${after}`;
	}
	const text = [...r.drafts.slice(0, r.accepted), r.extra]
		.map((w) => VOCAB[w])
		.join(" ");
	const how =
		r.accepted === k
			? `Every draft was kept, so the target’s last distribution gives a bonus word for free: ${word(r.extra)}.`
			: `The replacement comes from the part of the target’s distribution that the draft model did not cover (green): ${word(r.extra)}.`;
	return `${how} One target pass added ${r.accepted + 1} word${r.accepted ? "s" : ""}: “${text}”.`;
}

function card(r: Round, pos: number, step: number, all: Phase[]): string {
	const k = r.drafts.length;
	const ph = all[step];
	const verifyAt = k;
	const prev = before(r, pos);
	const drafted = pos < k && step >= pos;
	const known = step >= verifyAt;
	const testAt = verifyAt + 1 + pos;
	const tested = pos < k && pos <= r.accepted && step >= testAt;
	const kept = tested && pos < r.accepted;
	const failed = tested && pos === r.accepted;
	// Later cards lose their meaning once an earlier draft has failed.
	const dropped = pos > r.accepted && step >= verifyAt + 1 + r.accepted;
	const isExtra = ph.kind === "extra" && pos === r.accepted;
	const active =
		(ph.kind === "draft" && ph.i === pos) ||
		(ph.kind === "test" && ph.i === pos) ||
		ph.kind === "verify" ||
		isExtra;
	const open = pos === 0 || (pos <= k && step >= pos - 1);
	const p = TARGET[prev];
	const q = DRAFT[prev];
	const left = residual(p, q);
	const showQ = drafted && !(isExtra && pos < k);
	const rows = VOCAB.map((w, i) => {
		const isDraft = drafted && r.drafts[pos] === i;
		const picked = isExtra ? r.extra === i : isDraft;
		const bars = [
			known && open && !isExtra
				? `<i class="sr-p" style="width:${p[i] * 100}%"></i>`
				: "",
			showQ ? `<i class="sr-q" style="width:${q[i] * 100}%"></i>` : "",
			isExtra
				? `<i class="${pos < k ? "sr-left" : "sr-p"}" style="width:${(pos < k ? left[i] : p[i]) * 100}%"></i>`
				: "",
		].join("");
		return `<div class="sr-row${picked ? " picked" : ""}"><span>${w}</span><b>${bars}</b></div>`;
	}).join("");
	let foot = pos < k ? "waiting" : "bonus, if all are kept";
	if (drafted) foot = `draft: ${VOCAB[r.drafts[pos]]}`;
	if (kept) foot = `✓ ${VOCAB[r.drafts[pos]]} kept`;
	if (failed) foot = `✗ ${VOCAB[r.drafts[pos]]} rejected`;
	if (dropped) foot = "dropped";
	if (isExtra) foot = `${pos < k ? "replaced by" : "bonus:"} ${VOCAB[r.extra]}`;
	const cls = [
		"sr-card",
		active ? "active" : "",
		dropped ? "dropped" : "",
		kept || isExtra ? "kept" : "",
		failed && !isExtra ? "failed" : "",
	].join(" ");
	return `<div class="${cls}"><div class="sr-after">${open ? `after “${VOCAB[prev]}”` : "…"}</div>${rows}<div class="sr-foot">${foot}</div></div>`;
}

/** The target's KV cache: one slot per word it has read. */
function cache(r: Round, step: number, all: Phase[]): string {
	const k = r.drafts.length;
	const done = all[step].kind === "extra";
	const wrote = step >= k;
	const slot = (t: string, cls: string) =>
		`<span class="sr-slot ${cls}">${t}</span>`;
	const cells = [slot("… on", "ok"), slot("the", wrote ? "ok" : "")];
	for (let i = 0; i < k; i++) {
		let cls = "";
		if (wrote) cls = "maybe";
		if (done) cls = i < r.accepted ? "ok" : "stale";
		cells.push(slot(wrote ? VOCAB[r.drafts[i]] : " ", cls));
	}
	const say = done
		? r.accepted < k
			? `${k - r.accepted} stale, next round writes over ${k - r.accepted > 1 ? "them" : "it"}`
			: "all valid"
		: wrote
			? `${k} entries not sure yet`
			: "before the pass";
	return `<div class="sr-cache"><span class="sr-cap">Target’s KV cache</span>${cells.join("")}<span class="sr-cap">${say}</span></div>`;
}

export function drawRound(r: Round, step: number): string {
	const all = phases(r);
	const at = Math.max(0, Math.min(all.length - 1, step));
	const k = r.drafts.length;
	const cards = Array.from({ length: k + 1 }, (_, i) => card(r, i, at, all));
	return `<p class="sr-note">${note(r, all[at])}</p><div class="sr-cards">${cards.join("")}</div>${cache(r, at, all)}`;
}

export const phaseName = (p: Phase, r: Round): string =>
	p.kind === "draft"
		? `Draft ${p.i + 1}`
		: p.kind === "verify"
			? "Target pass"
			: p.kind === "test"
				? `Test ${p.i + 1}`
				: r.accepted === r.drafts.length
					? "Bonus"
					: "Replace";
