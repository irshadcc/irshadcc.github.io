// Logic of TwoStepWiring.astro: nine ways to wire a small transformer that must combine two
// facts, what each wiring lacks, and the accuracy measured for it (weightsFigures.json, wiring).
import data from "./weightsFigures.json";

export interface Wiring {
	/** The upper layers are the lower layers, used a second time. */
	share: boolean;
	/** Single facts must be answered after half of the layers. */
	early: boolean;
	/** An entity has the same vector as an answer and as part of a question. */
	code: boolean;
	/** The network writes the middle answer as a word before it goes on. */
	writes: boolean;
}

/** Mean, lowest and highest accuracy over the networks trained for one wiring. */
export type Range = [mean: number, low: number, high: number];

export interface Measured extends Wiring {
	runs: number;
	fresh: Range;
	first: Range;
	second: Range;
	both: Range;
}

export const KINDS: [
	key: "fresh" | "first" | "second" | "both",
	label: string,
][] = [
	["fresh", "New combination"],
	["first", "First fact isolated"],
	["second", "Second fact isolated"],
	["both", "Both facts isolated"],
];

export const measured = data.wiring as unknown as Measured[];

/** The measured row for a wiring. Writing was tested on the plain wiring, so it wins. */
export function lookUp(w: Wiring): Measured {
	const row = measured.find((m) =>
		w.writes
			? m.writes
			: !m.writes &&
				m.share === w.share &&
				m.early === w.early &&
				m.code === w.code,
	);
	if (!row) throw new Error("no network was trained for this wiring");
	return row;
}

/** What the reading formula says about a wiring, in one or two sentences. */
export function explain(w: Wiring): string {
	if (w.writes)
		return "The wiring is the plain one. But the written middle answer goes back in as a fresh word, at the first layer, so the second lookup is an ordinary single fact.";
	const key = `${Number(w.share)}${Number(w.early)}${Number(w.code)}`;
	return {
		"000":
			"The upper layers store only the facts that training used as a second step, so an isolated second fact is missing there. An isolated first fact is answered too late to be asked with.",
		"100":
			"One memory holds every fact, but the middle answer comes late and in the answer code, so the second lookup asks the wrong question.",
		"010":
			"The middle answer is ready in time, which rescues most isolated first facts. The upper layers are still a second memory, and an isolated second fact was never stored in it.",
		"001":
			"Answers look like questions, but the middle answer comes late, and the upper layers are a second memory.",
		"011":
			"The middle answer is ready in time and in the right code, so isolated first facts work. The upper layers are still a second memory, and an isolated second fact was never stored in it.",
		"101":
			"One memory holds every fact, but nothing makes the network finish the first lookup halfway, so the middle answer is often not ready.",
		"110":
			"One memory holds every fact, and the middle answer is ready in time. But it is written in the answer code, and the memory was stored under the question code.",
		"111":
			"The second lookup reads the same memory, in time, with a question in the right code. Nothing is missing.",
	}[key] as string;
}
