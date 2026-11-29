// Exact 64-bit SoftMMU TLB lookup arithmetic matching QEMU's accel/tcg/cputlb.c
// (4 KiB guest pages, TARGET_PAGE_BITS = 12, 256-entry fast TLB, 32-byte CPUTLBEntry).
// Used by SoftMmuSteps.astro and verified with a Node script.

export const TARGET_PAGE_BITS = 12n;
export const TARGET_PAGE_SIZE = 1n << TARGET_PAGE_BITS; // 0x1000 (4096)
export const TARGET_PAGE_MASK = ~0xfffn & ((1n << 64n) - 1n);
export const CPU_TLB_ENTRY_BITS = 5n; // sizeof(CPUTLBEntry) = 32 bytes
export const TLB_N_ENTRIES = 256n;
export const TLB_FAST_MASK = (TLB_N_ENTRIES - 1n) << CPU_TLB_ENTRY_BITS; // 0x1fe0

// SoftMMU low-bit flags stored inside addr_read / addr_write (include/exec/tlb-flags.h).
export const TLB_MMIO = 1n << 4n; // 0x010
export const TLB_INVALID_MASK = 1n << 6n; // 0x040
export const TLB_NOTDIRTY = 1n << 7n; // 0x080

const MASK64 = (1n << 64n) - 1n;

export interface SoftMmuScenario {
	id: string;
	label: string;
	access: "load" | "store";
	gva: bigint;
	gpa: bigint;
	ramHostBase: bigint | null;
	/** Initial TLB entry state before the access. */
	entryAddrRead: bigint;
	entryAddrWrite: bigint;
	entryAddend: bigint;
	/** What happens on this access. */
	outcome: "fast-hit" | "miss-fill" | "notdirty-trap" | "mmio-slow";
	opsName?: string;
	summary: string;
	steps: string[];
}

export interface SoftMmuEvaluation {
	scenario: SoftMmuScenario;
	gvaPage: bigint;
	pageOffset: bigint;
	tlbIndex: number;
	byteOffsetInTable: bigint;
	comparedField: "addr_read" | "addr_write";
	comparedValue: bigint;
	flagsSet: string[];
	fastPathHit: boolean;
	computedHva: bigint | null;
	expectedHva: bigint | null;
	verified: boolean;
}

export function fmt64(v: bigint): string {
	const hex = (v & MASK64).toString(16).padStart(16, "0");
	return `0x${hex.slice(0, 4)}_${hex.slice(4, 8)}_${hex.slice(8, 12)}_${hex.slice(12)}`;
}

export function fmt32(v: bigint): string {
	const hex = (v & 0xffff_ffffn).toString(16).padStart(8, "0");
	return `0x${hex.slice(0, 4)}_${hex.slice(4)}`;
}

/**
 * Exact QEMU addend formula (cputlb.c: tlb_set_page_full):
 *   addend = (HVA_page - GVA_page) mod 2^64
 * So at runtime: (GVA + addend) mod 2^64 == HVA_page + page_offset == HVA.
 */
export function computeAddend(hvaPage: bigint, gvaPage: bigint): bigint {
	return (hvaPage - gvaPage) & MASK64;
}

export function computeTlbIndex(gva: bigint): {
	index: number;
	byteOffset: bigint;
} {
	// Byte offset in table: ((gva >> (TARGET_PAGE_BITS - CPU_TLB_ENTRY_BITS)) & mask)
	const shift = TARGET_PAGE_BITS - CPU_TLB_ENTRY_BITS; // 7
	const byteOffset = (gva >> shift) & TLB_FAST_MASK;
	const index = Number(byteOffset >> CPU_TLB_ENTRY_BITS);
	return { index, byteOffset };
}

export function decodeFlags(tag: bigint): string[] {
	const low = tag & 0xfffn;
	const flags: string[] = [];
	if (low & TLB_MMIO) flags.push("TLB_MMIO (0x10)");
	if (low & TLB_INVALID_MASK) flags.push("TLB_INVALID_MASK (0x40)");
	if (low & TLB_NOTDIRTY) flags.push("TLB_NOTDIRTY (0x80)");
	return flags;
}

export function evaluateScenario(s: SoftMmuScenario): SoftMmuEvaluation {
	const gvaPage = s.gva & TARGET_PAGE_MASK;
	const pageOffset = s.gva & 0xfffn;
	const { index: tlbIndex, byteOffset: byteOffsetInTable } = computeTlbIndex(
		s.gva,
	);
	const comparedField = s.access === "load" ? "addr_read" : "addr_write";
	const comparedValue =
		s.access === "load" ? s.entryAddrRead : s.entryAddrWrite;
	const fastPathHit = comparedValue === gvaPage;
	const flagsSet = decodeFlags(comparedValue);

	let computedHva: bigint | null = null;
	let expectedHva: bigint | null = null;
	if (s.ramHostBase !== null) {
		expectedHva = (s.ramHostBase + s.gpa) & MASK64;
		if (fastPathHit) {
			computedHva = (s.gva + s.entryAddend) & MASK64;
		} else {
			// Slow path computes HVA via guest page walk -> FlatView -> RAMBlock, then refills addend.
			const refilledAddend = computeAddend(
				expectedHva & TARGET_PAGE_MASK,
				gvaPage,
			);
			computedHva = (s.gva + refilledAddend) & MASK64;
		}
	}

	const verified =
		s.ramHostBase === null
			? !fastPathHit && computedHva === null
			: computedHva === expectedHva;

	return {
		scenario: s,
		gvaPage,
		pageOffset,
		tlbIndex,
		byteOffsetInTable,
		comparedField,
		comparedValue,
		flagsSet,
		fastPathHit,
		computedHva,
		expectedHva,
		verified,
	};
}

const RAM_BASE = 0x7f10_0000_0000n;

// Concrete worked examples computed cleanly with BigInt:
const GVA_RAM_HIT = 0xffff_8000_0020_3148n;
const GPA_RAM_HIT = 0x0000_0000_1040_3148n;
const ADDEND_RAM_HIT = computeAddend(
	(RAM_BASE + GPA_RAM_HIT) & TARGET_PAGE_MASK,
	GVA_RAM_HIT & TARGET_PAGE_MASK,
);

const GVA_MISS = 0xffff_8000_0021_9080n;
const GPA_MISS = 0x0000_0000_1800_9080n;

const GVA_DIRTY = 0xffff_8000_0020_3148n;
const GPA_DIRTY = 0x0000_0000_1040_3148n;

const GVA_MMIO = 0xffff_8000_4000_0040n;
const GPA_MMIO = 0x0000_0000_4000_0040n;

export const SOFTMMU_SCENARIOS: SoftMmuScenario[] = [
	{
		id: "ram-hit",
		label: "1. RAM load (TLB hit)",
		access: "load",
		gva: GVA_RAM_HIT,
		gpa: GPA_RAM_HIT,
		ramHostBase: RAM_BASE,
		entryAddrRead: GVA_RAM_HIT & TARGET_PAGE_MASK,
		entryAddrWrite: (GVA_RAM_HIT & TARGET_PAGE_MASK) | TLB_NOTDIRTY,
		entryAddend: ADDEND_RAM_HIT,
		outcome: "fast-hit",
		summary:
			"Fast path inside JIT code: <code>addr_read == (GVA &amp; ~0xfff)</code> with zero flag bits set. One 64-bit addition <code>GVA + addend</code> yields the exact Host Virtual Address without leaving generated host code.",
		steps: [
			"Extract TLB byte offset: ((GVA >> 7) & 0x1fe0) -> entry index 3 (offset 0x0060 in table).",
			"Compare (GVA & ~0xfff) = 0xffff_8000_0020_3000 against entry.addr_read -> exact match!",
			"Add GVA + entry.addend (mod 2^64) = 0x7f10_1040_3148.",
			"Execute native host load [0x7f10_1040_3148] directly inside code_gen_buffer.",
		],
	},
	{
		id: "ram-miss",
		label: "2. RAM load (TLB miss)",
		access: "load",
		gva: GVA_MISS,
		gpa: GPA_MISS,
		ramHostBase: RAM_BASE,
		entryAddrRead: 0xffff_8000_0011_9000n | TLB_INVALID_MASK,
		entryAddrWrite: 0xffff_8000_0011_9000n | TLB_INVALID_MASK,
		entryAddend: 0n,
		outcome: "miss-fill",
		summary:
			"Fast-path compare fails (different tag and <code>TLB_INVALID_MASK</code> set). JIT jumps to <code>load_helper()</code> -> <code>tlb_fill()</code>, which walks the guest page tables, resolves the GPA in the <code>FlatView</code>, and calls <code>tlb_set_page()</code> to cache the new <code>addend</code>.",
		steps: [
			"Index entry 25 (0x19): entry.addr_read holds stale tag + TLB_INVALID_MASK -> compare fails.",
			"Branch out-of-line to C slow path: load_helper() -> tlb_fill() in accel/tcg/cputlb.c.",
			"Target MMU walks guest page tables: GVA 0xffff_8000_0021_9080 -> GPA 0x0000_0000_1800_9080.",
			"address_space_translate() resolves GPA to pc.ram -> HVA 0x7f10_1800_9080; tlb_set_page() fills entry 25 for future hits.",
		],
	},
	{
		id: "notdirty-write",
		label: "3. Clean RAM store (TLB_NOTDIRTY)",
		access: "store",
		gva: GVA_DIRTY,
		gpa: GPA_DIRTY,
		ramHostBase: RAM_BASE,
		entryAddrRead: GVA_DIRTY & TARGET_PAGE_MASK,
		entryAddrWrite: (GVA_DIRTY & TARGET_PAGE_MASK) | TLB_NOTDIRTY,
		entryAddend: ADDEND_RAM_HIT,
		outcome: "notdirty-trap",
		summary:
			"The page is valid RAM, but <code>addr_write</code> has <code>TLB_NOTDIRTY (0x80)</code> set in its low bits (needed for live migration dirty-page tracking or detecting writes to translated code pages). The single compare catches it for free and enters the slow path once to mark the page dirty and clear the bit.",
		steps: [
			"Index entry 3: (GVA & ~0xfff) = 0xffff_8000_0020_3000, but entry.addr_write = ..._3080 (TLB_NOTDIRTY).",
			"Fast-path compare fails without any extra branch! Control jumps to store_helper().",
			"cputlb.c marks the physical RAM page dirty (and invalidates any TBs if the page held guest code).",
			"Clears TLB_NOTDIRTY in entry.addr_write so every subsequent store to this page hits the fast path.",
		],
	},
	{
		id: "mmio-write",
		label: "4. Device MMIO store (TLB_MMIO)",
		access: "store",
		gva: GVA_MMIO,
		gpa: GPA_MMIO,
		ramHostBase: null,
		entryAddrRead: (GVA_MMIO & TARGET_PAGE_MASK) | TLB_MMIO,
		entryAddrWrite: (GVA_MMIO & TARGET_PAGE_MASK) | TLB_MMIO,
		entryAddend: 0n,
		outcome: "mmio-slow",
		opsName: "virtio_pci_common_ops.write",
		summary:
			"A device register is not backed by host RAM, so <code>tlb_set_page()</code> stamps <code>TLB_MMIO (0x10)</code> into the low bits of <code>addr_read</code> and <code>addr_write</code>. Every access misses the fast path by design and calls the device model's C write callback under the BQL.",
		steps: [
			"Index entry 0: entry.addr_write = 0xffff_8000_4000_0010 (TLB_MMIO set in bit 4).",
			"Fast-path compare fails against 0xffff_8000_4000_0000 -> jumps to store_helper().",
			"Slow path sees TLB_MMIO, looks up the IOTLB MemoryRegionSection for GPA 0x4000_0040.",
			"Acquires BQL if required and calls memory_region_dispatch_write() -> virtio_pci_common_ops.write().",
		],
	},
];
