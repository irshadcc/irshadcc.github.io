// Port of QEMU's MemoryRegion tree flattening algorithm (system/memory.c:
// render_memory_region + flatview_insert + flatview_simplify) and
// address_space_translate() / KVM memslot derivation, used by FlatViewExplorer.astro.

export type RegionKind = "container" | "ram" | "rom" | "mmio" | "alias";

export interface MemoryRegionNode {
	id: string;
	name: string;
	kind: RegionKind;
	/** Offset inside parent container (bytes). */
	offset: number;
	/** Size in bytes. */
	size: number;
	/** Higher priority wins on overlap, matching memory_region_add_subregion_overlap(). */
	priority: number;
	/** Whether the region is currently enabled (memory_region_set_enabled). */
	enabled: boolean;
	/** Host virtual base address for RAM/ROM backing (symbolic 64-bit hex for display). */
	ramHostBase?: bigint;
	/** For alias regions: id of the target region and offset inside it. */
	aliasTarget?: string;
	aliasOffset?: number;
	/** Optional device callback name for MMIO regions. */
	opsName?: string;
	/** Child subregions (for containers). */
	children?: MemoryRegionNode[];
}

export interface FlatRange {
	/** Inclusive start GPA. */
	start: number;
	/** Exclusive end GPA (start + size). */
	end: number;
	size: number;
	regionId: string;
	regionName: string;
	kind: Exclude<RegionKind, "container" | "alias">;
	/** Offset within the target leaf MemoryRegion (offset_in_region). */
	offsetInRegion: number;
	/** True when this range came through an alias region. */
	viaAlias?: string;
	readonly: boolean;
	ramHostBase?: bigint;
	opsName?: string;
}

export interface KvmMemSlot {
	slot: number;
	guestPhysAddr: number;
	memorySize: number;
	userspaceAddr: bigint;
	readonly: boolean;
	regionName: string;
}

export interface LookupResult {
	gpa: number;
	matched: FlatRange | null;
	/** Offset inside the matched leaf MemoryRegion (xlat). */
	xlat: number;
	/** Host virtual address if backed by RAM/ROM. */
	hva: bigint | null;
	/** Dispatch target description. */
	dispatch: string;
}

export interface GpaProbe {
	label: string;
	gpa: number;
	desc: string;
}

/** Format a 32-bit guest physical address as 0xXXXX_XXXX. */
export function fmtGpa(addr: number): string {
	const hex = (addr >>> 0).toString(16).padStart(8, "0");
	return `0x${hex.slice(0, 4)}_${hex.slice(4)}`;
}

/** Format a 64-bit address as 0xXXXX_XXXX_XXXX_XXXX. */
export function fmtHex64(addr: bigint): string {
	const mask = (1n << 64n) - 1n;
	const hex = (addr & mask).toString(16).padStart(16, "0");
	return `0x${hex.slice(0, 4)}_${hex.slice(4, 8)}_${hex.slice(8, 12)}_${hex.slice(12)}`;
}

/** Format a byte count cleanly (KiB / MiB / GiB). */
export function fmtSize(bytes: number): string {
	if (bytes >= 1024 * 1024 * 1024 && bytes % (1024 * 1024 * 1024) === 0) {
		return `${bytes / (1024 * 1024 * 1024)} GiB`;
	}
	if (bytes >= 1024 * 1024 && bytes % (1024 * 1024) === 0) {
		return `${bytes / (1024 * 1024)} MiB`;
	}
	if (bytes >= 1024 && bytes % 1024 === 0) {
		return `${bytes / 1024} KiB`;
	}
	return `${bytes} B`;
}

function indexRegions(
	node: MemoryRegionNode,
	map: Map<string, MemoryRegionNode>,
): void {
	map.set(node.id, node);
	for (const child of node.children ?? []) {
		indexRegions(child, map);
	}
}

interface RawSpan {
	start: number;
	end: number;
	regionId: string;
	regionName: string;
	kind: Exclude<RegionKind, "container" | "alias">;
	offsetInRegion: number;
	viaAlias?: string;
	readonly: boolean;
	ramHostBase?: bigint;
	opsName?: string;
}

/**
 * Render a MemoryRegion subtree into an ordered list of highest-priority-first spans,
 * mirroring QEMU's render_memory_region() in system/memory.c:
 * subregions are sorted by descending priority, and each child clips against
 * already-claimed intervals (higher priority wins).
 */
function collectSpans(
	node: MemoryRegionNode,
	base: number,
	clipStart: number,
	clipEnd: number,
	byId: Map<string, MemoryRegionNode>,
	out: RawSpan[],
	viaAlias?: string,
): void {
	if (!node.enabled) return;
	const start = Math.max(base, clipStart);
	const end = Math.min(base + node.size, clipEnd);
	if (start >= end) return;

	if (node.kind === "alias" && node.aliasTarget) {
		const target = byId.get(node.aliasTarget);
		if (!target) return;
		const aliasOff = node.aliasOffset ?? 0;
		// Map target so that target[aliasOff] lands at `base`.
		collectSpans(
			target,
			base - aliasOff,
			start,
			end,
			byId,
			out,
			viaAlias ?? node.name,
		);
		return;
	}

	// Render children first in descending priority order (same order as QTAILQ in memory.c).
	const children = [...(node.children ?? [])].sort(
		(a, b) => b.priority - a.priority,
	);
	for (const child of children) {
		collectSpans(child, base + child.offset, start, end, byId, out, viaAlias);
	}

	if (node.kind !== "container") {
		out.push({
			start,
			end,
			regionId: node.id,
			regionName: node.name,
			kind: node.kind,
			offsetInRegion: start - base,
			viaAlias,
			readonly: node.kind === "rom",
			ramHostBase: node.ramHostBase,
			opsName: node.opsName,
		});
	}
}

/**
 * Insert a lower-priority candidate span into an already-disjoint sorted FlatRange[]
 * by carving out the gaps not covered by higher-priority ranges (flatview_insert).
 */
function insertCarvingGaps(ranges: FlatRange[], span: RawSpan): FlatRange[] {
	let cursor = span.start;
	const additions: FlatRange[] = [];

	for (const existing of ranges) {
		if (existing.end <= cursor) continue;
		if (existing.start >= span.end) break;

		if (cursor < existing.start) {
			const segEnd = Math.min(existing.start, span.end);
			additions.push({
				start: cursor,
				end: segEnd,
				size: segEnd - cursor,
				regionId: span.regionId,
				regionName: span.regionName,
				kind: span.kind,
				offsetInRegion: span.offsetInRegion + (cursor - span.start),
				viaAlias: span.viaAlias,
				readonly: span.readonly,
				ramHostBase: span.ramHostBase,
				opsName: span.opsName,
			});
		}
		cursor = Math.max(cursor, existing.end);
		if (cursor >= span.end) break;
	}

	if (cursor < span.end) {
		additions.push({
			start: cursor,
			end: span.end,
			size: span.end - cursor,
			regionId: span.regionId,
			regionName: span.regionName,
			kind: span.kind,
			offsetInRegion: span.offsetInRegion + (cursor - span.start),
			viaAlias: span.viaAlias,
			readonly: span.readonly,
			ramHostBase: span.ramHostBase,
			opsName: span.opsName,
		});
	}

	return [...ranges, ...additions].sort((a, b) => a.start - b.start);
}

/** Merge adjacent FlatRanges backed by contiguous offsets of the same MemoryRegion (flatview_simplify). */
function simplifyFlatView(ranges: FlatRange[]): FlatRange[] {
	const out: FlatRange[] = [];
	for (const r of ranges) {
		const prev = out[out.length - 1];
		if (
			prev &&
			prev.end === r.start &&
			prev.regionId === r.regionId &&
			prev.readonly === r.readonly &&
			prev.viaAlias === r.viaAlias &&
			prev.offsetInRegion + prev.size === r.offsetInRegion
		) {
			prev.end = r.end;
			prev.size += r.size;
		} else {
			out.push({ ...r });
		}
	}
	return out;
}

/** Flatten a MemoryRegion tree into a sorted, disjoint FlatView. */
export function flattenMemoryTree(root: MemoryRegionNode): FlatRange[] {
	const byId = new Map<string, MemoryRegionNode>();
	indexRegions(root, byId);
	const spans: RawSpan[] = [];
	collectSpans(root, 0, 0, root.size, byId, spans);
	let ranges: FlatRange[] = [];
	for (const span of spans) {
		ranges = insertCarvingGaps(ranges, span);
	}
	return simplifyFlatView(ranges);
}

/** Derive KVM memslots (KVM_SET_USER_MEMORY_REGION) from RAM/ROM FlatRanges. */
export function deriveKvmMemSlots(ranges: readonly FlatRange[]): KvmMemSlot[] {
	const slots: KvmMemSlot[] = [];
	let slot = 0;
	for (const r of ranges) {
		if ((r.kind === "ram" || r.kind === "rom") && r.ramHostBase !== undefined) {
			slots.push({
				slot: slot++,
				guestPhysAddr: r.start,
				memorySize: r.size,
				userspaceAddr: r.ramHostBase + BigInt(r.offsetInRegion),
				readonly: r.readonly,
				regionName: r.regionName,
			});
		}
	}
	return slots;
}

/** Look up a Guest Physical Address in a FlatView (address_space_translate). */
export function lookupGpa(
	ranges: readonly FlatRange[],
	gpa: number,
): LookupResult {
	for (const r of ranges) {
		if (gpa >= r.start && gpa < r.end) {
			const xlat = r.offsetInRegion + (gpa - r.start);
			const hva =
				r.ramHostBase !== undefined ? r.ramHostBase + BigInt(xlat) : null;
			const dispatch =
				r.kind === "mmio"
					? `memory_region_dispatch -> ${r.opsName ?? "mmio_ops"}`
					: `RAMBlock direct pointer (${r.readonly ? "read-only ROM" : "read/write RAM"})`;
			return { gpa, matched: r, xlat, hva, dispatch };
		}
	}
	return {
		gpa,
		matched: null,
		xlat: 0,
		hva: null,
		dispatch: "io_mem_unassigned (reads return ~0, writes ignored)",
	};
}

/**
 * Worked-example guest physical address space (2 GiB window, scaled down from a 4 GiB PC
 * layout so every address fits comfortably in 32-bit hex):
 * - system (container, 0x0000_0000 .. 0x8000_0000)
 *   - pc.ram (RAM, 0x0000_0000, size 2 GiB, prio 0, HVA base 0x7f10_0000_0000)
 *   - pci-hole (container, 0x4000_0000, size 256 MiB, prio 1)
 *     - virtio-blk-bar0 (MMIO, +0x0000_0000, size 16 KiB, prio 1)
 *     - uart-16550 (MMIO, +0x0001_0000, size 4 KiB, prio 1)
 *   - vga-alias (alias -> pc.ram + 0x000a_0000, mapped at 0x6000_0000, size 128 KiB, prio 1)
 *   - pc.bios (ROM, 0x7ff0_0000, size 1 MiB, prio 2, HVA base 0x7f20_0000_0000)
 */
export function buildDemoMemoryTree(toggles: {
	pciWindow: boolean;
	biosShadow: boolean;
	vgaAlias: boolean;
}): MemoryRegionNode {
	return {
		id: "system",
		name: "system",
		kind: "container",
		offset: 0,
		size: 0x8000_0000,
		priority: 0,
		enabled: true,
		children: [
			{
				id: "ram",
				name: "pc.ram",
				kind: "ram",
				offset: 0x0000_0000,
				size: 0x8000_0000,
				priority: 0,
				enabled: true,
				ramHostBase: 0x7f10_0000_0000n,
			},
			{
				id: "pci",
				name: "pci-mmio",
				kind: "container",
				offset: 0x4000_0000,
				size: 0x1000_0000,
				priority: 1,
				enabled: toggles.pciWindow,
				children: [
					{
						id: "virtio-bar",
						name: "virtio-blk.bar0",
						kind: "mmio",
						offset: 0x0000_0000,
						size: 0x0000_4000,
						priority: 1,
						enabled: true,
						opsName: "virtio_pci_common_ops",
					},
					{
						id: "uart",
						name: "serial.mmio",
						kind: "mmio",
						offset: 0x0001_0000,
						size: 0x0000_1000,
						priority: 1,
						enabled: true,
						opsName: "serial_mm_ops",
					},
				],
			},
			{
				id: "vga-alias",
				name: "vga.window (alias)",
				kind: "alias",
				offset: 0x6000_0000,
				size: 0x0002_0000,
				priority: 1,
				enabled: toggles.vgaAlias,
				aliasTarget: "ram",
				aliasOffset: 0x000a_0000,
			},
			{
				id: "bios",
				name: "pc.bios",
				kind: "rom",
				offset: 0x7ff0_0000,
				size: 0x0010_0000,
				priority: 2,
				enabled: toggles.biosShadow,
				ramHostBase: 0x7f20_0000_0000n,
			},
		],
	};
}

export const DEMO_PROBES: GpaProbe[] = [
	{ label: "Low RAM", gpa: 0x0010_2400, desc: "Kernel text in pc.ram" },
	{
		label: "VirtIO BAR",
		gpa: 0x4000_0040,
		desc: "VirtIO PCI doorbell / config",
	},
	{ label: "UART MMIO", gpa: 0x4001_0004, desc: "Serial IER register" },
	{
		label: "VGA Alias",
		gpa: 0x6000_1200,
		desc: "Aliased to pc.ram + 0x000a_1200",
	},
	{ label: "BIOS ROM", gpa: 0x7ff8_0010, desc: "Firmware reset vector page" },
];
