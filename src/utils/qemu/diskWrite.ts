// Exact qcow2 L1/L2 cluster address translation and 4 KiB guest disk write pipeline
// (block/qcow2.c, block/qcow2-cluster.c, block/io.c, block/io_uring.c).
// Used by DiskWriteExplorer.astro.

export const QCOW2_CLUSTER_BITS = 16n; // 64 KiB clusters
export const QCOW2_CLUSTER_SIZE = 1n << QCOW2_CLUSTER_BITS; // 65,536 bytes
export const QCOW2_L2_ENTRY_BYTES = 8n;
export const QCOW2_L2_ENTRIES = QCOW2_CLUSTER_SIZE / QCOW2_L2_ENTRY_BYTES; // 8,192 = 2^13
export const QCOW2_L2_BITS = 13n;

export interface Qcow2Split {
	guestOffset: bigint;
	sector512: bigint;
	clusterIndex: bigint;
	l1Index: bigint;
	l2Index: bigint;
	offsetInCluster: bigint;
	hostClusterOffset: bigint;
	hostFileOffset: bigint;
}

export function splitQcow2Offset(
	guestOffset: bigint,
	hostClusterOffset: bigint,
): Qcow2Split {
	const sector512 = guestOffset >> 9n;
	const clusterIndex = guestOffset >> QCOW2_CLUSTER_BITS;
	const l1Index = clusterIndex >> QCOW2_L2_BITS;
	const l2Index = clusterIndex & (QCOW2_L2_ENTRIES - 1n);
	const offsetInCluster = guestOffset & (QCOW2_CLUSTER_SIZE - 1n);
	const hostFileOffset = hostClusterOffset + offsetInCluster;
	return {
		guestOffset,
		sector512,
		clusterIndex,
		l1Index,
		l2Index,
		offsetInCluster,
		hostClusterOffset,
		hostFileOffset,
	};
}

export function fmtHex32(v: bigint): string {
	const hex = (v & 0xffff_ffffn).toString(16).padStart(8, "0");
	return `0x${hex.slice(0, 4)}_${hex.slice(4)}`;
}

export interface DiskWriteStep {
	id: string;
	shortLabel: string;
	layer: string;
	file: string;
	action: string;
	note: string;
}

// Worked example: 4 KiB write at guest offset 0x0200_3000 (sector 65,560)
// from guest RAM GPA 0x1040_3000 (HVA 0x0000_7f10_1040_3000).
export const DEMO_GUEST_OFFSET = 0x0200_3000n;
export const DEMO_WRITE_LEN = 4096;
export const DEMO_BUF_GPA = 0x1040_3000n;
export const DEMO_BUF_HVA = 0x0000_7f10_1040_3000n;

export const OVERWRITE_SPLIT = splitQcow2Offset(
	DEMO_GUEST_OFFSET,
	0x0084_0000n,
);
export const ALLOC_SPLIT = splitQcow2Offset(DEMO_GUEST_OFFSET, 0x01a0_0000n);

export const OVERWRITE_STEPS: DiskWriteStep[] = [
	{
		id: "dw-guest",
		shortLabel: "1. Guest submit",
		layer: "Guest OS (ext4 → virtio_blk.ko)",
		file: "guest Linux kernel",
		action:
			"Chains 3 descriptors in guest RAM: [hdr: VIRTIO_BLK_T_OUT, sector=65560], [data: GPA 0x1040_3000, 4096 B], [status: 1 B]; updates Avail Ring; writes doorbell BAR0+0x40.",
		note: "Guest block I/O does not copy data into a device register. The driver places pointers to the 4 KiB page in the VirtIO Descriptor Table and kicks the doorbell.",
	},
	{
		id: "dw-kick",
		shortLabel: "2. ioeventfd kick",
		layer: "KVM Kernel → QEMU IOThread",
		file: "hw/virtio/virtio.c + KVM",
		action:
			"KVM intercepts BAR0+0x40, signals ioeventfd, and resumes the guest vCPU immediately. The IOThread wakes and calls virtqueue_pop() to map GPA 0x1040_3000 → HVA 0x7f10_1040_3000.",
		note: "The vCPU thread avoids a full userspace VM-exit round trip. Meanwhile the dedicated IOThread extracts the scatter-gather <code>QEMUIOVector</code> without acquiring the BQL.",
	},
	{
		id: "dw-blk",
		shortLabel: "3. Block coroutine",
		layer: "BlockBackend → BlockDriverState DAG",
		file: "block/block-backend.c → block/io.c",
		action:
			"virtio_blk_submit_multireq() calls blk_aio_pwritev(), spawning a lightweight QEMU coroutine that enters bdrv_co_pwritev_part(bs, 0x0200_3000, 4096, qiov).",
		note: "QEMU's block layer uses stackful coroutines (<code>util/qemu-coroutine.c</code>) so asynchronous disk I/O reads like straight-line code while yielding cleanly to the <code>AioContext</code>.",
	},
	{
		id: "dw-qcow2",
		shortLabel: "4. qcow2 L1→L2 hit",
		layer: "Format Driver (qcow2)",
		file: "block/qcow2.c → block/qcow2-cluster.c",
		action:
			"qcow2_co_pwritev_part() splits 0x0200_3000 → L1[0], L2[512], offset 0x3000. Cached L2[512] holds host cluster 0x0084_0000 (refcount = 1) → host offset = 0x0084_3000.",
		note: "Because the cluster is already allocated and unshared (refcount 1), <code>qcow2_get_host_offset()</code> hits the in-memory L2 cache in nanoseconds — no metadata write needed!",
	},
	{
		id: "dw-uring",
		shortLabel: "5. io_uring WRITEV",
		layer: "Protocol Driver (file-posix + io_uring)",
		file: "block/file-posix.c → block/io_uring.c",
		action:
			"bdrv_co_pwritev() submits IORING_OP_WRITEV(fd=disk.qcow2, iov=0x7f10_1040_3000, len=4096, off=0x0084_3000) directly from guest RAM to the host NVMe.",
		note: "Zero data copies in QEMU: the host kernel DMAs the 4 KiB page straight from the guest RAM backing address <code>0x7f10_1040_3000</code> into the host disk file at <code>0x0084_3000</code>.",
	},
	{
		id: "dw-done",
		shortLabel: "6. irqfd complete",
		layer: "CQE → Used Ring → Guest MSI-X",
		file: "hw/block/virtio-blk.c → hw/virtio/virtio.c",
		action:
			"Host CQE wakes coroutine → writes VIRTIO_BLK_S_OK (0) to status byte → virtqueue_push() updates Used Ring → virtio_notify() signals irqfd → KVM injects MSI-X.",
		note: "The guest driver's interrupt handler sees the completed chain in the Used Ring and wakes the guest process waiting on <code>write()</code> or <code>fsync()</code>.",
	},
];

export const ALLOC_STEPS: DiskWriteStep[] = [
	OVERWRITE_STEPS[0],
	OVERWRITE_STEPS[1],
	OVERWRITE_STEPS[2],
	{
		id: "dw-qcow2-alloc",
		shortLabel: "4. Allocate & COW",
		layer: "Format Driver (qcow2 cluster allocation)",
		file: "block/qcow2-cluster.c → qcow2-refcount.c",
		action:
			"L2[512] == 0 (unallocated sparse cluster). qcow2_alloc_cluster_offset() claims a fresh 64 KiB cluster at host 0x01a0_0000, updates the refcount block, and copies any untouched backing-file bytes (COW).",
		note: "On the first write to a sparse or snapshot-backed 64 KiB cluster, QEMU must allocate host space, zero or copy-on-write the surrounding 60 KiB, write the 4 KiB payload, and link the new cluster into L2[512].",
	},
	{
		id: "dw-uring-alloc",
		shortLabel: "5. Write + L2 sync",
		layer: "Protocol Driver (data write, then metadata)",
		file: "block/qcow2.c → block/io_uring.c",
		action:
			"Submits IORING_OP_WRITEV(len=4096, off=0x01a0_3000) from HVA 0x7f10_1040_3000, then records L2[512] = 0x01a0_0000 (flushed to disk on guest VIRTIO_BLK_T_FLUSH / cache sync).",
		note: "Updating the L2 table <em>after</em> the cluster data is written guarantees crash consistency: if the host loses power mid-write, L2[512] still points to the old state rather than garbage.",
	},
	OVERWRITE_STEPS[5],
];
