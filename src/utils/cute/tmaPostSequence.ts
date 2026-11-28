// One TMA load of a (128,64) fp16 tile synchronised by an mbarrier, as a SequenceSteps diagram
// for "The Tensor Memory Accelerator" (src/content/posts/tensor-memory-accelerator.mdx). The steps
// follow the CuTe C++ kernel that was run for the post (128 threads, CTA (3,5) of a (1024,512)
// tensor) and the PTX and SASS nvcc 13.1 emitted for it on sm_120a.

import type { Message, Participant } from "../payments/sequence";

export const tmaPostParticipants: Participant[] = [
	{ id: "cta", label: "CTA", sub: "128 threads" },
	{ id: "t0", label: "Thread 0", sub: "threadIdx.x == 0" },
	{ id: "bar", label: "mbarrier", sub: "8 bytes of smem" },
	{ id: "tma", label: "TMA unit", sub: "copy engine" },
	{ id: "gmem", label: "Global", sub: "A (1024,512)" },
	{ id: "smem", label: "Shared", sub: "sA (128,64)" },
];

export const tmaPostMessages: Message[] = [
	{
		from: "t0",
		to: "bar",
		label: "Bar::init(&bar, 1)",
		step: "init",
		note: "Thread 0 initialises the barrier with an arrival count of 1 (<code>mbarrier.init.shared::cta.b64</code>). Only one thread will arrive in each phase. The barrier starts in phase 0.",
	},
	{
		from: "cta",
		to: "bar",
		label: "fence_barrier_init + __syncthreads",
		step: "fence",
		note: "<code>fence.mbarrier_init.release.cluster</code> makes the initialised barrier visible to the TMA unit, and <code>__syncthreads()</code> stops any thread from waiting on it before it exists.",
	},
	{
		from: "t0",
		to: "bar",
		label: "arrive_and_expect_tx(&bar, 16384)",
		step: "expect",
		note: "Thread 0 arrives (pending arrivals 1 → 0) and announces 16,384 transaction bytes: 128 × 64 fp16 values × 2 bytes. Phase 0 cannot complete until those bytes have been counted off. In SASS this is <code>SYNCS.ARRIVE.TRANS64</code>.",
	},
	{
		from: "t0",
		to: "tma",
		label: "copy(tma_load.with(bar), tAgA, tAsA)",
		step: "issue",
		note: "One thread issues <code>cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes</code> with the descriptor address, the box corner (320, 384) and the barrier. It is a single SASS instruction, <code>UTMALDG.2D</code>, and it returns at once.",
	},
	{
		from: "tma",
		to: "gmem",
		label: "read rows 384–511, cols 320–383",
		step: "read",
		tone: 3,
		note: "The TMA unit walks the box using the shape, strides and box size stored in the descriptor. It generates every address itself; no thread computes one.",
	},
	{
		from: "tma",
		to: "smem",
		label: "write 16 KiB (swizzled if asked)",
		step: "write",
		tone: 3,
		note: "The box lands in shared memory, row after row, with the 16-byte chunks permuted if the descriptor carries a swizzle mode. Elements outside the tensor would be written as zero.",
	},
	{
		from: "tma",
		to: "bar",
		label: "complete_tx 16384 bytes",
		step: "complete",
		tone: 1,
		note: "As the bytes land, the TMA unit subtracts them from the barrier's transaction count. With 0 pending arrivals and 0 pending bytes, phase 0 completes and the barrier moves to phase 1.",
	},
	{
		from: "bar",
		to: "cta",
		label: "Bar::wait(&bar, 0) returns",
		step: "wait",
		reply: true,
		tone: 1,
		note: "Every thread spins in <code>mbarrier.try_wait.parity</code> (SASS <code>SYNCS.PHASECHK.TRANS64.TRYWAIT</code>) on phase 0 and leaves the loop once that phase has completed. Only now may it read sA.",
	},
];
