// Concrete trace of executing two x86-64 guest instructions:
//   0x401000: mov rax, [rbx + 0x10]   (48 8b 43 10)
//   0x401004: add rax, rcx            (48 01 c8)
// under both TCG emulation (target/i386/tcg/translate.c + SoftMMU + lazy EFLAGS)
// and KVM hardware virtualization (VMX non-root mode + Intel EPT).
// Used by InsnExecSteps.astro.

export interface InsnTraceStep {
	id: string;
	shortLabel: string;
	stage: string;
	/** Highlighted guest instruction index (0 = mov, 1 = add, -1 = none). */
	activeInsn: number;
	/** Register snapshot after this step. */
	regs: {
		rip: string;
		rax: string;
		rbx: string;
		rcx: string;
		ccOp: string;
		ccDst: string;
		ccSrc: string;
	};
	/** Which register keys changed on this step. */
	changed: string[];
	/** Low-level execution trace lines (TCG IR / Host asm / Hardware pipeline). */
	detailTitle: string;
	detailLines: string[];
	highlightLines: number[];
	note: string;
}

export const X86_GUEST_INSNS = [
	{
		addr: "0x0040_1000",
		bytes: "48 8b 43 10",
		asm: "mov  rax, [rbx + 0x10]",
		meaning: "Load 64-bit int from GVA (rbx + 0x10) into rax",
	},
	{
		addr: "0x0040_1004",
		bytes: "48 01 c8",
		asm: "add  rax, rcx",
		meaning: "rax <- rax + rcx; update arithmetic flags",
	},
];

// Checked numerical constants:
// rbx = 0xffff_8000_0020_3138
// effective GVA = rbx + 0x10 = 0xffff_8000_0020_3148
// SoftMMU addend = 0x0000_ff10_1020_0000 -> HVA = 0x0000_7f10_1040_3148
// mem64[HVA] = 0x0000_0000_0000_002a (42)
// rcx = 0x0000_0000_0000_0011 (17)
// result rax = 42 + 17 = 59 (0x3b)
export const INSN_CONSTANTS = {
	rbx: 0xffff_8000_0020_3138n,
	disp: 0x10n,
	gva: 0xffff_8000_0020_3148n,
	addend: 0x0000_ff10_1020_0000n,
	hva: 0x0000_7f10_1040_3148n,
	memVal: 42n,
	rcx: 17n,
	sum: 59n,
};

export const TCG_INSN_STEPS: InsnTraceStep[] = [
	{
		id: "tcg-decode-mov",
		shortLabel: "1. Decode mov",
		stage: "target/i386/tcg/translate.c (disas_insn)",
		activeInsn: 0,
		regs: {
			rip: "0x0040_1000",
			rax: "0x0000_0000_0000_0000 (0)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "CC_OP_EFLAGS",
			ccDst: "0x00",
			ccSrc: "0x00",
		},
		changed: [],
		detailTitle: "TCG IR emitted for: mov rax, [rbx + 0x10]",
		detailLines: [
			"; 48 8b 43 10 -> REX.W, opcode 0x8b (MOV r64, r/m64), ModRM 0x43, disp8 0x10",
			"mov_i64     tmp0, rbx                 ; read env->regs[R_EBX]",
			"add_i64     tmp0, tmp0, $0x10         ; effective GVA = rbx + 0x10",
			"qemu_ld_i64 tmp1, tmp0, leq, mmu_idx0 ; 64-bit SoftMMU load",
			"mov_i64     rax, tmp1                 ; store into env->regs[R_EAX]",
		],
		highlightLines: [1, 2, 3, 4],
		note: "<code>disas_insn()</code> parses the x86 prefixes (<code>0x48</code> = 64-bit operand), opcode <code>0x8b</code>, and ModRM/disp8 bytes. It emits four TCG IR ops: effective-address math, a <code>qemu_ld_i64</code> SoftMMU load, and a write to guest <code>rax</code>. <code>mov</code> does not touch flags.",
	},
	{
		id: "tcg-decode-add",
		shortLabel: "2. Decode add",
		stage: "target/i386/tcg/translate.c (gen_add + set_cc_op)",
		activeInsn: 1,
		regs: {
			rip: "0x0040_1000",
			rax: "0x0000_0000_0000_0000 (0)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "CC_OP_EFLAGS",
			ccDst: "0x00",
			ccSrc: "0x00",
		},
		changed: [],
		detailTitle: "TCG IR emitted for: add rax, rcx (with lazy EFLAGS)",
		detailLines: [
			"; 48 01 c8 -> REX.W, opcode 0x01 (ADD r/m64, r64), ModRM 0xc8",
			"mov_i64  cc_src, rcx                  ; save operand for lazy flags",
			"add_i64  rax, rax, rcx                ; guest rax <- rax + rcx",
			"mov_i64  cc_dst, rax                  ; save result for lazy flags",
			"; compile-time translator state records s->cc_op = CC_OP_ADDQ",
		],
		highlightLines: [1, 2, 3, 4],
		note: "Computing x86's six EFLAGS bits (CF, PF, AF, ZF, SF, OF) after every <code>add</code> would take ~10 extra host instructions. Instead, QEMU saves only <code>cc_src</code>, <code>cc_dst</code>, and records <code>CC_OP_ADDQ</code>. Real flags are only materialized if a later conditional jump or <code>pushf</code> reads them!",
	},
	{
		id: "tcg-exec-ea",
		shortLabel: "3. SoftMMU load",
		stage: "Executing generated x86-64 in code_gen_buffer",
		activeInsn: 0,
		regs: {
			rip: "0x0040_1004",
			rax: "0x0000_0000_0000_002a (42)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "CC_OP_EFLAGS",
			ccDst: "0x00",
			ccSrc: "0x00",
		},
		changed: ["rip", "rax"],
		detailTitle: "Host x86-64 executed for mov (%rbp = CPUX86State *env)",
		detailLines: [
			"mov  rdi, [rbp + 0x18]           ; rdi = guest rbx = 0xffff_8000_0020_3138",
			"add  rdi, 0x10                   ; GVA = 0xffff_8000_0020_3148",
			"; --- inline SoftMMU fast-path check ---",
			"mov  rsi, rdi; shr rsi, 7; and rsi, 0x1fe0 ; TLB entry[3] (offset 0x60)",
			"cmp  [table + rsi], GVA & ~0xfff ; matches addr_read -> FAST HIT!",
			"add  rdi, [table + rsi + 0x18]   ; HVA = GVA + addend = 0x7f10_1040_3148",
			"mov  rax, [rdi]                  ; load host RAM -> 0x2a (42)",
			"mov  [rbp + 0x00], rax           ; store into env->regs[R_EAX]",
		],
		highlightLines: [1, 4, 5, 6, 7],
		note: "At runtime, the generated host code computes <code>GVA = 0xffff_8000_0020_3148</code>, hits SoftMMU slot 3, adds <code>addend = 0x0000_ff10_1020_0000</code> to get <code>HVA = 0x7f10_1040_3148</code>, loads <code>42</code> from host RAM, and stores it into <code>env-&gt;regs[R_EAX]</code>.",
	},
	{
		id: "tcg-exec-add",
		shortLabel: "4. Run add + cc",
		stage: "Executing generated x86-64 in code_gen_buffer",
		activeInsn: 1,
		regs: {
			rip: "0x0040_1007",
			rax: "0x0000_0000_0000_003b (59)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "CC_OP_ADDQ",
			ccDst: "0x3b (59)",
			ccSrc: "0x11 (17)",
		},
		changed: ["rip", "rax", "ccOp", "ccDst", "ccSrc"],
		detailTitle: "Host x86-64 executed for add (%rbp = CPUX86State *env)",
		detailLines: [
			"mov  rdx, [rbp + 0x08]           ; rdx = guest rcx = 0x11 (17)",
			"mov  [rbp + cc_src], rdx         ; env->cc_src = 17",
			"add  rax, rdx                    ; rax = 42 + 17 = 59 (0x3b)",
			"mov  [rbp + 0x00], rax           ; env->regs[R_EAX] = 59",
			"mov  [rbp + cc_dst], rax         ; env->cc_dst = 59",
			"; ZF=(59==0)=0, SF=(bit63)=0, CF=(59<17)=0 computed only if needed!",
		],
		highlightLines: [1, 2, 3, 4],
		note: "The host CPU executes native <code>add rax, rdx</code> (<code>42 + 17 = 59</code>), updates <code>env-&gt;regs[R_EAX]</code>, and stashes <code>cc_dst = 59</code>, <code>cc_src = 17</code>. Notice that one guest <code>mov</code> + <code>add</code> pair ran entirely inside <code>code_gen_buffer</code> without returning to C.",
	},
];

export const KVM_INSN_STEPS: InsnTraceStep[] = [
	{
		id: "kvm-enter",
		shortLabel: "1. KVM_RUN enter",
		stage: "accel/kvm/kvm-all.c -> VMX VMENTRY",
		activeInsn: -1,
		regs: {
			rip: "0x0040_1000",
			rax: "0x0000_0000_0000_0000 (0)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "HW RFLAGS",
			ccDst: "native",
			ccSrc: "native",
		},
		changed: [],
		detailTitle: "Host CPU enters VMX non-root mode (guest runs natively)",
		detailLines: [
			"QEMU vCPU thread: ioctl(vcpu_fd, KVM_RUN, 0)",
			"Linux KVM: loads guest state from VMCS and executes VMRESUME",
			"Hardware CPU switches to VMX non-root mode with EPT pointer (EPTP) active",
			"Guest registers live directly in physical CPU registers (RAX, RBX, RCX, RFLAGS)",
		],
		highlightLines: [1, 2, 3],
		note: "Under KVM, QEMU does <strong>not</strong> decode or translate <code>mov</code> or <code>add</code>. Once <code>KVM_RUN</code> executes <code>VMRESUME</code>, the physical x86-64 core fetches and runs guest instructions straight from memory at native speed.",
	},
	{
		id: "kvm-mov",
		shortLabel: "2. Native mov",
		stage: "Physical CPU + Hardware 2D Page Walk (Guest CR3 + EPT)",
		activeInsn: 0,
		regs: {
			rip: "0x0040_1004",
			rax: "0x0000_0000_0000_002a (42)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "HW RFLAGS",
			ccDst: "native",
			ccSrc: "native",
		},
		changed: ["rip", "rax"],
		detailTitle:
			"Hardware MMU translates GVA -> GPA -> HPA (zero QEMU involvement)",
		detailLines: [
			"CPU computes effective GVA = RBX + 0x10 = 0xffff_8000_0020_3148",
			"Hardware TLB hit (VPID-tagged) -> HPA 0x0000_0008_1040_3148 (~1 ns!)",
			"  (On TLB miss: HW walks guest CR3 -> GPA 0x1040_3148 -> EPT -> HPA)",
			"  (Only if GPA is NOT in any KVM memslot -> EPT violation VM-Exit to QEMU!)",
			"L1D cache returns 0x0000_0000_0000_002a (42) directly into physical RAX",
		],
		highlightLines: [0, 1, 4],
		note: "Because QEMU's <code>MemoryListener</code> already registered <code>pc.ram</code> via <code>KVM_SET_USER_MEMORY_REGION</code>, the hardware MMU resolves <code>GVA → GPA → HPA</code> in silicon. On a TLB + L1D hit, <code>mov</code> finishes in ~4 cycles (~1 ns) with <strong>zero</strong> VM-Exit.",
	},
	{
		id: "kvm-add",
		shortLabel: "3. Native add",
		stage: "Physical CPU ALU (1 clock cycle, zero QEMU involvement)",
		activeInsn: 1,
		regs: {
			rip: "0x0040_1007",
			rax: "0x0000_0000_0000_003b (59)",
			rbx: "0xffff_8000_0020_3138",
			rcx: "0x0000_0000_0000_0011 (17)",
			ccOp: "HW RFLAGS",
			ccDst: "ZF=0 SF=0",
			ccSrc: "CF=0 OF=0",
		},
		changed: ["rip", "rax", "ccDst", "ccSrc"],
		detailTitle: "Single-cycle hardware ALU execution",
		detailLines: [
			"Physical ALU executes: add rax, rcx  (42 + 17 = 59 = 0x3b)",
			"Hardware RFLAGS updated directly in the same cycle (ZF=0, SF=0, CF=0, OF=0)",
			"QEMU process remains completely asleep inside ioctl(KVM_RUN)",
			"Cost: ~0.2 ns (1 cycle) vs. ~5-15 ns under TCG JIT",
		],
		highlightLines: [0, 1, 2],
		note: "<code>add rax, rcx</code> runs in a single physical clock cycle with real hardware <code>RFLAGS</code>. QEMU only wakes up later if the guest hits an unmapped MMIO address, executes a trapping instruction (like <code>CPUID</code> or <code>OUT</code>), or needs an interrupt injected.",
	},
];
