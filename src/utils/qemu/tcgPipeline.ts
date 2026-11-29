// Step-through model of QEMU's Tiny Code Generator (TCG) pipeline and direct block chaining
// for a concrete 4-instruction RISC-V RV64 loop executing on an x86-64 host.
// Used by TcgPipelineSteps.astro and verified against an independent reference simulation.

export interface TcgStep {
	id: string;
	shortLabel: string;
	phase: string;
	/** Active highlight line in guest assembly (-1 = none, -2 = all in TB0). */
	guestHighlight: number[];
	/** Panel mode on the right: "ir-raw" | "ir-opt" | "x86". */
	codePane: "ir-raw" | "ir-opt" | "x86";
	codeHighlight: number[];
	/** Current architectural state of the guest vCPU. */
	regs: {
		pc: string;
		a0: number;
		a1: number;
		a2: number;
	};
	/** Which flow state to draw in the control-flow diagram. */
	flowState:
		| "miss"
		| "decode"
		| "optimize"
		| "codegen"
		| "exec-unchained"
		| "patch"
		| "chained-loop";
	/** Cumulative returns to cpu_exec_loop and iterations completed. */
	dispatches: number;
	iterationsDone: number;
	note: string;
}

export const GUEST_LINES = [
	{ addr: "0x8000_1000", asm: "loop: add   a0, a0, a1", tb: 0 },
	{ addr: "0x8000_1004", asm: "      addi  a2, a2, -1", tb: 0 },
	{ addr: "0x8000_1008", asm: "      bnez  a2, loop", tb: 0 },
	{ addr: "0x8000_100c", asm: "done: ret", tb: 1 },
];

export const RAW_IR_LINES = [
	"---- TB0 (pc=0x8000_1000, 3 insns) ----",
	"add_i64    tmp0, a0, a1          # add a0, a0, a1",
	"mov_i64    a0, tmp0              # copy into guest reg",
	"movi_i64   tmp1, $0xffffffffffffffff",
	"add_i64    tmp2, a2, tmp1        # addi a2, a2, -1",
	"mov_i64    a2, tmp2              # copy into guest reg",
	"movi_i64   tmp3, $0x0",
	"brcond_i64 a2, tmp3, eq, $L1     # bnez a2, loop",
	"goto_tb    $0x0                  # taken -> 0x8000_1000",
	"movi_i64   pc, $0x8000_1000",
	"exit_tb    TB0 | 0               # return slot 0 to cpu_exec_loop",
	"set_label  $L1",
	"goto_tb    $0x1                  # fallthrough -> 0x8000_100c",
	"movi_i64   pc, $0x8000_100c",
	"exit_tb    TB0 | 1               # return slot 1 to cpu_exec_loop",
];

export const OPT_IR_LINES = [
	"---- TB0 after tcg_optimize() ----",
	"add_i64    a0, a0, a1            # copy-propagated tmp0",
	"add_i64    a2, a2, $-1           # constant-folded tmp1 + tmp2",
	"brcond_i64 a2, $0, eq, $L1       # folded zero immediate",
	"goto_tb    $0x0                  # direct jump slot 0",
	"movi_i64   pc, $0x8000_1000",
	"exit_tb    TB0 | 0",
	"set_label  $L1",
	"goto_tb    $0x1                  # direct jump slot 1",
	"movi_i64   pc, $0x8000_100c",
	"exit_tb    TB0 | 1",
];

export const X86_HOST_LINES = [
	"; TB0 @ 0x7f00_0010 (%rbp = CPUArchState *env)",
	"mov   rax, [rbp + 0x50]          ; load guest a0 (x10)",
	"add   rax, [rbp + 0x58]          ; add  guest a1 (x11)",
	"mov   [rbp + 0x50], rax          ; store guest a0",
	"mov   rbx, [rbp + 0x60]          ; load guest a2 (x12)",
	"add   rbx, -1                    ; decrement counter",
	"mov   [rbp + 0x60], rbx          ; store guest a2",
	"test  rbx, rbx                   ; a2 == 0?",
	"je    0x7f00_0048                ; -> slot 1 (done)",
	"jmp   0x7f00_0037                ; [goto_tb 0] patched -> 0x7f00_0010!",
	"mov   qword [rbp + 0x100], 0x80001000",
	"mov   eax, TB0_PTR | 0           ; exit_tb(slot 0)",
	"jmp   epilogue                   ; back to cpu_exec_loop",
];

/** Exact mathematical check: starting with a0=10, a1=7, a2=4, running loop gives a0 = 10 + 4*7 = 38. */
export function runLoopReference(
	a0Init: number,
	a1: number,
	a2Init: number,
): Array<{ iter: number; a0: number; a2: number; pc: string }> {
	const trace: Array<{ iter: number; a0: number; a2: number; pc: string }> = [];
	let a0 = a0Init;
	let a2 = a2Init;
	let iter = 0;
	while (a2 > 0) {
		a0 += a1;
		a2 -= 1;
		iter += 1;
		trace.push({
			iter,
			a0,
			a2,
			pc: a2 !== 0 ? "0x8000_1000" : "0x8000_100c",
		});
	}
	return trace;
}

export const TCG_STEPS: TcgStep[] = [
	{
		id: "miss",
		shortLabel: "1. Lookup miss",
		phase: "cpu_exec_loop() -> tb_lookup()",
		guestHighlight: [0],
		codePane: "ir-raw",
		codeHighlight: [],
		regs: { pc: "0x8000_1000", a0: 10, a1: 7, a2: 4 },
		flowState: "miss",
		dispatches: 1,
		iterationsDone: 0,
		note: "The vCPU enters <code>cpu_exec_loop()</code> with <code>pc = 0x8000_1000</code>, <code>a0 = 10</code>, <code>a1 = 7</code>, <code>a2 = 4</code>. <code>tb_lookup()</code> checks the per-vCPU jump cache and global QHT hash table, finds no compiled block for <code>0x8000_1000</code>, and calls <code>tb_gen_code()</code>.",
	},
	{
		id: "decode",
		shortLabel: "2. Decode -> IR",
		phase: "translator_loop() -> target/riscv/translate.c",
		guestHighlight: [0, 1, 2],
		codePane: "ir-raw",
		codeHighlight: [1, 2, 3, 4, 5, 7, 8, 12],
		regs: { pc: "0x8000_1000", a0: 10, a1: 7, a2: 4 },
		flowState: "decode",
		dispatches: 1,
		iterationsDone: 0,
		note: "<code>translator_loop()</code> decodes guest instructions one by one until the first control-flow boundary (<code>bnez a2, loop</code>). That forms <strong>TB0</strong> (3 instructions, 12 bytes). Each RISC-V instruction lowers into host-independent TCG IR ops, ending with two <code>goto_tb</code> + <code>exit_tb</code> exit slots.",
	},
	{
		id: "optimize",
		shortLabel: "3. Optimize IR",
		phase: "tcg_optimize() in tcg/optimize.c",
		guestHighlight: [0, 1, 2],
		codePane: "ir-opt",
		codeHighlight: [1, 2, 3],
		regs: { pc: "0x8000_1000", a0: 10, a1: 7, a2: 4 },
		flowState: "optimize",
		dispatches: 1,
		iterationsDone: 0,
		note: "<code>tcg_optimize()</code> runs fast linear-time passes over TB0: copy propagation folds <code>tmp0</code> and <code>tmp2</code> directly into guest register writes, and constant folding absorbs <code>-1</code> and <code>0</code> into the arithmetic and branch ops. Total IR ops drop from 14 to 10.",
	},
	{
		id: "codegen",
		shortLabel: "4. Emit x86-64",
		phase: "tcg_gen_code() in tcg/i386/tcg-target.c.inc",
		guestHighlight: [0, 1, 2],
		codePane: "x86",
		codeHighlight: [1, 2, 3, 4, 5, 6, 7, 8, 9],
		regs: { pc: "0x8000_1000", a0: 10, a1: 7, a2: 4 },
		flowState: "codegen",
		dispatches: 1,
		iterationsDone: 0,
		note: "The x86-64 TCG backend allocates host registers (<code>rax</code>, <code>rbx</code>), keeps <code>CPUArchState *env</code> pinned in <code>%rbp</code> (<code>TCG_AREG0</code>), and emits native machine code into <code>code_gen_buffer</code> at <code>0x7f00_0010</code>. Notice that <code>goto_tb 0</code> initially jumps to the very next instruction (fall-through to <code>exit_tb</code>).",
	},
	{
		id: "exec-unchained",
		shortLabel: "5. First run",
		phase: "cpu_tb_exec() -> exit_tb(TB0 | 0)",
		guestHighlight: [0, 1, 2],
		codePane: "x86",
		codeHighlight: [9, 10, 11, 12],
		regs: { pc: "0x8000_1000", a0: 17, a1: 7, a2: 3 },
		flowState: "exec-unchained",
		dispatches: 2,
		iterationsDone: 1,
		note: "<code>cpu_tb_exec()</code> jumps to <code>0x7f00_0010</code>. Iteration 1 runs natively: <code>a0</code> becomes <code>10 + 7 = 17</code>, <code>a2</code> becomes <code>3</code>. Because <code>a2 != 0</code>, it reaches the unchained <code>goto_tb 0</code>, stores <code>pc = 0x8000_1000</code>, and returns <code>TB0 | 0</code> to <code>cpu_exec_loop()</code>.",
	},
	{
		id: "patch",
		shortLabel: "6. Chain jump",
		phase: "tb_add_jump(last_tb=TB0, exit=0, tb=TB0)",
		guestHighlight: [2],
		codePane: "x86",
		codeHighlight: [9],
		regs: { pc: "0x8000_1000", a0: 17, a1: 7, a2: 3 },
		flowState: "patch",
		dispatches: 2,
		iterationsDone: 1,
		note: "Back in <code>cpu_exec_loop()</code>, <code>tb_lookup()</code> hits TB0 immediately. Seeing that the previous exit was slot 0 of TB0, QEMU calls <code>tb_add_jump()</code>, which atomically patches the host <code>jmp</code> at <code>goto_tb 0</code> to jump straight to <code>0x7f00_0010</code> (TB0's entry, right after the interrupt check).",
	},
	{
		id: "chained-loop",
		shortLabel: "7. Hot loop",
		phase: "Iterations 2, 3, 4 stay inside code_gen_buffer",
		guestHighlight: [3],
		codePane: "x86",
		codeHighlight: [1, 2, 3, 4, 5, 6, 7, 8, 9],
		regs: { pc: "0x8000_100c", a0: 38, a1: 7, a2: 0 },
		flowState: "chained-loop",
		dispatches: 2,
		iterationsDone: 4,
		note: "Iterations 2 (<code>a0=24, a2=2</code>), 3 (<code>a0=31, a2=1</code>), and 4 (<code>a0=38, a2=0</code>) execute entirely inside <code>code_gen_buffer</code> with <strong>zero returns</strong> to <code>cpu_exec_loop()</code>. Only when <code>a2 == 0</code> does <code>je</code> take slot 1 and exit to translate <code>done: ret</code> at <code>0x8000_100c</code>.",
	},
];
