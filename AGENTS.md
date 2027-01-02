# AGENTS.md

Guidance for AI agents writing or editing posts on this blog. The blog is an Astro site of
technical explainers (GPU kernels, distributed training, ML), deployed to GitHub Pages from
`main`.

[README.md](README.md) is the reference for Markdown syntax, front matter, math, sidenotes and
publishing. Read it first. This file covers how to write a good post here, what visualisations
already exist, and how to check the result before handing it back.

## What a good post looks like

Every post should leave the reader able to explain the topic to someone else. In practice
that means five things.

## Note to agent
Do not use the repository to store files used for scratchpad

### 1. A clear introduction

Open with a `## Background` section (no `# Title`; the page shows `title` already) that answers,
in two or three short paragraphs:

- **What problem is this about?** Start from something the reader already knows.
- **Why does it matter?** A cost, a failure mode or a design choice it explains.
- **What will this post cover?** Name the parts, in order, so the reader can find their way.

The new posts should always have "Draft" tag (plus one topic tag, so `/drafts` places the post
in the right topic folder; see "Draft folder & post icon" below).

Link related posts on the blog (`[title](/blog/<slug>/)`) instead of re-explaining them.

### 2. A picture for every important idea

Readers understand a layout, a schedule or a data flow far faster from a figure than from
prose. Aim for one visual per concept, placed right after the paragraph that introduces it.

- **Reuse an existing component** where one fits (see the catalogue below). Prefer interactive
  ones (hover, step-through, controls) for anything that changes over time or has many parts.
- **The figure must show what the text says.** If the text says "thread 0 owns the top-left
  block", the figure must make that visible. Say in the text what to look at.
- **Captions name what is drawn.** `Matrix2D` and `LayoutGrid` caption a figure as
  `name = layout`, so `name` must be the name of the drawn layout, not of a function applied to it.
- **Keep figures small enough to read.** Scale a real configuration down (8×8 instead of
  64×512) and say that you did.
- **Tables** suit comparisons, cost formulas and per-step results. Right-align numbers.

### 3. Worked examples with real numbers

After stating a formula or an algorithm, work through a small concrete case: a 10-point
dataset, a 4-rank all-reduce, an 8×8 matrix. Show the intermediate steps, not just the answer,
and check one entry by hand in the text ("check one entry: $B(1, 0) = 3$, so ...").

- **Compute every number with a script**, never by hand. Keep scratch scripts outside the repo
  (in the session's scratchpad, not `src/`).
- **When the post has many figures, generate their data** from the verified computation into a
  TypeScript module (see `src/utils/matrix/cuteDslFigures.ts`) instead of hand-writing formulas
  in the MDX.
- **State the assumptions** behind any estimate (for example $\alpha = 10\ \mu\text{s}$,
  $50$ GB/s), and round consistently.

### 4. Derivations a reader can follow

Every equation that isn't a definition should be derived where the reader can follow it.
A chain like $A = B \approx C$ with no steps between is a claim, not an explanation. The
reader should be able to redo each step on paper without guessing what was used.

- **One move per line.** Use an `aligned` block with one step per line. Name the step
  beside it (`&& \text{Taylor series of } \log(1+\delta)`) or in the sentence just before it.
- **Name the tool at each step**: the identity, expansion, rule or earlier equation used
  ("linearity of expectation", "chain rule", "by (3)"). Write out any series or identity before
  you substitute into it.
- **Justify every fact you substitute.** If a term vanishes or a value is known (for example
  $\mathbb{E}_q[\delta] = 0$), show why on its own line ($\mathbb{E}_q[r] = \sum_x q(x)\,
  \tfrac{p(x)}{q(x)} = 1$).
- **Say what each $\approx$ drops and why that is safe**: "dropping $O(\delta^3)$ terms, which
  are small when $p \approx q$". Never leave out terms silently, and never write "…" without
  saying what it stands for.
- **Don't skip "obvious" algebra.** Expanding a square, cancelling terms and collecting
  powers are separate lines. If the derivation gets longer than about eight lines, put the
  full version in a sidenote or a `<details>` block and keep the main steps in the text.
- **Say in words what the result means**: "so both estimators equal half the mean squared
  deviation of the ratio, to second order".
- **Check the algebra with a script** (SymPy `series` / `simplify`, or a numerical check
  against a small example) and mention the check in a sidenote.

Example of what not to do, followed by what to do instead (from `kl-divergence-estimators`):

```latex
% Too terse: where do the expansion, E[δ] = 0 and the (log r)^2 step come from?
\mathbb{E}_q[-\log r] = \mathbb{E}_q[-\delta + \tfrac12\delta^2 - \dots] \approx \tfrac12\mathbb{E}_q[\delta^2]

% Step by step:
\begin{aligned}
\log(1+\delta) &= \delta - \tfrac12\delta^2 + \tfrac13\delta^3 - \dots
  && \text{Taylor series, valid for } |\delta| < 1 \\
\mathbb{E}_q[\delta] &= \mathbb{E}_q[r] - 1 = \textstyle\sum_x q(x)\tfrac{p(x)}{q(x)} - 1 = 0
  && \text{since } \textstyle\sum_x p(x) = 1 \\
\mathbb{E}_q[-\log r] &= -\mathbb{E}_q[\delta] + \tfrac12\mathbb{E}_q[\delta^2] - \tfrac13\mathbb{E}_q[\delta^3] + \dots
  && \text{negate, linearity of } \mathbb{E} \\
&\approx \tfrac12\mathbb{E}_q[\delta^2]
  && \text{first term is 0; drop } O(\delta^3) \\
(\log r)^2 &= (\delta - \tfrac12\delta^2 + \dots)^2 = \delta^2 - \delta^3 + O(\delta^4)
  && \text{square the series} \\
\mathbb{E}_q[\tfrac12(\log r)^2] &\approx \tfrac12\mathbb{E}_q[\delta^2]
  && \text{drop } O(\delta^3)
\end{aligned}
```

### 5. Simple to understand

- **Define every term on first use**, in bold: "a **process group** is ...". Spell out
  abbreviations the first time (tensor parallel, TP).
- **One idea per paragraph.** Short sentences, active voice, plain words.
- **Explain why, not just what.** "TP stays inside a server because it all-reduces in every
  layer" teaches more than "TP stays inside a server".
- **Build up gradually**: simple version first, then the refinement (naive kernel, then
  vectorized, then thread-value layout).
- **Use sidenotes** for detail that would break the flow: proofs, caveats, citations,
  verification notes.
- **End with a `## Summary`** of three to five bullets: the ideas a reader should keep.

## Structure and length

- `##` for sections, `###` for subsections. The sidebar table of contents is built
  automatically from `##` and `###` when a post has at least 3 of them; `####` is left out,
  so use it for fine-grained steps that would crowd the sidebar.
- Group related sections under one `##` (all six collectives under "The collectives") rather
  than many sibling sections. Keep the sidebar to roughly 25 entries.
- If a section grows into its own topic, offer to split it into a separate post and link the
  two.
- A typical order: Background → core concepts (each with a figure) → worked example →
  practical considerations → Summary → References.

## Accuracy

These posts teach, so a wrong number or claim is worse than a missing one.

- **Read the source, don't recall it.** For library internals (Megatron-LM, CUTLASS, vLLM,
  NCCL), fetch the code and quote what it does. Link to a pinned commit, not `main`.
- **Cross-check computed results** against an independent source when one exists (a
  notebook's recorded output, a docstring example, a paper's table).
- **Label anything illustrative or unverified**: "scaled-down version of ...", "follows the
  pattern described in the code's comments". If you could not run something (for example
  kernels that need a GPU), say so in your report to the user.
- **Prefer precise, checkable statements** ("vLLM uses one-shot all-reduce below 256 KiB on 8
  GPUs") over vague ones ("serving stacks favour few-step algorithms").
- Cite sources in a `## References` section or in sidenotes.

## Visualisation components

All are `.astro` components used from `.mdx` posts. Each file starts with a comment describing
its props and a `Usage in .mdx:` example; read it before using the component. Every component
has a demo page under `src/pages/demo/`, listed at `/demo`.

Once a component is stable, it will be migrated to `/src/component`

| Component | Path | Use for |
| --- | --- | --- |
| `Sidenote`, `MarginNote` | `src/components/` | Numbered and unnumbered margin notes |
| `LineChart` | `src/utils/charts/LineChart.astro` | Functions $y = f(x)$, several series, zoom |
| `ConfidenceChart` | `src/utils/charts/ConfidenceChart.astro` | A curve with a shaded confidence band and data points |
| `DataPlot` | `src/utils/charts/DataPlot.astro` | Measured points and lines from plain data on linear or log axes, with reference lines, names in the plot, a hover and keyboard readout and a table of the numbers; redrawn at the figure's real width, so text stays readable on a phone |
| `DataBars`, `HeatTable` | `src/utils/charts/` | Horizontal bars for a few results in named groups; a results table whose cells are tinted by value, with a fixed first column on phones. Both rendered at build time |
| `SurfacePlot` | `src/utils/charts/3DSurfacePlot.astro` | Rotatable 3D surface $z = f(x, y)$ |
| `GlSurface` | `src/utils/charts/GlSurface.astro` | WebGL2 surface $z = f(x, y)$ in the loss-landscape look (colour map by height, light wireframe, optional contours / box, dark or site theme) from `preset="loss"` (seeded, illustrative), a self-contained `fn` or `data` rows: orbit / pan / zoom, hover readout, click to drop a ball, walk it along the surface with W A S D (camera-relative, optional follow camera) or roll it downhill by gradient descent with momentum, with a trail; `path` lays a fixed line on the surface (a constraint) and `marks` puts balls on it; title / subtitle overlay. Library in `src/lib/3d-chart` (`SurfaceChart`, `Heightfield`, picking and mesh logic checked by a script) |
| `TransformProbe` | `src/utils/transforms/TransformProbe.astro` | The transform integral ∫₀ᵀ f(t) e^(−st) dt accumulating: signal and damped integrand against time beside the running integral as a path in the complex plane that winds into F(s) or escapes; signal picker (e^(−t), e^(−t/2) cos 3t, cos 3t, step, e^(t/2)), σ, ω and T sliders, convergence verdict; `lockSigma` makes it a Fourier transform (logic in `transforms.ts`, checked against quadrature) |
| `PoleExplorer` | `src/utils/transforms/PoleExplorer.astro` | Drag a pole pair in the s-plane (`domain="s"`, pole a ± ib) or z-plane (`domain="z"`, pole r e^(±iθ)): impulse response, frequency response (only when stable), decay time, period, stable / marginal / unstable |
| `PlaneMap` | `src/utils/transforms/PlaneMap.astro` | The map z = e^(sT): vertical lines of the s-plane as circles in the z-plane, the Nyquist strip, the other s that share the same z, and the sampled signal with its slowest alias |
| `TaylorExplorer` | `src/utils/taylor/TaylorExplorer.astro` | A function (eˣ, sin x, ln(1 + x), √x, 1/(1 + x²)) and its degree-n Taylor polynomial about a: degree, centre and probe sliders, shaded interval of convergence, error segment and readouts f(x), Tₙ(x), error, radius; `lockFn` hides the picker (logic in `taylor.ts`, coefficients checked against SymPy `series` and finite differences) |
| `MatrixInput` | `src/utils/matrix/MatrixInput.astro` | An editable matrix that drives other figures |
| `LayoutGrid` | `src/utils/matrix/LayoutGrid.astro` | A flat rank-2 CuTe layout as a grid of offsets |
| `Matrix2D` | `src/utils/matrix/Matrix2D.astro` | Nested rank-2 layouts, with per-cell values and coloured group labels (tiles, threads) |
| `LayoutPanels` | `src/utils/cute/LayoutPanels.astro` | One or more layout grids behind tabs, from plain data (`LayoutPanel` in `layoutPanels.ts`): any cell text (offsets, coordinates, XOR swizzles, owners), row/column heads, colour groups (`null` = dimmed; `groupHues` pins a hue per group), sub-labels and a per-cell hover readout; hovering lights up the cell's group. Cell size is picked from an estimated width so 16–32-column grids fit, and is shared by tabs of equal dimensions. Use it where `Matrix2D` cannot draw the layout (non-integer strides, selections, many variants of one figure); data for the CuTe algebra post in `cuteAlgebraFigures.ts`, generated with PyCuTe |
| `TupleTree` | `src/utils/cute/TupleTree.astro` | Nested CuTe tuples (shapes, strides, coordinates) as trees side by side, with an arrow labelled by `op` into a tree; leaves tinted by value so they can be followed through `flatten` / `group_modes` / `unflatten`, edge labels give child indices, `highlight` paths (e.g. `find`) in the accent colour (layout in `tupleTree.ts`) |
| `LoweringExplorer` | `src/utils/mlir/LoweringExplorer.astro` | One function at every stage of an MLIR lowering (real compiler output), operations coloured and counted by dialect; `stages` picks `matmul`, `tiny` or `pico` (the Pico toy compiler in `public/examples/pico`, whose other figures are in `picoFigures.ts`) |
| `BroadcastMap` | `src/utils/mlir/BroadcastMap.astro` | Broadcasting as index maps: two small tensors and their elementwise sum; hover an element of the result to see which element of each operand it reads, with the affine map `linalg.generic` uses (logic in `broadcast.ts`, checked against NumPy) |
| `LaunchGaps`, `SmFill` | `src/utils/gpu/` | Profiling: CPU launches above GPU kernels on a timeline with idle gaps in red (kernel time, launch time and fusion controls; toy model in `launchGaps.ts`); the 132 SMs of an H100 right after a launch, each filled with its resident warps (grid, threads per block, registers, shared memory sliders; presets for well filled, too little work, oversized blocks; logic in `smFill.ts` on `occupancy.ts`, checked against NVIDIA's `ncu_occupancy`) |
| `TransformerRoofline`, `MatmulTraffic` | `src/utils/roofline/` | Every operation of one Llama-style decoder block as a numbered point on an H100's roofline, above a table of FLOPs, bytes, compute and memory time and share of the block: full pass or decode step, attention scores fused or stored in HBM, batch / length / width sliders, best possible MFU (model in `rooflineModel.ts`, checked against Table 1 of arXiv 2402.16363); static picture of the three matmuls training does for Y = XW, read and written matrices coloured |
| `ScalingLab` | `src/utils/scaling/ScalingLab.astro` | The fitted language-model loss E + A/N^α + B/D^β as a choice of model size: `mode="budget"` shows the loss from too few parameters, from too few tokens and their sum along a fixed training budget (budget and size sliders); `mode="lifetime"` shows training, serving and total FLOPs of models of equal loss (tokens-served slider); refitted or original Chinchilla constants (model in `scaling.ts`, checked against SciPy) |
| `GpuGemmDataflow` | `src/utils/gpu/GpuGemmDataflow.astro` | Step-through tiled GEMM on one SM |
| `FlashBackwardSteps` | `src/utils/gpu/FlashBackwardSteps.astro` | Step-through of FlashAttention's backward pass on 4 queries × 4 keys in 2 × 2 tiles: dS filling the score matrix one column of tiles per thread block, dK and dV below their columns, dQ shared beside the rows, and the current tile's S, P, dP, dS (logic in `flashBackward.ts`, checked against PyTorch autograd and finite differences) |
| `SoftmaxOverlap` | `src/utils/gpu/SoftmaxOverlap.astro` | Timeline of the tensor cores and exponential units for FlashAttention's inner loop in order, with ping-pong warpgroups or a two-stage pipeline; head dimension and FP16 / FP8 buttons, best possible tensor-core share (model from H100 peak rates in `softmaxOverlap.ts`, checked against its closed form) |
| `WarpSplit` | `src/utils/gpu/WarpSplit.astro` | Static pair: four warps sharing a tile by keys (partial sums to add) or by queries (own rows) |
| `BlockedLayout` | `src/utils/gpu/BlockedLayout.astro` | A 1-D Triton `#ttg.blocked` layout as a grid of elements coloured by warp; controls for BLOCK_SIZE, num_warps, before/after Coalesce, n_elements (mask) and pointer alignment; hover a thread for its elements, load vector width and `ld.global` lines (logic in `blockedLayout.ts`, checked against Triton 3.8.0) |
| `MmaPartitionSteps` | `src/utils/gpu/MmaPartitionSteps.astro` | Step-through derivation of a CuTe MMA partition, from the whole matrix to one thread's fragment (`tCsA`, `tCgC`) or a wgmma descriptor tensor (`tCrA`), with the mode each step adds highlighted; presets for Ampere `mma.sync` m16n8k16 and Hopper wgmma m64n256k16, a thread picker and hover readout (logic in `mmaPartition.ts`) |
| `BlockMaskExplorer` | `src/utils/attention/BlockMaskExplorer.astro` | FlexAttention's BlockMask on a small sequence: element mask cut into full / partial / empty blocks, the `kv_num_blocks` / `kv_indices` / `full_kv_*` tensors (or transposed `q_*` for backward), and one program's tiles numbered in the order the Triton template visits them with `get_offset_for_next_block`'s jumps; mask preset, length, block, tile and pass controls (logic in `blockMask.ts`, checked against `create_block_mask` from torch 2.13.0) |
| `FlexKernelSteps` | `src/utils/attention/FlexKernelSteps.astro` | Step-through of one program of FlexAttention's forward template on 8 tokens (ALiBi `score_mod`, causal `mask_mod`): highlighted code line, per-tile scores, `score_mod`/`mask_mod` output, base-2 online-softmax state (`m_i`, `l_i`, `alpha`, `p`, `acc`) and the epilogue vs a dense reference (logic in `flexKernel.ts`, checked against `math_attention`) |
| `ReachExplorer` | `src/utils/attention/ReachExplorer.astro` | Which earlier tokens each query of a 96-token layer reads: full attention, DeepSeek sparse attention, NSA or a Mamba-2 state (tabs); map of queries × keys with the chosen query's row enlarged (full attention's weights, index scores or block summaries, keys read, decay), work and weight covered (synthetic tokens, the papers' selection rules in `reach.ts`) |
| `LayerStrip`, `RotaryDials` | `src/utils/attention/` | The layers of a hybrid model as coloured cells from a pattern string; rotary pairs as dials before and after position interpolation and YaRN, with unseen angles in red (`yarn.ts`, checked against the authors' code, Transformers and DeepSeek-V3.2). Cost models of DSA, NSA and hybrids in `longContext.ts` |
| `PtxTrace` | `src/utils/gpu/PtxTrace.astro` | Step-through PTX on an 8-lane warp: listing with the issuing line and per-line lane chips, a lane × register table (ran / guard-false / not issued), stores, and an issue-slot efficiency count; shows divergence, `selp` if-conversion and `shfl.sync` (interpreter for a PTX subset in `ptxSim.ts`, programs in `ptxFigures.ts`) |
| `PtxAnatomy` | `src/utils/gpu/PtxAnatomy.astro` | One PTX instruction as coloured chips (guard, opcode, modifiers, types, operands); hover or tap a chip for its meaning |
| `LinearLayoutExplorer` | `src/utils/layout/LinearLayoutExplorer.astro` | A Triton linear layout (blocked, mma accumulator / operand, broadcast, slice, shared unswizzled / XOR-swizzled presets) as a tensor grid labelled by thread + register or offset beside its F2 matrix (columns per input bit grouped register / lane / warp, rows per output bit); hover a cell or click a column header to see the XOR of bases; property line (injective, zero bases, Definition 4.10 form, vector width); preset select (logic in `linearLayout.ts`, a port of Triton 3.8.0's `LinearLayout` + `LinearLayoutConversions.cpp` checked against its unit tests; presets in `linearLayoutFigures.ts`) |
| `ConversionTable` | `src/utils/layout/ConversionTable.astro` | Layout conversions as Triton's `minimalCvtLayout` computes them, with the lowering `ConvertLayoutOpToLLVM` picks (no-op, register permutation, warp shuffles, shared memory) |
| `ShuffleSteps` | `src/utils/layout/ShuffleSteps.astro` | Step-through warp-shuffle conversion from the linear-layouts paper (Section 5.4): source / destination lanes × registers tables, the sets V, I, E, F, G, R, and per round the arrows from source to destination register with a send / receive check |
| `SwizzleBanks` | `src/utils/layout/SwizzleBanks.astro` | Shared memory as 128-byte lines × 32 banks for a store in layout A and load in layout B: unswizzled, Triton XOR swizzles or the paper's optimal swizzle (port of `GenericSwizzling.cpp`); pick store / load and an instruction to see the lanes' cells and conflicting banks; table of instructions × vector width and wavefronts (bank model checked against the paper's Lemma 9.4) |
| `FeedForward`, `NeuralNetworkGraph`, `SelfAttention` | `src/utils/neuralnetwork/` | Networks, weights and attention (nodes can reserve a `tray` for overlays and take an `icon` from `nnIcons.ts`; `keepOutputOrder` and `rankSep` tune the layout; `look="glass"` gives gradient nodes with an accent bar) |
| `LogicalDistributedTopology` | `src/component/ProcessGroup/LogicalDistributedTopology.astro` | A training job's TP/CP/EP/DP/PP groups, with hop counts |
| `TopologyExplorer` | `src/component/ProcessGroup/TopologyExplorer.astro` | Interactive Megatron-style topology: reader edits the order string (drag chips), each dimension's size and on/off, GPUs per node and node count; logical view (PP × DP × CP × TP) beside a physical view of nodes in pods with ToR, spine and core switches (`network.ts`; clicking ranks selects them, and the physical view then shows only their nodes, pods and the switches on the routes between them; the table gives each dimension's farthest hop; a node view below draws the hovered rank's node from `nodeTopology.ts`: CPU sockets / NUMA, PCIe switches, GPUs with NICs and optional NVSwitch), drawn on canvases that render only what is visible (scroll, drag, zoom, full screen, go to rank, a grip under each view to resize it and a column splitter and an Equal sizes button in full screen; tested at 100,000 nodes), coloured by node or compute time with an injectable straggler and a checkbox + millisecond slider that keeps only stages, replicas and nodes slower than the threshold (`slowParts`), plus a per-dimension stride / nodes-spanned table (logic in `topologyExplorer.ts`, checked against Megatron's `RankGenerator`) |
| `PhysicalClusterTopology` | `src/utils/distributed/PhysicalClusterTopology.astro` | Servers, switches and links of a cluster |
| `CollectiveSteps` | `src/utils/distributed/CollectiveSteps.astro` | Step-through broadcast, reduce, reduce-scatter, all-gather, all-reduce, all-to-all with α–β cost |
| `RingAttentionSteps` | `src/utils/distributed/RingAttentionSteps.astro` | Ring attention round by round on 2–4 ranks: each rank's queries against the key/value block it holds (coloured by home rank, masked pairs grey), the whole attention matrix filling in, and time bars with waiting hatched; contiguous / paired (Megatron) / striped token placement and causal-mask controls (logic in `ringAttention.ts`, pair counts checked against NumPy; cost model of ring, Ulysses and sharded-cache decode in `contextParallelFigures.ts`) |
| `PipelineSchedule` | `src/utils/distributed/PipelineSchedule.astro` | Pipeline-parallel schedules as timelines; `splits` adds tabs of uneven stages (relative cost per device) with the bubble left as m → ∞ |
| `PipelineServing` | `src/utils/distributed/PipelineServing.astro` | A pipeline while serving, no backward pass: `mode="decode"` shows batches taking turns on the stages, each waiting for its own last token; `mode="prefill"` shows one prompt's chunks following each other; batches / chunks, stages and hop sliders, time per token or to first token, GPU busy (logic in `pipelineServing.ts`, checked against the closed forms) |
| `FabricLab` | `src/utils/distributed/FabricLab.astro` | A small cluster network under traffic: 16-host fat tree, the same tree 2:1 oversubscribed, or a 72-host dragonfly; one route with its switches and equal paths (host sliders, click a host), or the load of every link when all send to all or every pod to the next, shortest or via a third group; speed each host keeps and bisection (model in `fabric.ts`, bisections checked by exhaustive search and an integer program) |
| `GoodputLab` | `src/utils/distributed/GoodputLab.astro` | Goodput of a cluster as four shrinking bars (all GPU time → given to jobs → training saved → at the chip's peak) with the losses of each stage; nodes, failure rate, checkpoint interval and pause, recovery, scheduling and program goodput sliders, time between failures (exact renewal model in `goodput.ts`, checked by simulation) |
| `CommOverlap` | `src/utils/distributed/CommOverlap.astro` | One data-parallel training step as a timeline, compute lane above network lane(s): `mode="ddp"` all-reduces gradient buckets (layers per bucket, latency and communication sliders), `mode="fsdp"` gathers and reduce-scatters per layer without prefetch, with prefetch, keeping parameters, or as HSDP; readout of step time and GPU waiting (model in `commOverlap.ts`, checked against the closed form for equal buckets) |
| `CutMap` | `src/utils/distributed/CutMap.astro` | The six cuts of a transformer (DP, FSDP, TP, PP, EP, CP) over four GPUs, one tab each: who works on which tokens (sequences × blocks) beside who stores which weights (layers × attention and MLP slices), grey where every GPU has it; built at build time (`cutMap.ts`) |
| `MeshPlanner`, `ServingPlanner` | `src/utils/distributed/` | Training planner for dense Llama 3 shapes on H100s: model, tokens per sequence, batch, GPUs, TP / CP / PP / microbatch sliders (DP takes the rest), state policy (DP, ZeRO-1, FSDP), recomputation and NVLink reach; memory of the fullest GPU against 72 GB (weights, optimizer, gathered layers, activations) and the step split into compute, recompute, bubble and each cut's communication with bytes sent, between its no-overlap and full-overlap bounds, MFU; presets and a search for the fastest mesh that fits. Serving table of TP 1 / 2 / 4 / 8 and TP 8 × PP 2 replicas: most sequences within memory and a time-per-token target, tokens per second per GPU (model in `meshPlanner.ts`, checked against an independent loop-based recount in Python on 3,000 random plans) |
| `MoeRouters` | `src/utils/distributed/MoeRouters.astro` | Six MoE routers (softmax top-k, Switch, sigmoid + bias with a bias-update slider, expert choice, Sinkhorn, hash) on one 8-token batch: scores, chosen experts, gates, load per expert |
| `MoeDispatchSteps` | `src/utils/distributed/MoeDispatchSteps.astro` | Step-through MoE dispatch and combine on one device, fixed capacity (padding, dropped copies) vs dropless (sort + grouped GEMM) |
| `MoeEpSteps` | `src/utils/distributed/MoeEpSteps.astro` | Step-through of one MoE layer at EP = 4 as Megatron-LM (all-to-all), DeepSpeed (fixed capacity), DeepSeek/DeepEP (two-hop RDMA + NVLink), vLLM (all-gather + reduce-scatter) or SGLang (all-reduce) runs it (`flow` prop): token-copy chips move through a NeuralNetworkGraph (one column per rank) while the matching code line is highlighted; hovering an edge shows the tensor on it as a matrix with axis titles and shape, hovering a node shows its equation |
| `ParallelGraph` | `src/utils/distributed/ParallelGraph.astro` | A distributed computation from a JSON spec (`parallelGraph.ts`; example `graphs/moeExample.json`): `parallel_config`, `operations` (PyTorch operators, collectives, inputs/outputs) and `tensors` (edges). Draw.io-style boxes with each rank's (DP, TP, PP, EP); hover an edge for its tensor as a matrix with shape, a node for its equation |
| `ModuleGraph` | `src/component/ModuleGraph/ModuleGraph.astro` | A PyTorch module as its dataflow graph, from nested JSON (`moduleGraph.ts`; example `megatronMoe.json`): modules with `inputs`, `operations` (ops and submodules, any order) and `outputs`, referencing tensors by name. Lowered to nodes (tagged with their dotted module name) and tensor edges; modules drawn as nested boxes, function calls that run several ops (`"type": "function"`, e.g. `_AllToAll.apply`) as dashed boxes. Cards, icons and wires follow `DependencyGraph`'s look (no shared code). Wires bundle: edges into one node join a trunk, edges from one source share one. Hover an edge for its tensor as a matrix, a node for its equation, input/output shapes and optional `weights` (value histogram, singular values, numerical / effective / stable rank, to spot rank collapse); the root's `symbols` explains names in symbolic shapes. `program` takes a torch.export graph (`models/model.json` of a `.pt2`) instead of `spec`, nested by `nn_module_stack` (`exportedProgram.ts`; innermost modules become cards, view/cast ops are skipped), and `parameterStats` stitches per-parameter rank, histogram and moments onto it before lowering (example `models/qwen3GuardStream4B.json`); box labels show a rank grid of every weight inside. Self-contained |
| `ModelExplorer` | `src/utils/modelexplorer/ModelExplorer.astro` | A live PyTorch model from the FastAPI server in `server/model_explorer` (must be running; not part of the static site): load a zoo model (logreg / MLP on 2-D points, CNN on 12 × 12 shapes, 2-layer Qwen-style transformer on sort / reverse) on a dataset, its `torch.fx` graph drawn as nested module boxes and op cards on a canvas (pan, zoom, collapse; hierarchical dagre layout per module), click an op to see its weights as heat maps and pick two scalars as X / Y, the loss over them as a WebGL surface (`SurfaceChart`, split mean or one input, log scale), clicking the surface / sliders / rolling downhill moves the two weights and shows one chosen input's output, loss, the split's loss and accuracy and the clicked node's activation (library `src/lib/model-explorer`; server checked by `python -m model_explorer.selftest`: vmap surface = loop = plain loss) |
| `MegaKernelSteps` | `src/utils/distributed/MegaKernelSteps.astro` | Step-through of a fused kernel on a tiny example: the code on top with the executing line highlighted, below it the input tensors → operation → output tensors with their values (here DeepGEMM's Mega MoE) |
| `SequenceSteps` | `src/utils/payments/SequenceSteps.astro` | Step-through sequence diagram (participants, messages, replies, lost messages) |
| `BoxDiagram` | `src/utils/payments/BoxDiagram.astro` | Clickable boxes-and-arrows diagram on a grid: architectures, state machines, deployments |
| `UmlClassDiagram` | `src/utils/uml/UmlClassDiagram.astro` | UML class diagram on a grid: three-compartment classes (stereotype, attributes, methods), composition / aggregation / association / dependency / inheritance / realization lines with a legend, click a class for its note; `wide` extends into the margin column (layout in `umlClass.ts`) |
| `DependencyGraph` | `src/utils/graph/DependencyGraph.astro` | Code or build dependency graph laid out by dagre: icon cards, bare icons, placeholders, junctions, right-angled (optionally directed) wires, clickable active node, dark/light theme |
| `ShardRouting` | `src/utils/payments/ShardRouting.astro` | Keys placed on shards by range, hash mod N or bucket directory, with keys moved when a shard is added |
| `PagedKvCache` | `src/utils/inference/PagedKvCache.astro` | Contiguous vs paged KV-cache allocation of a request stream |
| `DecodeStepKernels` | `src/utils/inference/DecodeStepKernels.astro` | Step-through of one decode step of two requests sharing a prefix (head dim 2, 4-token pages): pipeline chips from scheduler to sampler, condensed kernel code with the running lines, the KV pool (vLLM blocks or SGLang slots) with writes and the tile being read outlined beside the block tables / `req_to_token` rows, and per-step tables: slot arithmetic, online-softmax state per page (vLLM paged FlashAttention) or SGLang Triton split-KV stage 1 partials and stage 2 LSE merge; `engine` prop (logic in `decodeStep.ts`, outputs checked against torch SDPA) |
| `KvWriteMap` | `src/utils/inference/KvWriteMap.astro` | One token's K and V written into the cache thread by thread: vLLM's `reshape_and_cache_flash` (default LBNHC page, warp per head) or SGLang's `store_kvcache_kernel` (k_buffer / v_buffer rows); threads coloured by head or idle, input vectors, destination page; hover for byte offsets (logic in `kvWriteMap.ts`, strides checked with PyTorch) |
| `BatchTimeline` | `src/utils/inference/BatchTimeline.astro` | Tokens per request per step under vLLM-style (token budget) or SGLang-style (prefill first) batching, or `policy="static"` request-level batching with finished requests still holding their slot; `maxSeqs` caps the running requests |
| `PrefillStall` | `src/utils/inference/PrefillStall.astro` | A long prompt joining requests that are decoding, on a time axis: engine steps drawn to length, token arrivals with the longest gap marked, and the new request's time to first token; buttons pick the token budget per step or the whole prompt at once (best-case roofline step model in `prefillStall.ts`, Llama 3 8B on an H100, checked by an independent script) |
| `SpecRoundSteps`, `AcceptanceLab`, `SpeculationLab` | `src/utils/inference/` | Speculative decoding: step-through of one round on two toy bigram models (draft, target pass, ratio test per draft, replacement or bonus word, KV-cache slots; three fixed rounds or random ones, and 1,000 rounds tallied against the target); overlap of target and draft distribution under temperature with the share of drafts kept by three rules; best-case speed-up against the number of drafts for Llama 3 8B on an H100 with acceptance, draft size, batch and cache controls (logic in `speculative.ts`, checked in Python by exact enumeration and simulation; `treeFigure` in `specFigures.ts` draws a draft tree and its attention mask with `AlgoSteps`) |
| `BlockPoolSteps` | `src/utils/inference/BlockPoolSteps.astro` | Step-through vLLM block pool: ref counts, block hashes, free queue, prefix hits and eviction |
| `RadixTreeSteps` | `src/utils/inference/RadixTreeSteps.astro` | Step-through SGLang radix cache over a token-slot pool: match, split, lock, insert, evict |
| `PagedAddress` | `src/utils/inference/PagedAddress.astro` | Hover a token to follow it through a block table (or `req_to_token` row) to its KV slot |
| `OverlapTimeline` | `src/utils/inference/OverlapTimeline.astro` | CPU/GPU timeline of a serving loop with and without overlapped scheduling |
| `TokenStrip` | `src/utils/inference/TokenStrip.astro` | A prompt as token chips (text, id, kind), runs of repeated tokens, KV-block markers, switchable views |
| `NegativeSamplingExplorer` | `src/utils/probability/NegativeSamplingExplorer.astro` | Rare-events data with uniform or optimal negative sampling: histogram of kept negatives, π(x), and naive / IPW / log-odds-corrected fits with a repeat-and-compare-to-theory button |
| `AbcExplorer` | `src/utils/training/AbcExplorer.astro` | abc-parametrizations of an L-hidden-layer MLP (Tensor Programs IV): reader sets exponents a, b, c or picks SP / NTP / mean field / μP; shows each quantity's width-growth exponent on a number line, per-layer init variance and LR exponents, the Theorem 3.3 stability conditions and the verdict (unstable, trivial, kernel regime, feature learning), with the a+θ, b−θ, c−2θ symmetry buttons (logic in `abcParametrization.ts`) |
| `TaylorSeries` | `src/utils/manim/TaylorSeries.astro` | Taylor polynomials of sin, cos, eˣ or ln(1 + x) about a centre a, built up one non-zero degree at a time as a step-through animation (formula top left, captions per step, error sweep \|f − P_N\| at the end); reader picks function, centre and max degree. Drawn with the manim port in `src/lib/manim` (Mobject / VMobject / Axes / Tex via KaTeX, Transform, Write, `.animate`, updaters, `ScenePlayer` with step buttons and scrubber; see `src/lib/manim/index.ts`); maths in `taylorScene.ts` |
| `PcaExplorer` | `src/utils/statistics/PcaExplorer.astro` | 2D PCA: turn a line through the mean with a slider and see projections, residuals, variance kept vs mean squared distance (and both against the angle), snap to PC1/PC2; `mode="scatter"` plots scores coloured by group (logic in `pca.ts`) |
| `ScreeningPopulation`, `JointCounts` | `src/utils/probtheory/` | Bayes' theorem on a 1000-person screening population (prevalence / sensitivity / false-positive sliders, "only positives"); sum and product rules from N samples in an L × M count grid with marginal and conditional histograms, hover a cell for the rules with its counts (logic in `probTheory.ts`) |
| `GaussianLikelihood`, `MlBias`, `MapRegression` | `src/utils/probtheory/` | Gaussian likelihood as product of heights beside a draggable ln p heat map over (µ, σ²); step-through bias of σ²_ML over repeated data sets with running means vs (N − 1)/N; polynomial fit of noisy sin 2πx by ML or MAP (ln λ slider, order select) with ±σ_ML band, sideways p(t \| x0) and coefficient table |
| `DensityTransform`, `EntropyCoding`, `JensenChord`, `GaussianKl`, `InfoBars` | `src/utils/probtheory/` | Density vs function under a change of variable (sigmoid or linear map, mode shift, histogram of pushed samples); editable discrete distribution with entropy and Huffman code table; convex function and chord (Jensen); KL between two Gaussians with signed integrand, closed form vs numeric, reverse KL; information diagram of H[x], H[y], H[x\|y], H[y\|x], I for an editable 2 × 2 joint |
| `Gaussian2D`, `BiasVarianceFits`, `ElboBars` | `src/utils/probtheory/` | 2-D Gaussian with Δ = 1, 2 ellipses, √λ-scaled eigenvectors and marginal vs conditional p(x₂ \| x₁ = a) (σ₁, σ₂, ρ, a sliders); bias² / variance of 100 regularised Gaussian-basis fits of sin 2πx against ln λ with 20 fits and their average; ln p(x) = ELBO + KL on a two-component latent model with q(z = 1) and x sliders and a set-q-to-posterior button (logic in `probTheory.ts`) |
| `GraphDispatch` | `src/utils/compiler/GraphDispatch.astro` | Which CUDA graph vLLM (FULL / PIECEWISE / none) or SGLang (full decode / breakable prefill / eager) replays for one step of a 3-layer decoder: engine, batch kind and token-count controls; op chips tinted by graph segment or dashed when eager, padded capture size and the reason (rules in `graphDispatch.ts`) |
| `EagerModeSteps` | `src/utils/tpu/EagerModeSteps.astro` | Step-through of one small PyTorch loop cut into TPU executables under TorchTPU strict eager, defer-and-fuse, `torch.compile` or PyTorch/XLA lazy tensors (mode picker): program with the issuing line highlighted, op chips (future / deferred / coloured by executable), executables table with trigger and compiled / cache hit / reused, running counts (logic in `deferredExecution.ts`, incl. a port of TorchTPU's repeated-op detector from `events_queue.cc` at 02cc8fe) |
| `PallasGridSteps` | `src/utils/pallas/PallasGridSteps.astro` | Step-through of a Pallas `pallas_call` grid at block granularity: each operand drawn as its array of blocks with the block its index map picks outlined, per-block copy counters, and a readout of `program_id`, each `index_map(...)` result and whether the block is copied HBM → VMEM, reused, kept in VMEM or written back; skipped (`pl.when`) grid points hatched and revisited output blocks flagged as errors; presets add, matmul, gemv, softmaxLong, flashCausal, badSum (copy rules of JAX's TPU interpreter in `pallasGrid.ts`, counts checked against `InterpretParams` at jax 0.12.1) |
| `PipelineTimeline` | `src/utils/pallas/PipelineTimeline.astro` | Gantt chart of the HBM ↔ VMEM pipeline around a kernel body: DMA lane (copy-in / copy-out) and compute lane, 1 / 2 / 3 buffer tabs, copy-in, compute, copy-out and step-count sliders, total vs the N · max(t_compute, t_in + t_out) bound and compute idle time (model in `pipelineTimeline.ts`) |
| `SelectionDag`, `TilingSteps` | `src/utils/compiler/` | LLVM instruction selection from real `llc -debug-only=isel` dumps: `SelectionDag` steps through one block's SelectionDAG phase by phase with new or changed nodes outlined (`example`, or `stages` + `target` for any backend); `TilingSteps` covers a DAG with instructions one at a time, listing the patterns that match at each root with their TableGen complexity and the assembly so far (data type and a build-time exact-cover check in `tiling.ts`; figures for x86-64 and AArch64 in `cpuSelectData.ts`) |
| `AsmPair` | `src/utils/compiler/AsmPair.astro` | One function's x86-64 and AArch64 assembly side by side with instruction and byte counts, `mark` to tint instructions (listings from `llc` in `cpuSelectData.ts`, `asmPairs`) |
| `MinCutSteps` | `src/utils/compiler/MinCutSteps.astro` | Step-through max-flow / min-cut on a node-capacitated network (augmenting paths, saved nodes), as built by AOTAutograd's partitioner |
| `JaxprSteps` | `src/utils/compiler/JaxprSteps.astro` | Step-through program transformation: source or jaxpr being read (top), jaxpr being written (bottom), table of tracers / primals / cotangents per step |
| `InverseCdfSampler`, `BoxMullerMap` | `src/utils/sampling/` | Transformation method y = h⁻¹(z) step by step (exponential / Cauchy); Box–Muller disc-to-plane map with hover and pooled histogram |
| `RejectionSampler`, `AdaptiveRejectionSteps` | `src/utils/sampling/` | Rejection sampling under k q(z) with a k slider (gamma/Cauchy or Gaussian preset); step-through adaptive rejection sampling with tangent envelope and piece table |
| `ImportanceResampler` | `src/utils/sampling/` | Importance weights as stems, SIR resampled histogram, ESS, σq and L sliders |
| `MarkovChainSteps` | `src/utils/sampling/` | Discrete Metropolis chain: marginal converging to p★, probability-flow arrows showing detailed balance, transition table |
| `Chain2D` | `src/utils/sampling/` | Metropolis / Gibbs (with over-relaxation α) / Langevin on a correlated 2D Gaussian: moves, trace, acceptance, sd, autocorrelation time |
| `BayesNetSampler` | `src/utils/sampling/` | Sprinkler network: ancestral, logic sampling, likelihood weighting with running estimate vs exact |
| `EbmTraining` | `src/utils/sampling/` | 1D energy-based model trained with Langevin samples (persistent or contrastive divergence), energy, densities, the two expectations of the likelihood gradient |
| `AlgoSteps` | `src/utils/algorithms/AlgoSteps.astro` | Step-through of any algorithm on a small input, from plain data (`AlgoFigure` in `algoScene.ts`): each step is a note plus panels, where a panel is a grid of toned cells, a node-link graph (circles or boxes, directed / dashed / labelled edges) or an x-y plot (curves, points, rectangles, polygons with `plane`). Frames are SVG drawn at build time and stacked, so the height is constant. 20 figures for the competitive programming post in `competitiveFigures.ts` (running maximum, binary search on the answer, greedy order, BFS, partition DP, Dijkstra on states, lazy segment tree, matrix power, Grundy values) and `competitiveFiguresAdvanced.ts` (matching, min cut, 2-SAT thresholds, centroid decomposition, polygon chords, convex hull trick, divide and conquer optimisation, suffix automaton, convolution, regret heaps), each computed by running the algorithm. Also used for vLLM's async scheduling with speculative decoding (`src/utils/inference/asyncSpec.ts`, CPU plan against GPU positions) and its hybrid KV cache pool (`hybridPool.ts`, checked against vLLM's `KVCacheManager`) |
| `MatchingSteps`, `BookIndexSteps` | `src/utils/orderbook/` | Order book: step-through price-time matching of an 11-message example on a bid / ask ladder (chips sized by quantity, consumed orders struck through, trades listed; logic in `orderBook.ts`, a port of the post's C++ engine checked against its output); step-through of Selph's tree of limits (sideways tree per side, intrusive order FIFOs, order id → pool slot index) through two cancels and an add (states in `orderBookFigures.ts`) |
| `VectorSearch`, `TickSearch`, `BookBench` | `src/utils/orderbook/` | Step-through search in a best-at-the-back sorted vector (linear from the back, `std::lower_bound`, branchless; `keys`, `target`, `kind`); next best level in a flat tick array by walking or with a two-level bitmap (`bitmap`); bar / column charts of the C++ order book benchmark (`chart="ns" \| "gap" \| "depth"`, data in `orderBookBench.json`) |
| `CoreDiagram` | `src/utils/cpu/CoreDiagram.astro` | CPU core or socket block diagrams behind tabs (one `BoxDiagram` per tab, click a block for its note); data for Golden Cove, Zen 4, Neoverse V2 and two socket layouts in `cpuFigures.ts` |
| `CellSteps`, `BankTimeline` | `src/utils/hbm/` | Step-through of one DRAM cell read or written: circuit (access transistor, bitline pair, equaliser, sense amplifier, column switch) coloured by voltage above simulated waveforms (`dramCell.ts`; charge sharing exact, time constants illustrative); command timeline of one HBM pseudo-channel (row / column commands, bank states, data bus) for five access patterns at 6.4 or 9.6 Gb/s with data-bus utilisation (scheduler `pseudoChannel.ts`, gem5's HBM3 timings, rules fuzz-checked) |
| `StackSteps`, `BandwidthBars` | `src/utils/hbm/` | Step-through of a request through a GPU + HBM package cross-section (controller, PHY, interposer, base die, TSVs, bank) from a `steps` list; bandwidth bars for DDR5, GDDR7 and each HBM generation with pin-count / pin-rate sliders (data in `hbmFigures.ts`) |
| `OooSteps` | `src/utils/cpu/OooSteps.astro` | Step-through of a short program on a toy out-of-order core: instructions × cycles diagram (renamed, waiting, executing, done, retired), ROB slots and port use per cycle, ROB-full stalls (model in `ooo.ts`) |
| `SpeedupBars` | `src/utils/cpu/SpeedupBars.astro` | Before/after bars for several optimisations on a log scale with the speed-up per row (build-time SVG) |
| `BranchSteps`, `CacheSets` | `src/utils/cpu/` | One branch's outcomes under a 2-bit counter vs a history-indexed counter table (`branch.ts`); strided lines placed in a set-associative cache's sets × ways with over-subscribed sets and an address tag / set / offset split, with cache, stride and count controls (`cacheSets.ts`) |
| `PayoffMatrix` | `src/utils/gametheory/PayoffMatrix.astro` | A bimatrix game as a payoff table: best responses underlined and pure Nash equilibria outlined with a hover readout of who would deviate (`mode="br"`), step-through iterated elimination of strictly dominated strategies incl. dominance by a two-strategy mixture (`mode="iesds"`), or a joint distribution in the cells with its correlated-equilibrium obedience table (`mode="dist"`); games in `gameTheory.ts` |
| `MixedBestResponse` | `src/utils/gametheory/MixedBestResponse.astro` | Mixed strategies in a 2 × 2 game: both best-response correspondences on the (q, p) square with Nash equilibria, each pure strategy's payoff against the other's mixture, p/q sliders and a game picker; `field` adds Nash's map from the existence proof as arrows |
| `GameTree` | `src/utils/gametheory/GameTree.astro` | Extensive-form game tree (players, chance nodes, information sets, leaf payoffs): step-through backward induction, or `mode="static"` with given actions highlighted (e.g. a signalling-game PBE); nodes may carry fixed positions (`at`) |
| `RepeatedGame` | `src/utils/gametheory/RepeatedGame.astro` | Repeated Prisoner's Dilemma between two of seven strategies (TFT, grim, WSLS, ...) as C/D chips with payoffs, noise and δ sliders, average and discounted payoffs; `tournament` adds a round-robin table |
| `SimplexDynamics` | `src/utils/gametheory/SimplexDynamics.astro` | Generalised Rock–Paper–Scissors on the simplex: replicator field and trajectories (win/lose sliders, click to start), symmetric fictitious play, or Hedge self-play (current vs average mixture) |
| `GaleShapleySteps` | `src/utils/gametheory/GaleShapleySteps.astro` | Step-through deferred acceptance with preference lists, held offers, accepted/rejected proposals and the blocking pairs of the result; `receiversPropose` runs the other side |
| `PayoffRegion` | `src/utils/gametheory/PayoffRegion.astro` | Static payoff-space plot: feasible polygon or frontier, minmax point with the individually rational part shaded (folk theorem), labelled points, Nash-product level curves (bargaining) |
| `BraessNetwork` | `src/utils/gametheory/BraessNetwork.astro` | Braess's paradox on the four-node network: toggle the zero-cost road, set route shares, route times and whether drivers would switch |
| `DiffusionStrip`, `DiffusionTimeline`, `Diffusion2D` | `src/utils/diffusion/` | Denoising diffusion on exactly solvable mixture-of-Gaussian data: a static strip of 2-D snapshots along the forward chain with q / p_θ arrows; a 1-D forward or reverse process (heat map of exact q(x_t) over t with particle paths, histogram vs exact density at t, linear/cosine schedule, DDPM/DDIM and step count); a 2-D ring or moons sampler with score arrows and x_t → E[x₀ | x_t] lines. Samplers use the exact denoiser (logic in `diffusion.ts`) |
| `ReverseStepLab`, `GuidanceLab` | `src/utils/diffusion/` | One reverse step on two-bump 1-D data: the exact q(x_{t−1} \| x_t) against the Gaussian a model with a perfect network uses, with β and x_t sliders and the share of misplaced probability (logic in `reverseConditional.ts`, checked against numerical integration); guided sampling of a wanted class whose second blob overlaps another class, guidance scale λ slider, samples from fixed starting noise, classifier probability, share in the overlapping blob and spread (logic in `guidance.ts`, the guided score checked against the classifier's gradient) |
| `BetaUpdateSteps` | `src/utils/bayes/BetaUpdateSteps.astro` | Step-through Beta–Bernoulli updating: flip chips, prior / scaled likelihood / posterior with shaded 95% credible interval, MLE and mean markers, a/b sliders and prior presets (uniform, Jeffreys, weak, strong, sceptical); readouts show the shrinkage weight (logic in `bayes.ts`) |
| `BayesOptSteps` | `src/utils/bayes/BayesOptSteps.astro` | Step-through Bayesian optimisation of a 1-D black box (negated Forrester): GP mean, ±2σ band, evaluations and incumbent on top, acquisition below (EI, PI, UCB or Thompson sample) with its argmax; ξ/κ and length-scale sliders (logic `runBo` in `bayes.ts`, checked against scikit-learn) |
| `GridWorld` | `src/utils/rl/GridWorld.astro` | Zhao's RL grid world (5 × 5 book grid or 2 × 2; forbidden / target cells, five actions): `mode="policy"` draws a policy (arrow length ∝ π(a|s)) with v_π, hover for q_π, optional trajectory; `evaluate` steps through iterative policy evaluation with the Bellman update on hover; `optimal` solves the BOE live with γ, r_forbidden and add-β sliders, hover for q*; `values` shows any per-cell numbers tinted, with an optional comparison (logic `gridWorld.ts`, drawing `gridDraw.ts`, checked against the book's Figures 2.7, 3.4, 8.6 and NumPy) |
| `DpSteps` | `src/utils/rl/DpSteps.astro` | Step-through value iteration, policy iteration or truncated policy iteration (j slider) on the book grid: v_k and greedy π_k, ‖v_k − v*‖∞ of all three against k, sweep counts |
| `TdLearning` | `src/utils/rl/TdLearning.astro` | Live tabular Q-learning or Sarsa on the book grid (one long episode, ε-greedy behaviour, ε and α sliders, 1–2000 steps per frame): greedy policy and max_a q, visit tint, agent trail, RMSE vs v* curve, readout of the latest TD update (`makeTdLearner` in `gridWorld.ts`) |
| `PolicyGradientLab` | `src/utils/rl/PolicyGradientLab.astro` | REINFORCE on two slot machines with fixed payouts: the two possible one-play gradient estimates with their average and spread, above 40 learners trained with them; sliders for the starting P(A) and the baseline, buttons for no / average / variance-free baseline, add 10 to both payouts (logic in `policyLab.ts`, checked against finite differences) |
| `CartPoleLab` | `src/utils/rl/CartPoleLab.astro` | A pole balanced on a cart by a small recorded policy network at five moments of training: step or play an episode, knock the pole, new episode; below it the critic's forecast of the steps to come against what came (`critic={false}` hides it). Physics and networks in `cartPole.ts`, checked against Gymnasium's formulas and PyTorch; weights in `deepRlData.ts` |
| `ReductionTree` | `src/utils/rl/ReductionTree.astro` | One K = 256 dot product (eight 32-product chunks) summed as Megatron's NCCL ring (BF16 per hop), vLLM's one-stage custom all-reduce (FP32, round once) or RL-Kernel's mid-split K tree at TP = 1/2/4/8 (BF16 at every node, rank subtrees + fixed-tree all-reduce); tabs (`modes`, `initial`), nodes coloured by computing rank, dashed = collective, results table with BF16 bits vs the exact sum (exact BF16/FP32 emulation in `reductionTree.ts`, checked against a NumPy emulation) |
| `AdvantageSteps` | `src/utils/rl/AdvantageSteps.astro` | Advantage estimators of LLM RL on a small batch (responses × tokens, grouped by prompt, green = pushed up / red = down): GRPO, Dr. GRPO, RLOO, OPO, REINFORCE++ (+ baseline), ReMax, pass@k, PPO's GAE; estimator tabs, stage chips (rewards → baseline → std → advantage → broadcast, or values → δ → λ-advantage → whiten), click a reward to flip it, hover a token for its arithmetic; `estimators`, `initial`, `stage` props (logic in `llmAdvantage.ts`, a port of verl's `core_algos.py` at bb7ae42 checked against it; also `aggWeights` for verl's `loss_agg_mode`s and `otbAdvantages` for the Optimal Token Baseline, checked against verl's `compute_optimal_token_baseline_advantage`) |
| `ClipExplorer` | `src/utils/rl/ClipExplorer.astro` | PPO's clipped objective and the gradient on log π for one token against the ratio r, clip regions shaded; A sign, ε_low / ε_high (clip-higher), dual-clip c and CISPO-weight overlay, ratio marker with readout (logic in `clipObjective.ts`, matches verl's `compute_policy_loss_vanilla` / `_cispo`) |
| `TrmMask` | `src/utils/rl/TrmMask.astro` | Token masking vs Trust Region Masking on a batch of responses (rows) × tokens (cells tinted by log ρ): tabs for token mask, TRM-Max (max k2 ≤ δ_max), TRM-Avg (mean k3 ≤ δ_avg) and both, δ sliders, dropped tokens hatched, max k2 / mean k3 / verdict per row, readout of what enters the gradient (÷ N) and whether every contributing response satisfies the bound; hover a token for ρ, k2, k3 (logic in `trustRegionMask.ts`; batch and the exact 12-token-model data for the post in `mismatchFigures.ts`) |
| `CameraGeometry` | `src/utils/splatting/CameraGeometry.astro` | Camera geometry: `mode="pinhole"` side view of a pinhole camera (focal, height, depth sliders; v = f·y/z by similar triangles); `mode="stereo"` top view of two parallel cameras triangulating a point, with a pixel-noise slider showing depth error z' = f·B/d grow as the baseline shrinks (logic `pinholeV`, `triangulateRectified` in `splatting.ts`) |
| `GaussianFootprint` | `src/utils/splatting/GaussianFootprint.astro` | One 3D Gaussian projected as in 3DGS's `preprocessCUDA`: scale / rotation / tilt / position / opacity sliders, Σ = R S Sᵀ Rᵀ, EWA Σ' = J W Σ Wᵀ Jᵀ + 0.3 I, 1σ–3σ ellipses, per-pixel α on a 64 × 48 image, the ±r box and the 16 × 16 tiles it touches with their (tile \| depth-bits) sort keys; hover a pixel for its α (logic `footprint` in `splatting.ts`, checked against a NumPy port of diff-gaussian-rasterization@9c5c202) |
| `CompositeSteps` | `src/utils/splatting/CompositeSteps.astro` | Step-through front-to-back alpha blending at one pixel (renderCUDA's loop): table of depth-sorted Gaussians with α, T before / after, weight and running colour, skip below 1/255 and early stop below T = 10⁻⁴, a bar of each Gaussian's share of the pixel (`compositeSteps` in `splatting.ts`) |
| `SplatTraining` | `src/utils/splatting/SplatTraining.astro` | Replay of a scaled-down 3DGS training run on a ray-traced toy scene (24 orbit cameras, 3,000 steps): snapshot chips, orbit-angle and scale sliders, ray-traced ground truth beside the browser render and the Gaussian centres, per-view PSNR, loss and Gaussian-count curves with densify / reset markers (data `toySplatData.ts` from a PyTorch re-implementation; renderer and tracer in `splatting.ts`, checked against it to 0.25 dB) |
| `CircuitSteps` | `src/utils/quantum/CircuitSteps.astro` | Step-through quantum circuit (≤ 6 qubits, big-endian) from a step DSL (`"H 0; CX 0 1 \| note"`, gates H X Y Z S T RX RY RZ P CX CY CZ CP CH CCX CCZ SWAP ORACLE DIFF QFT IQFT M, `@label` captions): circuit with current column highlighted (click to jump), per-basis-state bars of probability or signed amplitude with mean line and phase dials, per-qubit P(1) and Bloch vector (length < 1 = entangled), narration (simulator `quantum.ts`, layout `circuitLayout.ts`, circuits in `quantumFigures.ts`; checked step by step against Qiskit 2.6.2 `Statevector`) |
| `BasisMeasurement` | `src/utils/quantum/BasisMeasurement.astro` | Measuring a qubit along an axis in one great circle of the Bloch sphere (`plane` xz or yz): state and axis sliders, eigenstates ±1, ⟨A⟩ as the projection, predicted vs observed bars from seeded shots, collapse shown after a single shot, ΔA and sample mean ± standard error (`axisMeasurement`, `mulberry32` in `quantum.ts`) |
| `BlochSphere`, `ProbabilityBars` | `src/utils/quantum/` | One qubit on the Bloch sphere with θ/φ sliders and animated gate rotations (axis, trail, α/β/P readouts); static bar chart of a discrete distribution with highlighted / alternate bars (Shor counting register, Grover success per iteration) |
| `GamblersRuin`, `KellyExplorer` | `src/utils/quant/` | Seeded random walks between 0 and N with p and start sliders, batch win share and mean length vs the closed forms; Kelly betting: growth rate g(f) with f* and your f marked above log-wealth paths for ½, 1, 2 × Kelly and your f on one seeded outcome sequence, median e^(n·g) vs mean wealth readouts (logic `quant.ts`, checked against numpy) |
| `DiceMarketSteps` | `src/utils/quant/DiceMarketSteps.astro` | Market-making game on the sum of dice revealed one at a time: P(total) bars green inside / red outside the bid–ask, fair value, sd, chance and expected profit of an informed trader vs edge h on an uninformed one; half-spread slider (`diceMarket` in `quant.ts`) |
| `BinomialTreeSteps`, `OptionGreeks` | `src/utils/quant/` | Step-through CRR binomial pricing (forward stock tree, payoffs, backward induction, American early-exercise nodes outlined; hover a node for its arithmetic; steps / call-put / American / σ controls; compared with Black–Scholes); Black–Scholes value, ¼-time value and payoff against spot above a chosen Greek (delta, gamma, vega, theta) with spot, σ, T, r sliders and hover readout (logic `quant.ts`, checked against scipy) |
| `LidarScan`, `SweepAlign` | `src/utils/driving/` | One simulated lidar sweep of a synthetic street as an orbitable 3D point cloud above its range image (16 / 32 / 64 beams, colour by object, height or range, hover a pixel for its point); top view of a sweep taken while driving with and without motion compensation (`mode="deskew"`) or of several past sweeps merged with and without ego-motion compensation (`mode="sweeps"`) (ray caster and poses in `driving.ts`) |
| `PillarSteps`, `CenterTargets` | `src/utils/driving/` | Step-through PointPillars encoder on a crop of the sweep (points → pillars → decorate → shared layer + max → pseudo-image, fixed illustrative weights; click a pillar); a labelled box turned into CenterPoint's heatmap and regression target with position / yaw / length sliders and the decoded box (Gaussian radius and heatmap checked against OpenPCDet) |
| `LiftSplat`, `PlannerExplorer` | `src/utils/driving/` | Image columns lifted along their rays by a depth distribution and summed into bird's-eye-view cells (depth uncertainty slider, click a column); sampling planner that scores 30 trajectories against a two-mode pedestrian forecast (crossing probability, safety weight and time sliders, cost table of the best three) |
| `ToyDetector` | `src/utils/driving/ToyDetector.astro` | Predicted heatmap, boxes and labels of a small pillar + centre-heatmap detector on unseen simulated scenes at four training steps (recorded PyTorch run in `toyDetectorData.ts`) |
| `FrameLab` | `src/utils/frames/FrameLab.astro` | 3D coordinate frames in eight small SVG scenes that can be turned by dragging or with the arrow keys (`mode`): `point` (one point in two frames), `order` (rotations do not commute), `gimbal` (yaw / pitch / roll rings and gimbal lock), `sides` (TΔ against ΔT, top view), `tree` (route through a tf-style tree with stored / inverted edges), `lidar` (lidar return → car t₀ → map → car t₁ → camera → pixel, with a time-offset slider), `arm` (wrist camera on a three-joint arm), `cameras` (ROS / OpenCV / OpenGL axes); drawn at build time, so it works without scripts (maths in `frames.ts`, checked against SciPy; scenes in `scenes.ts`; SVG sketchpad in `view.ts`) |
| `RadiatingCharge`, `SpectrumAxis` | `src/utils/waves/` | Exact field lines of a charge that is kicked (`mode="kick"`, Thomson's kink) or shaken (`mode="shake"`) with time, speed and period sliders; static log-frequency spectrum with the Wi-Fi and lidar bands and hf = kT (logic in `waves.ts`, lines checked against the Liénard–Wiechert field) |
| `AntennaCycle` | `src/utils/waves/AntennaCycle.astro` | One cycle of a half-wave dipole: electrons, current and charge along the rods and against phase, with the real electron speed and displacement for a given power, frequency and wire |
| `TransitionDipole`, `LaserSteps`, `LaserPulse` | `src/utils/waves/` | Charge density of a two-level superposition sloshing at (E₂ − E₁)/h; step-through from pumping to lasing (bands beside the cavity, schematic); current pulse through a laser diode from the rate equations (threshold, delay, relaxation spikes) |
| `QamLink`, `OfdmSymbol` | `src/utils/waves/` | Gray-coded 4 / 16 / 64 / 256-QAM with a noise slider, the selected point's wave and symbol error rate vs theory; one OFDM symbol in time and frequency with editable QPSK tones and a receiver frequency offset |
| `PulseEcho`, `FmcwRange` | `src/utils/waves/` | Simulated photon counts of a pulsed lidar echo with matched-filter range and shot-to-shot scatter (range, reflectivity, pulse width, background sliders); triangular FMCW chirp, echo and beat frequencies solved for range and speed |
| `SystolicSteps` | `src/utils/systolic/SystolicSteps.astro` | Step-through matrix product on a small systolic array (`flow="ws"` weight-stationary incl. weight loading, `"os"` output-stationary): operands queued at the edges, each PE's arithmetic, PEs tinted by wave, result matrix filling in (logic in `systolic.ts`, checked per PE and cycle against Verilog in Icarus Verilog) |
| `PeDatapath`, `MultiplierSteps`, `FullAdder`, `SkewRegisters` | `src/utils/systolic/` | Circuits of a systolic array: one PE's registers, weight-bank mux and MAC with live wire values above its waveforms; p + a·w for signed 8-bit a, w as a dot diagram (Baugh–Wooley bits, Dadda layers, final add) with editable inputs; gate-level full adder with toggles; n × n array with skew / deskew register triangles |
| `EuclidSteps`, `SieveGrid`, `CrtGrid`, `ModularClock` | `src/utils/numbertheory/` | Elementary and modular number theory: step-through extended Euclidean algorithm as rectangle square-tiling beside the Bézout invariant table; step-through Sieve of Eratosthenes marking p² with hover factorisation; CRT bijection grid Z/(mn)Z → Z/mZ × Z/nZ (coprime idempotents vs non-coprime collisions); modular power clock showing orbits, order, φ(m) and primitive roots (logic in `numberTheory.ts`, checked against Python) |
| `QuadraticResidues`, `GaussianPrimes`, `EllipticCurveMod` | `src/utils/numbertheory/` | Higher number theory: 2-to-1 squaring map mod p with Euler's criterion (`mode="squares"`) and Legendre matrix with Eisenstein's lattice proof rectangle (`mode="reciprocity"`); complex lattice of Gaussian primes in Z[i] (ramified, split, inert, units) with norm circle; elliptic curve chord-and-tangent addition over R (`mode="real"`) and discrete scalar multiplication k·P over F_p with Hasse bound (`mode="finite"`) |
| `BasisExplorer` | `src/utils/deeplearning/BasisExplorer.astro` | Polynomial, Gaussian, sigmoid or Fourier basis functions (optionally times their fitted weights) beside the least-squares fit to ten noisy points of sin 2πx; M, width and ln λ sliders; training error, distance to the truth, largest weight, condition number of Φ (SVD-based logic in `regression.ts`, checked against NumPy) |
| `LeastSquaresProjection` | `src/utils/deeplearning/LeastSquaresProjection.astro` | Least squares as an orthogonal projection: three points and a line beside target space (one axis per data point) with t, the plane spanned by the design matrix's columns, y and the residual; w₀, w₁ and view sliders, jump to the solution |
| `LinearDiscriminant` | `src/utils/deeplearning/LinearDiscriminant.astro` | Geometry of a two-class linear discriminant: regions, boundary, weight vector, distance from the origin and the signed distance of a draggable point; w₁, w₂, w₀ sliders (logic in `classification.ts`) |
| `DecisionThreshold` | `src/utils/deeplearning/DecisionThreshold.astro` | Two-class decision theory on a line: joint densities with error areas (avoidable part in red) beside the ROC curve; threshold, separation, prior and cost-of-a-miss sliders, jump to fewest mistakes or smallest loss, confusion matrix, precision, recall, F-score, expected loss, AUC (logic in `classification.ts`, checked against NumPy) |
| `OutlierBoundary` | `src/utils/deeplearning/OutlierBoundary.astro` | Decision lines of least squares, logistic and probit regression refitted live as extra points move away, correctly labelled (`mode="far"`) or on the wrong side (`mode="wrong"`) |
| `RegionPlot` | `src/utils/deeplearning/RegionPlot.astro` | Decision regions in a 2-D input space as one to three panels from plain data and functions (`RegionPanel` in `regionPlot.ts`): plane coloured by class and posterior strength, hatched where no class wins, level curves of any f(x, y), points, labels; rendered at build time |
| `ImageManifold` | `src/utils/deeplearning/ImageManifold.astro` | A 16 × 16 picture of a "7" set by three sliders (two shifts, a rotation) beside random pixels; neighbour correlation and number of pixels changed by the last move (logic in `chapter6.ts`) |
| `HiddenUnits` | `src/utils/deeplearning/HiddenUnits.astro` | Universal approximation: trained two-layer tanh networks with 1, 2, 3 or 8 hidden units on x², sin πx, \|x\| or a step, with each hidden unit's output dashed (weights in `chapter6Data.ts`) |
| `ContrastiveCircle` | `src/utils/deeplearning/ContrastiveCircle.astro` | InfoNCE on the unit circle: anchor, positive and negatives placed by sliders, arcs for the next gradient step, buttons for 1 / 50 steps and collapse; similarities, softmax share, loss |
| `RobotArm` | `src/utils/deeplearning/RobotArm.astro` | Inverse kinematics of a two-link arm: drag the target to see elbow-up and elbow-down solutions and the averaged angles that miss |
| `MixtureSlice` | `src/utils/deeplearning/MixtureSlice.astro` | One slice p(t \| x) of a trained mixture density network: weighted components, their sum, conditional mean and approximate mode; x slider |
| `ConvSteps` | `src/utils/deeplearning/ConvSteps.astro` | Step-through convolution (`kernels` picker, padding, stride), pooling (`mode="pool"`, max / average) or transposed convolution (`mode="transpose"`, overlapping stamps added) on small grids, with the cells read and written outlined and the arithmetic spelled out; hover an output cell to jump (logic in `chapter10.ts`, checked against PyTorch) |
| `FilterLab` | `src/utils/deeplearning/FilterLab.astro` | A grey photo, a kernel and its feature map computed in the browser: edge, blur and sharpen filters, or a Gabor filter with angle, frequency and phase sliders (`gabor`) |
| `ShiftLab` | `src/utils/deeplearning/ShiftLab.astro` | A pattern moved along a 1-D signal: the feature map moves with it (equivariance), max-pooled blocks change only sometimes, the global maximum never |
| `ReceptiveField` | `src/utils/deeplearning/ReceptiveField.astro` | Units of 1–3 stacked 1-D convolution layers; hover a unit for everything it depends on; kernel width and stride pickers, field size and weight count against one large layer |
| `IouBoxes` | `src/utils/deeplearning/IouBoxes.astro` | Intersection over union of a true box and a draggable predicted box, with areas and the verdict at 0.5 |
| `NmsSteps` | `src/utils/deeplearning/NmsSteps.astro` | Step-through non-max suppression on 20 real detections of a small sliding-window CNN, probability and IoU threshold sliders |
| `PhotoRow` | `src/utils/deeplearning/PhotoRow.astro` | Static row or grid of labelled pictures (`items`, `columns`, `pixelated`), e.g. an input beside what several networks make of it |
| `GraphRow` | `src/utils/deeplearning/GraphRow.astro` | Directed graphical models side by side from plain data (`GraphSpec` in `graphDraw.ts`): open, observed (shaded) and word nodes, bare-letter parameters, plates, bent links; drawn at build time |
| `GraphExplorer` | `src/utils/deeplearning/GraphExplorer.astro` | Any small DAG: `mode="paths"` lists every path between two nodes with the d-separation rule at each inner node, click nodes to observe them, exact mutual information as a check; `mode="blanket"` colours the Markov blanket of the clicked node (logic in `graphicalModel.ts`, checked against enumeration on random graphs) |
| `NetInference` | `src/utils/deeplearning/NetInference.astro` | Exact inference in a small network of yes/no variables: click nodes to set evidence, bars show p(yes) given it with a tick at the prior, scenario buttons (explaining away, hidden Markov model; `sumProduct` for trees is in `graphicalModel.ts`) |
| `AttentionLab` | `src/utils/deeplearning/AttentionLab.astro` | Attention of one 2-D query over three key-value pairs: query and keys as arrows, values as a triangle with the output as their weighted average; query direction and length sliders or click to place it (logic in `chapter12.ts`) |
| `HeatGrid` | `src/utils/deeplearning/HeatGrid.astro` | One or more matrices as coloured cells side by side (attention patterns, masks, positional encodings): signed values in two colours, `null` cells grey, optional row / column heads and numbers; rendered at build time |
| `SamplingLab` | `src/utils/deeplearning/SamplingLab.astro` | Next-symbol distribution of a language model under temperature, top-k and top-p, from given logits for several contexts: bars against the model's own probabilities, entropy, draw 30 samples (rules in `chapter12.ts`) |
| `GraphOrder` | `src/utils/deeplearning/GraphOrder.astro` | A four-node graph under any numbering of its nodes: adjacency matrix, input and output rows of one message-passing layer follow the numbering, the sum of the output rows does not (logic in `chapter13.ts`, checked against NumPy) |
| `GraphReach` | `src/utils/deeplearning/GraphReach.astro` | Receptive field on Zachary's karate club: click a member and set the number of averaging layers to see whose input reaches it and with which share (graph in `karateData.ts`) |
| `ClusterLab` | `src/utils/deeplearning/ClusterLab.astro` | K-means or EM for a mixture of Gaussians on 2-D points, one half-step at a time: points coloured by cluster or blended by responsibility, centres, 1σ / 2σ ellipses, cost or log likelihood below; method, cluster count and new-start controls, `data="round"` or `"long"` (logic in `chapter15.ts`, checked against scikit-learn) |
| `ElboLab` | `src/utils/deeplearning/ElboLab.astro` | Evidence lower bound for one continuous latent variable: prior, exact posterior and a Gaussian q(z) with mean and width sliders above a bar that splits ln p(x) into ELBO and gap; decoder mean 2z (gap can close) or z² (two-peaked posterior, gap stays), observed x slider, one gradient step or climb to the top (logic in `chapter16.ts`, checked against SciPy) |
| `GanLab` | `src/utils/deeplearning/GanLab.astro` | A GAN in one dimension with the best possible discriminator: densities of the data (one or two peaks) and of a Gaussian generator with mean and width sliders above D(x) = p/(p + q); value of the game, Jensen–Shannon and Wasserstein distance, slope for the mean under the original and the swapped generator loss, one generator step with either (logic in `chapter17.ts`, checked against SciPy and finite differences; `chase` is the Dirac-GAN) |
| `FlowLab` | `src/utils/deeplearning/FlowLab.astro` | A trained normalizing flow in the plane, layer by layer: a grid and 300 samples of the standard normal beside the same grid and samples after k of eight coupling layers (two half-moons at the end), play button, a marked point set by sliders or a click with ln p(z), sum of log scales and ln p (logic in `chapter18.ts`, weights in `chapter18Data.ts`, checked against PyTorch and finite differences) |
| `LinearAutoencoderLab` | `src/utils/deeplearning/LinearAutoencoderLab.astro` | A linear autoencoder on four points in the plane: encoder v (code z = v·x) and decoder w (reconstruction w z) set by sliders, one gradient step or training to the end; codes, error against the best possible (PCA) (logic in `chapter19.ts`, checked against NumPy and finite differences) |
| `VariationLab` | `src/utils/deeplearning/VariationLab.astro` | Calculus of variations on one curve from (0, 0) to (1, 1): y(x) with a smooth nudge (place and height sliders) above its functional derivative δF/δy(x), for F = ∫ y² + y′² dx or the curve's length; predicted against real change, keep the nudge, or move the whole curve downhill until the derivative is zero (logic in `variations.ts`, checked against finite differences and the exact solutions) |
| `LagrangeLab` | `src/utils/deeplearning/LagrangeLab.astro` | Lagrange multipliers on a contour map: `mode="path"` walks along a circle (slider, click or a walk-uphill button) with ∇f, the push λ∇g and what is left along the path, beside f against the position (`scene="hill"`, or `"variance"` for uᵀSu on the unit circle, where λ is an eigenvalue); `mode="fence"` shows the best point inside a fence of size η with λ and the room left, beside the best value against η, whose slope is λ (logic in `lagrange.ts`, checked against SciPy and finite differences) |
| `SymmetricMatrixLab` | `src/utils/deeplearning/SymmetricMatrixLab.astro` | A symmetric 2 × 2 matrix set by sliders: a unit vector w and its image Aw with the ellipse of all images and the eigenvector directions, beside wᵀAw against the angle of w, which runs between the two eigenvalues; trace = sum, determinant = product, positive definite or not, button that turns w to an eigenvector (logic in `appendixA.ts`, checked against NumPy) |
| `MatrixMemory` | `src/utils/weights/MatrixMemory.astro` | One weight matrix as a memory for random facts: weights as colours, scores of all 1,000 answers to one question, live share of facts recalled against theory (matrix size, facts stored, question) |
| `ClockNetwork` | `src/utils/weights/ClockNetwork.astro` | Trained network that adds modulo 59, run in the page: scores of the 59 answers under three of its cosines; swap its weights for the 1,464 numbers read out of them or for nine neurons written by hand |
| `TwoStepWiring` | `src/utils/weights/TwoStepWiring.astro` | Two-fact questions answered in one pass: switches for a shared memory, an early first answer, a common code and writing the middle answer, with the measured accuracy of networks trained with each wiring |

### Building a new component

When no component fits, build one rather than settling for a static image.

- Put it in `src/utils/<area>/`, with the computation in a sibling `.ts` file (as with
  `collectives.ts` and `pipeline.ts`) so the logic can be tested without rendering.
- Start the file with a comment explaining what it draws and a `Usage in .mdx:` example.
- Add a demo page in `src/pages/demo/` that exercises its main props.
- Match the site's look: colours from the CSS variables in `src/styles/site.css` (`--text`,
  `--muted`, `--faint`, `--surface`, `--accent`), with a dark-mode variant for any colour you
  add, and the play/step controls used by `CollectiveSteps` and `GpuGemmDataflow` for
  step-through figures.
- Test the logic with a script (run `.ts` files with `node --experimental-strip-types`) for
  several sizes, including edge cases.

## Draft folder & post icon

Draft posts live on `/drafts`, organized into sleek tabbed topic folios with no literal folder
icons (`src/components/DraftFolderBrowser.astro`). Opening a folder hides the top `Drafts` header
and folder title and lists each post with a large dark-obsidian SVG tile beside its title and a
1–2 line short description (no date or reading-time column). The same dark-obsidian SVG is also
rendered automatically as the full-width cover at the top of each draft post page
(`src/pages/blog/[slug].astro`).

Whenever you add a new draft post:

1. **Tag & topic folder (`src/utils/draftFolders.ts`, `src/components/DraftTopicSvg.astro`)**:
   - Give the post `tags: [Draft, <Topic>]` (match an existing topic tag when one fits).
   - If you introduce a new topic tag, register it in `TOPIC_META` in `src/utils/draftFolders.ts`
     and add a matching `180 × 96` hairline technical diagram to
     `src/components/DraftTopicSvg.astro` (never use a folder icon).
2. **Per-post SVG visual (`src/utils/postVisuals.ts`, `src/components/PostVisualSvg.astro`)**:
   - Add the post's slug to `POST_VISUAL_MAP` in `src/utils/postVisuals.ts`.
   - **3D Viridis surface graphs (`mode: "surface"`)**: Use a 3D surface (`saddle`, `loss-bowl`,
     `gaussian-peak`, `bimodal`, `ripple-wave`, `rl-ridge`, `vol-smile`, `roofline`, `terrain`,
     or a new `SurfaceKind`) *only* when a 3D surface $z = f(x, y)$ genuinely represents the
     post's subject (loss landscapes, saddles/duality, 2D waves, 3D terrain, roofline or
     volatility surfaces). Do not default to a surface graph for unrelated topics.
   - **Technical vector diagrams (`mode: "diagram"`)**: For all other posts, map to a fitting
     `DiagramKind` or add a new bespoke diagram in `src/components/PostVisualSvg.astro` inside
     `viewBox="0 0 96 64"` that illustrates the post's core idea (e.g. compiler passes, memory
     layouts, curves, trees, rings, circuits).
   - **Dark obsidian + Viridis theme**: Post visuals sit on a dark obsidian tile (`#0b0b0f` with
     subtle radial vignette). Author diagram SVGs strictly with the shared dark-theme classes in
     `PostVisualSvg.astro` (`d-dim`, `d-main`, `d-accent`, `d-box`, `d-box-accent`,
     `d-fill-accent`, `d-node`, `d-node-accent`, `d-dot-dim`, `d-dot-accent`) so strokes glow in
     the blue/teal/emerald/yellow Viridis palette; do not hardcode light-mode backgrounds or dark
     ink strokes.
3. **Short description**: Keep the first sentence of `description` in frontmatter punchy and
   self-contained, as `/drafts` renders a concise 1–2 line summary next to the post's icon.

## Workflow

1. **Research** the topic from primary sources; collect the code, docs and numbers you will cite.
2. **Outline** the sections and decide which figure goes with each.
3. **Compute** examples and figure data with scripts; cross-check them.
4. **Write** the post in `src/content/posts/<slug>.mdx`. The filename is the URL. Set `date` to
   today. Include `"Draft"` and one topic tag in `tags`. Use `draft: true` only if the user asks
   for a hidden draft.
5. **Register the post's `/drafts` icon** in `src/utils/postVisuals.ts` (and add a new diagram in
   `src/components/PostVisualSvg.astro` if none of the existing ones fit; register any new topic
   folder in `src/utils/draftFolders.ts` and `src/components/DraftTopicSvg.astro`).
6. **Build and check** (below).
7. **Report back** with what the post covers, what was verified and how, and anything you could
   not verify. Do not commit or push unless the user asks.

### Checks before handing a post back

- `npm run build` succeeds.
- No math errors: `grep -c katex-error dist/blog/<slug>/index.html` prints `0`.
- Every figure renders: count them in the built HTML, and look at the page (a headless Chrome
  screenshot of the built page works) to confirm figures are readable and not cut off.
- Figure data matches the computation it came from.
- Every non-definition equation is derived step by step (see "Derivations a reader can follow"):
  no unexplained jumps, every `\approx` says what it drops.
- Draft post is registered in `POST_VISUAL_MAP` (`src/utils/postVisuals.ts`) with an appropriate
  dark-obsidian SVG (3D Viridis surface only when fitting, otherwise a tailored diagram) and
  renders cleanly on `/drafts`.
- New `.ts` and `.astro` files pass `npx biome check <files>`.

## Pitfalls seen in this repo

- **Stale dev content cache.** After changing the post schema in `src/content.config.ts`, a new
  field can work in `npm run build` but be missing in `npm run dev`. Delete
  `.astro/data-store.json` and restart the dev server.
- **One dev server per project.** Astro 7 refuses to start a second `astro dev` and may run it in
  the background; stop it with `npx astro dev stop`.
- **MDX syntax.** `{`, `}` and `<` are code in `.mdx`. Put them in backticks or code blocks, or
  escape them.
- **SVG `hidden`.** SVG elements ignore the `hidden` attribute; add a CSS rule such as
  `.step[hidden] { display: none; }`.
- **`slot` is not a usable prop name.** Astro treats `slot="..."` / `slot={...}` on a component as named-slot
  placement, so the component silently disappears from the page. Use another name (e.g. `cacheSlot`).
- **Global class names.** `site.css` defines layout classes such as `.frame`; don't reuse those
  names inside components.
- **Headless screenshots** of a long page can come out blank when scrolled to an anchor; capture
  the full page or load it in a shifted iframe instead.

## Promoting a component

- The components which are experimental lives in src/utils directory. 
- Once the component is good enough, its moved to src/component directory. 
- All of its subcomponents