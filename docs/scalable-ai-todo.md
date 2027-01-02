# TO-DO: blog posts for Berkeley's *Scalable AI* (Fall 2026)

Goal: cover every lecture of [Scalable AI](https://scalable-ai.eecs.berkeley.edu/F2026/) on this blog,
by extending the posts that exist and writing the ones that don't. Lecture slides, readings and
cited papers are in [scalable-ai-course.md](scalable-ai-course.md).

There are 44 tasks: 12 edits to existing posts (E) and 32 new posts (N). They are listed in the order
to do them, so a task's dependencies always come before it.

| Marker | Meaning |
| --- | --- |
| `[ ]` | Open |
| `[~]` | Claimed: someone is working on it |
| `[x]` | Done |
| `[!]` | Blocked: the reason is in the task |

## How to do a task

1. Read this file, [AGENTS.md](../AGENTS.md), [README.md](../README.md) and the **Post checklist** in
   [TO-DO.md](TO-DO.md). Where they differ on branches or claiming, this file wins.
2. Take the **first `[ ]` task whose "Depends on" tasks are all `[x]`**. Skip `[~]` and `[!]`.
3. Claim it: change it to `[~]`, add the time in UTC, for example `(claimed 2027-01-02 03:27 UTC)`,
   and commit and push that change on its own. If the push is rejected, someone else may have claimed
   it: fetch and choose again. A claim older than four hours with no finished work can be taken over.
4. Do the work, then run every check in AGENTS.md ("Checks before handing a post back").
5. Mark the task `[x]` with a link to the post, remove the claim note, and commit it together with
   the post. Do one task per session.

If a task is too big for one session, split it here into `a` and `b` parts and do the first. If it
cannot be finished, set it to `[!]` with the reason, or back to `[ ]`, and do not commit a partial post.

## Rules for the content

- Write from the primary paper or code. Use the slides to decide what to cover. Do not copy their
  text, figures or numbers without tracing them to a source. If a source can't be read, leave the
  claim out.
- The gaps were found by comparing slide outlines with post headings and a keyword search. Re-read the
  target post before editing: part of a task may already be covered.
- For edits, add a section and keep the post's existing structure, then update its Background and
  Summary. If an addition passes about 1,500 words, split it into a new post and link the two.
- Link only to posts that exist. If a task says "Link N11" and N11 is not written yet, leave the link
  out, and add it to the earlier post when N11 is written.
- New posts get `tags: [<topic>, Draft]`, with the topic named in the task, and an entry in
  `src/utils/postVisuals.ts`.
- Label anything that could not be run here, such as GPU kernels and benchmarks.

## Coverage by lecture

| Lecture | Already on the blog | To do |
| --- | --- | --- |
| L1 | `transformers-attention` | N1 |
| L2 | `pallas-kernels` (roofline only) | N2 |
| L3 | `nsight-compute-guide`, `triton-jit` | E1, N3 |
| L4 | `grouped-query-and-multi-head-latent-attention`, `expert-parallelism` | E2, E3, N4 |
| L5 | `collective-communication`, `distributed-topology`, `tensor-parallelism`, `pipeline-parallelism`, `zero-and-fsdp`, `expert-parallelism` | E4, E5, E6, N5 |
| L6 | `flash-attention` | E7, N6, N7 |
| L7 | `expert-parallelism` (megakernel) | E3, N8 |
| L8 | `tokenisation`, `mu-transfer`, `floating-point-and-quantization` | E8, N9 |
| L9 | none | N10 |
| L10 | `gradient-descent` | E9, N11, N12 |
| L11 | none | N13 |
| L12 | none | N14 |
| L13 | `tokenisation` and `vllm-internals` (templates only), `reinforcement-learning-and-llm-alignment` | N15, N16 |
| L14 | `rl-for-llms-verl-and-miles`, `train-rollout-mismatch-rl-kernel`, `trust-region-masking-and-lr-decay` | E10, N17, N18 |
| L15 | none | N18 |
| L16 | `rl-for-llms-verl-and-miles` (verl and miles only) | N19 |
| L17 | none | N20 |
| L18 | `kv-cache-and-paged-attention`, `floating-point-and-quantization` | E11, N21, N22 |
| L19 | `vllm-internals`, `sglang-internals`, `vllm-sglang-model-integration` | E12 |
| L20 | same as L19 | N23, N24 |
| L21 | `systolic-arrays`, `high-bandwidth-memory` (background) | N25 |
| L22 | none | N26 |
| L23 | none | N27 |
| L24 | none | N28 |
| L25 | none | N29 (blocked) |
| L26, L27 | none | N30, N31 (blocked) |
| L28 | `diffusion-models` (images only) | N32 |

## 1. Foundations the rest links to

- [x] **N2. A transformer on the roofline** — slug `transformer-roofline` (done: `/blog/transformer-roofline/`) (L2, L3). *Systems.* Depends on: none.
  Counting FLOPs and bytes, arithmetic intensity, the roofline, each transformer operation placed on
  it, MFU, and the cost of a token in training and in serving.
  - Derive: training FLOPs ≈ 6 × parameters × tokens, and the intensity of $Y = XW$.
  - Worked example: one H100, one decoder block, every operation's compute and memory time.
  - Figure: new interactive roofline (batch, length, dimension sliders move each operation).
- [x] **E1. `nsight-compute-guide`** (done: `/blog/nsight-compute-guide/`) (L3). Add Nsight Systems and when to use which tool, occupancy
  and its two failure modes, the Nsight Compute roofline view, and going from a profile to a
  bottleneck hypothesis. Link N2.
- [x] **N1. Scaling laws and the modern AI stack** — slug `scaling-laws` (done: `/blog/scaling-laws/`) (L1, L8, L9). *Machine learning.*
  The lifecycle and the stack, the Bitter Lesson and the Hardware Lottery, Kaplan against
  Chinchilla, and why small models are trained past the Chinchilla point.
  - Derive: the compute-optimal split between parameters and tokens from the fitted loss.
  - Worked example: best model size for a fixed budget of 8 H100s for three weeks.
  - Figure: `GlSurface` of loss over parameters and tokens with the budget line.
- [x] **E9. `gradient-descent`** (done: `/blog/gradient-descent/`) (L10). Add AdamW and decoupled weight decay, warmup, gradient-norm
  clipping, and batch size against step size. Link N11.
- [x] **E8. `floating-point-and-quantization`** (done: `/blog/floating-point-and-quantization/`) (L8, L18). Add a mixed-precision training recipe
  (which tensors stay in FP32, FP8 with per-tensor scaling). Leave post-training quantization to N22.

## 2. Edits to strong posts

- [x] **E2. `grouped-query-and-multi-head-latent-attention`** (done: `/blog/grouped-query-and-multi-head-latent-attention/`) (L4). Add KV-cache bytes at a context
  of 128k for MHA, GQA, MQA and MLA side by side, and the reconstruction compute MLA pays for the
  bandwidth it saves.
- [x] **E4. `zero-and-fsdp`** (done: `/blog/zero-and-fsdp/`) (L5). Expand bucketing and overlap with a timeline, add gradient
  accumulation, a DP / FSDP / HSDP decision table, and what goes wrong in profiles.
- [x] **E5. `tensor-parallelism`** (done: `/blog/tensor-parallelism/`) (L5). Add splitting SwiGLU's two "up" matrices, all-gather against
  reduce-scatter, TP group size in training against serving, and 2D TP as a sidenote.
- [x] **E6. `pipeline-parallelism`** (done: `/blog/pipeline-parallelism/`) (L5). Add uneven stages and their bubble, composing PP with TP and
  DP, and PP in inference (helps throughput, risks latency).
- [x] **E7. `flash-attention`** (done: `/blog/flash-attention/`) (L6). Work through the backward pass (recompute instead of save) and
  expand "Newer GPUs" with what FlashAttention-2 and -3 changed.
- [x] **E11. `kv-cache-and-paged-attention`** (done: `/blog/kv-cache-and-paged-attention/`) (L18). Add time to first token and inter-token latency,
  static against continuous batching, and chunked prefill, linking the engine posts for detail.
- [x] **E12. `vllm-internals`** (done: `/blog/vllm-internals/`) (L19). Add asynchronous scheduling with speculative decoding and the
  hybrid memory allocator. CUDA graphs are already in `vllm-sglang-model-integration`: link it.

`collective-communication` and `distributed-topology` already cover their part of L5, and
`mu-transfer` and `tokenisation` their part of L8. No edits planned beyond links.

## 3. Pre-training, evaluation and clusters

- [x] **N10. Data for pre-training** — slug `pretraining-data` (done: `/blog/pretraining-data/`) (L9). *Machine learning.* Depends on: N1.
  Filtering, exact and fuzzy deduplication, repeated data, synthetic data and model collapse,
  mixtures, and a balanced curation pipeline.
  - Derive: MinHash collision probability equals Jaccard similarity, then the LSH threshold curve.
  - Figure: step-through MinHash on four short documents.
- [x] **N9. The pre-training loop: throughput, failures and loss spikes** — slug `pretraining-loop` (done: `/blog/pretraining-loop/`) (L8). *Machine learning.* Depends on: N2, E8, E9.
  Causal language modelling and perplexity, sequence packing, from MFU to tokens per day, checkpoint
  interval, divergence against data spikes, planning with small runs.
  - Derive: the best checkpoint interval, $\sqrt{2 \times \text{save time} \times \text{time between failures}}$.
- [x] **N11. Muon and other matrix optimizers** — slug `muon-optimizer` (done: `/blog/muon-optimizer/`) (L10). *Machine learning.* Depends on: E9.
  Newton–Schulz, Polar Express, Shampoo and SOAP, Muon across ranks, MuonClip and norm control, and how
  to read an optimizer benchmark.
  - Derive: Newton–Schulz acts on each singular value separately and drives it to 1.
  - Worked example: orthogonalise a 2×2 matrix step by step.
- [x] **N15. Post-training data: chat templates, tool calls and loss masks** — slug `post-training-data-formats` (done: `/blog/post-training-data-formats/`) (L13). *Machine learning.* Depends on: none.
  From a structured record to tokens, which tokens get gradient, how parsing tool calls fails, and the
  SFT, preference and RL stages.
- [x] **N16. Evaluating language models** — slug `evaluating-language-models` (done: `/blog/evaluating-language-models/`) (L8, L13). *Machine learning.* Depends on: none.
  Base-model and post-training benchmarks, error bars, pass@1 against majority vote against pass@k,
  judge bias, contamination.
  - Derive: the standard error of an accuracy, and the unbiased pass@k estimator (link `statistical-estimation`).
- [x] **N13. Running a GPU cluster** — slug `gpu-cluster-operations` (done: `/blog/gpu-cluster-operations/`) (L11). *Distributed training.* Depends on: none.
  Fat-tree and dragonfly networks, storage, bring-up tests, DCGM metrics, failure attribution, and
  goodput as a product of scheduling, runtime and program goodput.

## 4. Distributed training and kernels

- [ ] **E3. `expert-parallelism`** (L4, L5, L7). Add activated against total parameters (DeepSeek-V3,
  Kimi K2, Nemotron 3 Nano), LatentMoE, why EP can raise time per output token in serving, and
  the transports compared in L7 (DeepEP v1, HybridEP, DeepEP v2). Compare the DeepGEMM megakernel
  already covered with Mixture of Kittens. The post is already about 15,000 words, so consider
  moving "The MoE megakernel" into its own post first.
- [x] **N6. Context parallelism: ring attention and Ulysses** — slug `context-parallelism` (done: `/blog/context-parallelism/`) (L5, L6, L7). *Distributed training.* Depends on: E7.
  Rotating keys and values, trading sequence shards for head shards, balancing a causal mask, and a
  sharded KV cache in decode.
- [x] **N5. Choosing a parallelism strategy** (done: `/blog/choosing-a-parallelism-strategy/`) — slug `choosing-a-parallelism-strategy` (L5). *Distributed training.* Depends on: E4–E6.
  One page that joins the existing posts: what each cut buys and costs, memory budgeting, mapping the
  mesh to the cluster, and recipes for training and for serving.
- [ ] **N7. SonicMoE: kernels for fine-grained experts** — slug `sonic-moe` (L6). *CUDA.* Depends on: E3.
  Saved activations against temporary buffers, overlapping IO with the grouped GEMM, token rounding.
- [~] **N3. Fused Triton kernels: RMSNorm, SwiGLU and cross-entropy** — slug `fused-triton-kernels` (claimed 2027-01-02 17:21 UTC) (L3, A1). *CUDA.* Depends on: N2.
  Blocks, warps and occupancy, fusion counted in bytes, forward and backward of each kernel. Write our
  own kernels, and do not publish A1 notebook solutions as such.
- [x] **N4. Long-context architectures: sparse attention, hybrids and YaRN** — slug `long-context-architectures` (done: `/blog/long-context-architectures/`) (L4, L12). *Machine learning.* Depends on: E2.
  Three ways out of the quadratic term: DeepSeek sparse attention, NSA, and Mamba–attention hybrids.
  Then how YaRN stretches rotary positions.
- [~] **N12. Lookup memories and hyper-connections** — slug `memory-layers-and-hyper-connections` (claimed 2027-01-02 17:21 UTC) (L10). *Machine learning.* Depends on: N2.
  Engram's hashed n-gram tables, parameters in three tiers of memory, and the traffic cost of a wider
  residual stream (mHC).
- [ ] **N8. Making an MoE train fast: NeMo AutoModel** — slug `nemo-automodel` (L7). *DL Frameworks.* Depends on: N2, E1, E3.
  The measure, hypothesise, change, verify loop on a small DeepSeek-V4-style model. We cannot rerun
  it without GPUs, so attribute every measured number to the slides.

## 5. Reinforcement learning and post-training

- [ ] **E10. `rl-for-llms-verl-and-miles`** (L14). Add asynchronous RL with a staleness limit, the
  longest rollout setting the step time, shared against split GPUs, and sandboxes for agent RL. It
  is already about 14,000 words: keep this to one section.
- [ ] **N17. What RL does to a language model** — slug `what-rl-does-to-a-language-model` (L14). *Machine learning.* Depends on: N16, E10.
  Sharpening against discovery, falling entropy, spurious rewards, forgetting. Present both sides: the
  lecture itself says the evidence is mixed.
- [~] **N18. Synthetic data and RL environments for post-training** — slug `synthetic-data-and-rl-environments` (claimed 2027-01-02 17:21 UTC) (L14, L15). *Machine learning.* Depends on: N15.
  Generation pipelines, rejection sampling and scoring, skill mixtures, verifiers and reward hacking,
  with NeMo Data Designer as the example.
- [ ] **N19. Inside NeMo RL and NeMo Gym** — slug `nemo-rl-internals` (L16). *Distributed training.* Depends on: E10.
  Same shape as the verl and miles sections, for comparison.

## 6. Inference

- [x] **N21. Speculative decoding** — slug `speculative-decoding` (done: `/blog/speculative-decoding/`) (L18). *Inference.* Depends on: E11.
  - Derive: accepted tokens follow the target distribution exactly, and expected tokens per step.
  - Figure: step-through of draft, verify, accept or resample.
- [ ] **N23. Constrained decoding** — slug `constrained-decoding` (L13, L20). *Inference.* Depends on: none.
  From a JSON schema to an automaton to a token mask, XGrammar, and combining it with speculation.
- [ ] **N22. Shrinking a trained model: quantization, pruning, distillation** — slug `model-compression` (L18). *Inference.* Depends on: E8.
  GPTQ, AWQ and SmoothQuant, Minitron, forward against reverse KL in distillation, and architecture
  search. The Spring deck lists quantization as "not covered", so that part comes from the papers.
- [ ] **N24. Serving at scale: Dynamo and TensorRT-LLM** — slug `dynamo-and-tensorrt-llm` (L18, L20). *Inference.* Depends on: E12.
  The throughput–latency Pareto curve, KV-aware routing, KV tiers, planners, wide EP, benchmarking and
  capacity planning.
- [ ] **N32. Diffusion language models** — slug `diffusion-language-models` (L28). *Machine learning.* Depends on: none.
  Masked diffusion, block diffusion, and why confidence-only decoding leaves information unused. Based on
  Spring L24; the Fall lecture may differ.

## 7. Applications

- [ ] **N26. Context engineering** — slug `context-engineering` (L22, A4). *Inference.* Depends on: none.
  Retrieval, tools and MCP, memory, subagents, compaction, with token budgets and failure modes.
- [ ] **N27. Harness design for agents** — slug `agent-harness-design` (L23). *Systems.* Depends on: N26.
  The agent loop, permissions and sandboxes, verification, long-running state, RL inside a harness.
- [ ] **N28. Guardrails and red teaming** — slug `llm-guardrails` (L24). *Inference.* Depends on: N26.
  Threat model, prompt injection, OWASP's LLM top ten, garak, NeMo Guardrails. Explain attack classes
  and defences, without working payloads.

## 8. Case studies

- [ ] **N14. Case study: pre-training Nemotron 3 Nano** — slug `nemotron-pretraining` (L12, A2). *Machine learning.* Depends on: N4, N9, N10.
  Data, hybrid Mamba–MoE architecture, multi-token prediction, and the final run.
- [ ] **N20. Case study: post-training Nemotron 3 Nano** — slug `nemotron-post-training` (L17). *Machine learning.* Depends on: N15, N18, N19.
  Reasoning budget control, multi-environment RL with a pass-rate curriculum, GenRM, length control.

## 9. Blocked until the course publishes material

- [!] **N25. SRAM against HBM: LPUs for decode** — slug `lpu-decode-accelerators` (L21). *Systems.* Depends on: N2.
  Confirm the lecture's subject first. NVIDIA's pages are vendor claims: label them so.
- [!] **N29. Open-weight safety** — slug `open-weight-safety` (L25). *Machine learning.* **Blocked: no material published.**
  Starting points already cited in L9: Deep Ignorance and Safety Pretraining.
- [!] **N30. Greenfields in performance and accelerators** (L26). **Blocked: no material published.**
- [!] **N31. Greenfields in pre-training and post-training** (L27). **Blocked: no material published.**

## Access notes

- arXiv papers can be read through `export.arxiv.org`. In cloud sessions `github.com` pages of other
  repositories are refused, but single files load from `raw.githubusercontent.com`.
- These hosts cited by the course are not on the cloud environment's allow list: `huggingface.co`,
  `developer.nvidia.com`, `docs.nvidia.com`, `jax-ml.github.io`, `horace.io`, `kellerjordan.github.io`.
  In an unattended session, use the paper or the code instead.
