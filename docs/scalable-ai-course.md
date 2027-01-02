# TO-DO: a blog post for every lecture of Berkeley's *Scalable AI* (Fall 2026)

Course: [Scalable AI: Bridging Theory, Understanding, and Practice](https://scalable-ai.eecs.berkeley.edu/F2026/), EE 290 / 194, UC Berkeley,
Anant Sahai and Jiantao Jiao. Previous offering: [Spring 2026](https://scalable-ai.eecs.berkeley.edu/S2026/).

Part A lists every lecture with its links. Part B maps each lecture onto this blog: which posts to
edit, what to add to them, and which posts to write.

> **Status of the sources.** Read on 2 January 2027. Fall slides are published for L1–L11, L13 and
> L14. The links for L12 and L15–L28 do not exist yet, so for those this plan uses the matching
> Spring 2026 deck where there is one. L21, L25, L26 and L27 have neither: re-check the site before
> writing them.
>
> Gaps were found by comparing slide outlines with the headings of the posts and a keyword search,
> not by a line-by-line read. Re-read the target post before editing it.

---

# Part A: lectures and links

"Cited in the slides" lists the arXiv papers a deck prints or links to. The L1–L5 decks give none.

General resources: [syllabus](https://scalable-ai.eecs.berkeley.edu/F2026/assets/syllabus-f2026.pdf) ·
[NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) ·
[NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) ·
[NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) ·
[NeMo RL](https://github.com/NVIDIA-NeMo/RL) ·
[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) ·
[Minitron](https://github.com/NVlabs/Minitron) ·
[Dynamo (the course's link goes to `torch.compile`, not to NVIDIA Dynamo)](https://pytorch.org/docs/stable/torch.compiler.html) ·
[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) ·
[SGLang](https://github.com/sgl-project/sglang) ·
[vLLM](https://github.com/vllm-project/vllm) ·
[NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) ·
[Garak](https://github.com/NVIDIA/garak)

Assignments: [A1 performance engineering](https://scalable-ai.eecs.berkeley.edu/F2026/assets/assignment_1.zip) ·
[A2 pre-training](https://scalable-ai.eecs.berkeley.edu/F2026/assets/assignment_2.zip) · A3 post-training (Fall not published;
[Spring version](https://scalable-ai.eecs.berkeley.edu/S2026/assets/assignment_3.zip)) · A4 inference and serving (Fall not published;
[Spring version](https://scalable-ai.eecs.berkeley.edu/S2026/assets/assignment_4.zip))

## Part 1: Architecture

**L1. Course Overview and the Modern AI Stack** (Aug 26) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture1.pdf)
- [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html), Sutton
- [The Hardware Lottery](https://arxiv.org/pdf/2009.06489), Hooker
- [Training Compute-Optimal Large Language Models](https://arxiv.org/pdf/2203.15556) (Chinchilla), Hoffmann et al.
- [An Introduction to Transformers](https://arxiv.org/pdf/2304.10557), Turner

**L2. All About Performance, part 1** (Aug 31) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture2.pdf)
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/), chapters 1, 4 and 7
- [Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html)
- [GPU performance engineering resources](https://github.com/wafer-ai/gpu-perf-engineering-resources?tab=readme-ov-file)
- [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html#introduction)

**L3. All About Performance, part 2** (Sep 2) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture3.pdf)
- From the slides: [Nsight Compute roofline analysis](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis/), [Profiling LLM training on Grace Hopper](https://developer.nvidia.com/blog/profiling-llm-training-workflows-on-nvidia-grace-hopper/)

**L4. Architectures to Break Bottlenecks: MoE, Sparse and Long-Context** (Sep 9) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture4.pdf)
- [Mixture of Experts Explained](https://huggingface.co/blog/moe)
- [Switch Transformers](https://arxiv.org/abs/2101.03961), Fedus et al.
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [YaRN: Efficient Context Window Extension](https://arxiv.org/abs/2309.00071), Peng et al.

**L5. Parallelism Strategies** (Sep 14 and 16) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture5.pdf)
- [Pipeline-parallelism schedule visualizer](https://huggingface.co/spaces/Victarry/PP-schedule-visualizer)
- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [Megatron-LM](https://arxiv.org/abs/1909.08053), Shoeybi et al.
- [ZeRO](https://arxiv.org/abs/1910.02054), Rajbhandari et al.
- Spring: [Parallelism Strategies slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture4.pdf), [recording](https://drive.google.com/file/d/1UZek4r_HT5kuSbStMTRJfc7SXfF-l9D0/view?usp=sharing)

**L6. FlashAttention + SonicMoE** (Sep 16) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture6.pdf)
- [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [SonicMoE](https://arxiv.org/abs/2512.14080), Guo et al.
- From the slides: [Megatron Core context parallelism](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html), [DeepSpeed Ulysses](https://www.deepspeed.ai/tutorials/ds-sequence/)

<details><summary>Cited in the slides (7 papers)</summary>

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- [Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding](https://arxiv.org/abs/2507.07120)
- [SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations](https://arxiv.org/abs/2512.14080)

</details>

**L7. NeMo AutoModel** (Sep 21) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture7.pdf)
- [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel)
- From the slides: [Mixture of Kittens](https://cursor.com/blog/mixture-of-kittens) ([code](https://github.com/cursor/mixture-of-kittens)), [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html), [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [Large-scale MoE training in PyTorch](https://developer.nvidia.com/blog/accelerating-large-scale-mixture-of-experts-training-in-pytorch/)
- Spring: [NeMo AutoModel slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture5.pptx), [MoE Scaling Field Notes](https://nousresearch.com/moe-scaling-field-notes/)

<details><summary>Cited in the slides (1 papers)</summary>

- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

</details>

## Part 2: Pre-training

**L8. Introduction to Pre-Training** (Sep 23) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture8.pdf)
- From the slides: [Transformer Engine FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html), [Marin training reports](https://marin.readthedocs.io/en/latest/reports/), [Epoch AI model data](https://epoch.ai/data/ai-models)
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture6.pdf)

<details><summary>Cited in the slides (12 papers)</summary>

- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [Paloma: A Benchmark for Evaluating Language Model Fit](https://arxiv.org/abs/2312.10523)
- [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954)
- [OLMES: A Standard for Language Model Evaluations](https://arxiv.org/abs/2406.08446)
- [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- [Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](https://arxiv.org/abs/2412.02595)
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)
- [Olmo 3](https://arxiv.org/abs/2512.13961)
- [The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining](https://arxiv.org/abs/2605.01158)
- [Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2606.15007)

</details>

**L9. Data for Pre-Training** (Sep 28) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture9.pdf)
- From the slides: [NeMo Curator quickstart](https://github.com/NVIDIA-NeMo/Curator/blob/v1.3.0/tutorials/quickstart.py), [C4 dataset](https://huggingface.co/datasets/allenai/c4)
- Spring: [NeMo Curator](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture7.pdf), [Synthetic data A](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_11a.pdf), [B](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_11b.pdf)

<details><summary>Cited in the slides (35 papers)</summary>

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [mT5: A massively multilingual pre-trained text-to-text transformer](https://arxiv.org/abs/2010.11934)
- [Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus](https://arxiv.org/abs/2104.08758)
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [Scaling Laws and Interpretability of Learning from Repeated Data](https://arxiv.org/abs/2205.10487)
- [Will we run out of data? Limits of LLM scaling based on human-generated data](https://arxiv.org/abs/2211.04325)
- [Large Language Models Struggle to Learn Long-Tail Knowledge](https://arxiv.org/abs/2211.08411)
- [Pretraining Language Models with Human Preferences](https://arxiv.org/abs/2302.08582)
- [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373)
- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429)
- [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717)
- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
- [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493)
- [The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only](https://arxiv.org/abs/2306.01116)
- [Textbooks Are All You Need II: phi-1.5 technical report](https://arxiv.org/abs/2309.05463)
- [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448)
- [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954)
- [Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling](https://arxiv.org/abs/2401.16380)
- [Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://arxiv.org/abs/2402.00159)
- [Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data](https://arxiv.org/abs/2404.01413)
- [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)
- [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)
- [RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118)
- [Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](https://arxiv.org/abs/2412.02595)
- [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)
- [Distillation Scaling Laws](https://arxiv.org/abs/2502.08606)
- [Safety Pretraining: Toward the Next Generation of Safe AI](https://arxiv.org/abs/2504.16980)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)
- [Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards into Open-Weight LLMs](https://arxiv.org/abs/2508.06601)
- [BeyondWeb: Lessons from Scaling Synthetic Data for Trillion-scale Pretraining](https://arxiv.org/abs/2508.10975)
- [A Bitter Lesson for Data Filtering](https://arxiv.org/abs/2605.19407)

</details>

**L10. Modern Architectures + Modern Optimizers** (Sep 30) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture10.pdf)
- From the slides: [Muon](https://kellerjordan.github.io/posts/muon/) ([code](https://github.com/KellerJordan/Muon)), [Emerging Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers), [Megatron's layer-wise optimizer](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/optimizer/layer_wise_optimizer.py), [Essential AI infra notes](https://www.essential.ai/research/infra)
- Spring: [Optimizer Fundamentals](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture9.pdf), [Emerging Optimizers](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture10.pptx)

<details><summary>Cited in the slides (23 papers)</summary>

- [Scalable Second Order Optimization for Deep Learning](https://arxiv.org/abs/2002.09018)
- [A Distributed Data-Parallel PyTorch Implementation of the Distributed Shampoo Optimizer for Training Neural Networks At-Scale](https://arxiv.org/abs/2309.06497)
- [SOAP: Improving and Stabilizing Shampoo using Adam](https://arxiv.org/abs/2409.11321)
- [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325)
- [Ultra-Sparse Memory Network](https://arxiv.org/abs/2411.12364)
- [Memory Layers at Scale](https://arxiv.org/abs/2412.09764)
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Dion: Distributed Orthonormalized Updates](https://arxiv.org/abs/2504.05295)
- [Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222)
- [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708)
- [The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932)
- [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471)
- [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)
- [Benchmarking Optimizers for Large Language Model Pretraining](https://arxiv.org/abs/2509.01440)
- [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046)
- [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)
- [Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization](https://arxiv.org/abs/2606.16899)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- [Dion3: Full-Stack Orthogonal Updates](https://arxiv.org/abs/2608.11612)
- [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320)
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

</details>

**L11. MARS Lecture: AI/HPC systems for pre-training** (Oct 5) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture11.pdf)
- From the slides: [Slurm overview](https://slurm.schedmd.com/overview.html), [Introduction to Lustre](https://wiki.lustre.org/Introduction_to_Lustre), [MLPerf Training](https://github.com/mlcommons/training), [Goodput as a measure of ML productivity](https://cloud.google.com/blog/products/ai-machine-learning/goodput-metric-as-measure-of-ml-productivity)

<details><summary>Cited in the slides (2 papers)</summary>

- [Machine Learning Fleet Efficiency: Analyzing and Optimizing Large-Scale Google TPU Systems with ML Productivity Goodput](https://arxiv.org/abs/2502.06982)
- [Instant GPU Efficiency Visibility at Fleet Scale](https://arxiv.org/abs/2605.20799)

</details>

**L12. Case Study: The Pre-Training of Nano-V3** (Oct 7) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture8.pdf)

<details><summary>Cited in the slides (3 papers)</summary>

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model](https://arxiv.org/abs/2502.02737)
- [MegaMath: Pushing the Limits of Open Math Corpora](https://arxiv.org/abs/2504.02807)

</details>

## Part 3: Post-training

**L13. The LLM Post-Training Lifecycle and Evaluation** (Oct 12) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture13.pdf)
- From the slides: [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling/), [Anthropic: advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)
- Spring: [part A](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_12_0.pdf), [part B](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_12_1.pdf)

<details><summary>Cited in the slides (29 papers)</summary>

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)
- [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173)
- [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)
- [RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback](https://arxiv.org/abs/2309.00267)
- [A Long Way to Go: Investigating Length Correlations in RLHF](https://arxiv.org/abs/2310.03716)
- [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)
- [Zephyr: Direct Distillation of LM Alignment](https://arxiv.org/abs/2310.16944)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
- [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719)
- [The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions](https://arxiv.org/abs/2404.13208)
- [Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data](https://arxiv.org/abs/2404.14367)
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793)
- [Unpacking DPO and PPO: Disentangling Best Practices for Learning from Preference Feedback](https://arxiv.org/abs/2406.09279)
- [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442)
- [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100)
- [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926)
- [REASONING GYM: Reasoning Environments for Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2505.24760)
- [Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination](https://arxiv.org/abs/2507.10532)
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471)
- [RLVE: Scaling Up Reinforcement Learning for Language Models with Adaptive Verifiable Environments](https://arxiv.org/abs/2511.07317)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)
- [Olmo 3](https://arxiv.org/abs/2512.13961)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

</details>

**L14. SFT Data Engineering and RL Environments** (Oct 14) · [slides](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture14.pdf)
- The published deck is titled "Reasoning Models" and covers RL for reasoning, not the scheduled
  topic. The scheduled topic is in the [Spring L13 slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_13.pdf).
- Spring, RL algorithms: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf)

<details><summary>Cited in the slides (49 papers)</summary>

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
- [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)
- [REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization](https://arxiv.org/abs/2501.03262)
- [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- [Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs](https://arxiv.org/abs/2503.01307)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)
- [Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model](https://arxiv.org/abs/2503.24290)
- [VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks](https://arxiv.org/abs/2504.05118)
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)
- [Llama-Nemotron: Efficient Reasoning Models](https://arxiv.org/abs/2505.00949)
- [INTELLECT-2: A Reasoning Model Trained Through Globally Decentralized Reinforcement Learning](https://arxiv.org/abs/2505.07291)
- [MiMo: Unlocking the Reasoning Potential of Language Model -- From Pretraining to Posttraining](https://arxiv.org/abs/2505.07608)
- [Skywork Open Reasoner 1 Technical Report](https://arxiv.org/abs/2505.22312)
- [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617)
- [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)
- [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/abs/2505.24864)
- [Magistral](https://arxiv.org/abs/2506.10910)
- [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947)
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)
- [OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling](https://arxiv.org/abs/2506.20512)
- [Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination](https://arxiv.org/abs/2507.10532)
- [The Invisible Leash: Why RLVR May or May Not Escape Its Origin](https://arxiv.org/abs/2507.14843)
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)
- [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471)
- [Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models](https://arxiv.org/abs/2508.10751)
- [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259)
- [From $f(x)$ and $g(x)$ to $f(g(x))$: LLMs Learn New Skills in RL by Composing Old Ones](https://arxiv.org/abs/2509.25123)
- [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786)
- [Reasoning with Sampling: Your Base Model is Smarter Than You Think](https://arxiv.org/abs/2510.14901)
- [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)
- [Seer: Online Context Learning for Fast Synchronous LLM Reinforcement Learning](https://arxiv.org/abs/2511.14617)
- [DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning](https://arxiv.org/abs/2511.22570)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)
- [On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models](https://arxiv.org/abs/2512.07783)
- [Olmo 3](https://arxiv.org/abs/2512.13961)
- [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276)
- [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)
- [Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights](https://arxiv.org/abs/2603.12228)
- [Does RL Expand the Capability Boundary of LLM Agents? A PASS@(k,T) Analysis](https://arxiv.org/abs/2604.14877)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- [Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508)
- [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)
- [Base Models Can Reason By Taking a Cue From Training Data](https://arxiv.org/abs/2610.06851)

</details>

**L15. Building SFT Datasets and NeMo Data Designer** (Oct 19) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_14.pdf)

**L16. NeMo RL and NeMo Gym** (Oct 21) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_16_2.pdf)

**L17. Case Study: Post-Training of Nemotron-NanoV3** (Oct 26) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_16_1.pdf)

## Part 4: Efficient inference

**L18. High-Performance Inference Frameworks** (Oct 28) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_18.pdf), [vLLM overview](https://www.aleksagordic.com/blog/vllm), [speculative decoding, pruning, distillation and NAS slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_17.pdf)

<details><summary>Cited in the slides (5 papers)</summary>

- [LLM Pruning and Distillation in Practice: The Minitron Approach](https://arxiv.org/abs/2408.11796)
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://arxiv.org/abs/2411.04975)
- [FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction](https://arxiv.org/abs/2509.18362)
- [TiDAR: Think in Diffusion, Talk in Autoregression](https://arxiv.org/abs/2511.08923)
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)

</details>

**L19. Inference Engines** (Nov 2) · Fall slides not published
- Spring: [vLLM slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_20_1.pdf) (the second deck's link is broken)

**L20. Dynamo, TRT-LLM, vLLM and SGLang** (Nov 4) · Fall slides not published
- Spring: [TensorRT-LLM](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_19_1.pdf), [Dynamo](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_19_2.pdf)

**L21. "Grok LPX"** (Nov 9) · Fall slides not published, no Spring version
- Probably [NVIDIA Groq 3 LPX](https://www.nvidia.com/en-us/data-center/lpx), an SRAM-based decode
  accelerator. This is a guess from the title: the site gives no description.

## Part 5: Applications

**L22. Fundamentals of Context Engineering** (Nov 16) · Fall slides not published
- Spring: [context engineering](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_21.pdf), [agentic applications](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_22.pptx.pdf)

**L23. Harness Design** (Nov 18) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_25.pdf)

**L24. Safety and Security 1: Deployment Guardrails** (Nov 23) · Fall slides not published
- Spring: [slides](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_23.pdf)

**L25. Safety and Security 2: Open-Weight Safety** (Nov 30) · nothing published

## Part 6: Research greenfields

**L26. Performance and Accelerators** (Dec 2) · nothing published

**L27. Pre-Training and Post-Training** (Dec 7) · nothing published

**L28. Inference** (Dec 9) · Fall slides not published
- Closest Spring lecture: [Diffusion Language Models](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_24.pdf)

---

# Part B: the plan

## Coverage at a glance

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

## How to pick up a task

Use the workflow and post checklist in [TO-DO.md](TO-DO.md) and the rules in
[AGENTS.md](../AGENTS.md). In addition:

- Write from the primary paper or code. Use the slides to decide what to cover. Do not copy their
  text, figures or numbers without tracing them to a source.
- For edits, add a section and keep the post's existing structure, then update its Background and
  Summary. If an addition passes about 1,500 words, split it into a new post and link the two.
- New posts get `tags: [<topic>, Draft]` and an entry in `src/utils/postVisuals.ts`.

## Edits to existing posts

- [ ] **E1. `nsight-compute-guide`** (L3). Add Nsight Systems and when to use which tool, occupancy
  and its two failure modes, the Nsight Compute roofline view, and going from a profile to a
  bottleneck hypothesis. Link N2.
- [ ] **E2. `grouped-query-and-multi-head-latent-attention`** (L4). Add KV-cache bytes at a context
  of 128k for MHA, GQA, MQA and MLA side by side, and the reconstruction compute MLA pays for the
  bandwidth it saves.
- [ ] **E3. `expert-parallelism`** (L4, L5, L7). Add activated against total parameters (DeepSeek-V3,
  Kimi K2, Nemotron 3 Nano), LatentMoE, why EP can raise time per output token in serving, and
  the transports compared in L7 (DeepEP v1, HybridEP, DeepEP v2). Compare the DeepGEMM megakernel
  already covered with Mixture of Kittens. The post is already about 15,000 words, so consider
  moving "The MoE megakernel" into its own post first.
- [ ] **E4. `zero-and-fsdp`** (L5). Expand bucketing and overlap with a timeline, add gradient
  accumulation, a DP / FSDP / HSDP decision table, and what goes wrong in profiles.
- [ ] **E5. `tensor-parallelism`** (L5). Add splitting SwiGLU's two "up" matrices, all-gather against
  reduce-scatter, TP group size in training against serving, and 2D TP as a sidenote.
- [ ] **E6. `pipeline-parallelism`** (L5). Add uneven stages and their bubble, composing PP with TP and
  DP, and PP in inference (helps throughput, risks latency).
- [ ] **E7. `flash-attention`** (L6). Work through the backward pass (recompute instead of save) and
  expand "Newer GPUs" with what FlashAttention-2 and -3 changed.
- [ ] **E8. `floating-point-and-quantization`** (L8, L18). Add a mixed-precision training recipe
  (which tensors stay in FP32, FP8 with per-tensor scaling). Leave post-training quantization to N22.
- [ ] **E9. `gradient-descent`** (L10). Add AdamW and decoupled weight decay, warmup, gradient-norm
  clipping, and batch size against step size. Link N11.
- [ ] **E10. `rl-for-llms-verl-and-miles`** (L14). Add asynchronous RL with a staleness limit, the
  longest rollout setting the step time, shared against split GPUs, and sandboxes for agent RL. It
  is already about 14,000 words: keep this to one section.
- [ ] **E11. `kv-cache-and-paged-attention`** (L18). Add time to first token and inter-token latency,
  static against continuous batching, and chunked prefill, linking the engine posts for detail.
- [ ] **E12. `vllm-internals`** (L19). Add asynchronous scheduling with speculative decoding and the
  hybrid memory allocator. CUDA graphs are already in `vllm-sglang-model-integration`: link it.

`collective-communication` and `distributed-topology` already cover their part of L5, and
`mu-transfer` and `tokenisation` their part of L8. No edits planned beyond links.

## New posts

### Architecture and performance

- [ ] **N1. Scaling laws and the modern AI stack** — slug `scaling-laws` (L1, L8, L9). *Machine learning.*
  The lifecycle and the stack, the Bitter Lesson and the Hardware Lottery, Kaplan against
  Chinchilla, and why small models are trained past the Chinchilla point.
  - Derive: the compute-optimal split between parameters and tokens from the fitted loss.
  - Worked example: best model size for a fixed budget of 8 H100s for three weeks.
  - Figure: `GlSurface` of loss over parameters and tokens with the budget line.
- [ ] **N2. A transformer on the roofline** — slug `transformer-roofline` (L2, L3). *Systems.* Depends on: none.
  Counting FLOPs and bytes, arithmetic intensity, the roofline, each transformer operation placed on
  it, MFU, and the cost of a token in training and in serving.
  - Derive: training FLOPs ≈ 6 × parameters × tokens, and the intensity of $Y = XW$.
  - Worked example: one H100, one decoder block, every operation's compute and memory time.
  - Figure: new interactive roofline (batch, length, dimension sliders move each operation).
- [ ] **N3. Fused Triton kernels: RMSNorm, SwiGLU and cross-entropy** — slug `fused-triton-kernels` (L3, A1). *CUDA.* Depends on: N2.
  Blocks, warps and occupancy, fusion counted in bytes, forward and backward of each kernel. Write our
  own kernels, and do not publish A1 notebook solutions as such.
- [ ] **N4. Long-context architectures: sparse attention, hybrids and YaRN** — slug `long-context-architectures` (L4, L12). *Machine learning.* Depends on: E2.
  Three ways out of the quadratic term: DeepSeek sparse attention, NSA, and Mamba–attention hybrids.
  Then how YaRN stretches rotary positions.
- [ ] **N5. Choosing a parallelism strategy** — slug `choosing-a-parallelism-strategy` (L5). *Distributed training.* Depends on: E4–E6.
  One page that joins the existing posts: what each cut buys and costs, memory budgeting, mapping the
  mesh to the cluster, and recipes for training and for serving.
- [ ] **N6. Context parallelism: ring attention and Ulysses** — slug `context-parallelism` (L5, L6, L7). *Distributed training.* Depends on: E7.
  Rotating keys and values, trading sequence shards for head shards, balancing a causal mask, and a
  sharded KV cache in decode.
- [ ] **N7. SonicMoE: kernels for fine-grained experts** — slug `sonic-moe` (L6). *CUDA.* Depends on: E3.
  Saved activations against temporary buffers, overlapping IO with the grouped GEMM, token rounding.
- [ ] **N8. Making an MoE train fast: NeMo AutoModel** — slug `nemo-automodel` (L7). *DL Frameworks.* Depends on: N2, E1, E3.
  The measure, hypothesise, change, verify loop on a small DeepSeek-V4-style model. We cannot rerun
  it without GPUs, so attribute every measured number to the slides.

### Pre-training

- [ ] **N9. The pre-training loop: throughput, failures and loss spikes** — slug `pretraining-loop` (L8). *Machine learning.* Depends on: N2, E8, E9.
  Causal language modelling and perplexity, sequence packing, from MFU to tokens per day, checkpoint
  interval, divergence against data spikes, planning with small runs.
  - Derive: the best checkpoint interval, $\sqrt{2 \times \text{save time} \times \text{time between failures}}$.
- [ ] **N10. Data for pre-training** — slug `pretraining-data` (L9). *Machine learning.* Depends on: N1.
  Filtering, exact and fuzzy deduplication, repeated data, synthetic data and model collapse,
  mixtures, and a balanced curation pipeline.
  - Derive: MinHash collision probability equals Jaccard similarity, then the LSH threshold curve.
  - Figure: step-through MinHash on four short documents.
- [ ] **N11. Muon and other matrix optimizers** — slug `muon-optimizer` (L10). *Machine learning.* Depends on: E9.
  Newton–Schulz, Polar Express, Shampoo and SOAP, Muon across ranks, MuonClip and norm control, and how
  to read an optimizer benchmark.
  - Derive: Newton–Schulz acts on each singular value separately and drives it to 1.
  - Worked example: orthogonalise a 2×2 matrix step by step.
- [ ] **N12. Lookup memories and hyper-connections** — slug `memory-layers-and-hyper-connections` (L10). *Machine learning.* Depends on: N2.
  Engram's hashed n-gram tables, parameters in three tiers of memory, and the traffic cost of a wider
  residual stream (mHC).
- [ ] **N13. Running a GPU cluster** — slug `gpu-cluster-operations` (L11). *Distributed training.* Depends on: none.
  Fat-tree and dragonfly networks, storage, bring-up tests, DCGM metrics, failure attribution, and
  goodput as a product of scheduling, runtime and program goodput.
- [ ] **N14. Case study: pre-training Nemotron 3 Nano** — slug `nemotron-pretraining` (L12, A2). *Machine learning.* Depends on: N4, N9, N10.
  Data, hybrid Mamba–MoE architecture, multi-token prediction, and the final run.

### Post-training

- [ ] **N15. Post-training data: chat templates, tool calls and loss masks** — slug `post-training-data-formats` (L13). *Machine learning.* Depends on: none.
  From a structured record to tokens, which tokens get gradient, how parsing tool calls fails, and the
  SFT, preference and RL stages.
- [ ] **N16. Evaluating language models** — slug `evaluating-language-models` (L8, L13). *Machine learning.* Depends on: none.
  Base-model and post-training benchmarks, error bars, pass@1 against majority vote against pass@k,
  judge bias, contamination.
  - Derive: the standard error of an accuracy, and the unbiased pass@k estimator (link `statistical-estimation`).
- [ ] **N17. What RL does to a language model** — slug `what-rl-does-to-a-language-model` (L14). *Machine learning.* Depends on: N16, E10.
  Sharpening against discovery, falling entropy, spurious rewards, forgetting. Present both sides: the
  lecture itself says the evidence is mixed.
- [ ] **N18. Synthetic data and RL environments for post-training** — slug `synthetic-data-and-rl-environments` (L14, L15). *Machine learning.* Depends on: N15.
  Generation pipelines, rejection sampling and scoring, skill mixtures, verifiers and reward hacking,
  with NeMo Data Designer as the example.
- [ ] **N19. Inside NeMo RL and NeMo Gym** — slug `nemo-rl-internals` (L16). *Distributed training.* Depends on: E10.
  Same shape as the verl and miles sections, for comparison.
- [ ] **N20. Case study: post-training Nemotron 3 Nano** — slug `nemotron-post-training` (L17). *Machine learning.* Depends on: N15, N18, N19.
  Reasoning budget control, multi-environment RL with a pass-rate curriculum, GenRM, length control.

### Inference

- [ ] **N21. Speculative decoding** — slug `speculative-decoding` (L18). *Inference.* Depends on: E11.
  - Derive: accepted tokens follow the target distribution exactly, and expected tokens per step.
  - Figure: step-through of draft, verify, accept or resample.
- [ ] **N22. Shrinking a trained model: quantization, pruning, distillation** — slug `model-compression` (L18). *Inference.* Depends on: E8.
  GPTQ, AWQ and SmoothQuant, Minitron, forward against reverse KL in distillation, and architecture
  search. The Spring deck lists quantization as "not covered", so that part comes from the papers.
- [ ] **N23. Constrained decoding** — slug `constrained-decoding` (L13, L20). *Inference.* Depends on: none.
  From a JSON schema to an automaton to a token mask, XGrammar, and combining it with speculation.
- [ ] **N24. Serving at scale: Dynamo and TensorRT-LLM** — slug `dynamo-and-tensorrt-llm` (L18, L20). *Inference.* Depends on: E12.
  The throughput–latency Pareto curve, KV-aware routing, KV tiers, planners, wide EP, benchmarking and
  capacity planning.
- [ ] **N25. SRAM against HBM: LPUs for decode** — slug `lpu-decode-accelerators` (L21). *Systems.* Depends on: N2.
  Confirm the lecture's subject first. NVIDIA's pages are vendor claims: label them so.

### Applications

- [ ] **N26. Context engineering** — slug `context-engineering` (L22, A4). *Inference.* Depends on: none.
  Retrieval, tools and MCP, memory, subagents, compaction, with token budgets and failure modes.
- [ ] **N27. Harness design for agents** — slug `agent-harness-design` (L23). *Systems.* Depends on: N26.
  The agent loop, permissions and sandboxes, verification, long-running state, RL inside a harness.
- [ ] **N28. Guardrails and red teaming** — slug `llm-guardrails` (L24). *Inference.* Depends on: N26.
  Threat model, prompt injection, OWASP's LLM top ten, garak, NeMo Guardrails. Explain attack classes
  and defences, without working payloads.
- [ ] **N29. Open-weight safety** — slug `open-weight-safety` (L25). *Machine learning.* **Blocked: no material published.**
  Starting points already cited in L9: Deep Ignorance and Safety Pretraining.

### Greenfields

- [ ] **N30. Greenfields in performance and accelerators** (L26). **Blocked: no material published.**
- [ ] **N31. Greenfields in pre-training and post-training** (L27). **Blocked: no material published.**
- [ ] **N32. Diffusion language models** — slug `diffusion-language-models` (L28). *Machine learning.* Depends on: none.
  Masked diffusion, block diffusion, and why confidence-only decoding leaves information unused. Based on
  Spring L24; the Fall lecture may differ.

## Suggested order

1. **Foundations the rest links to**: N2, E1, N1, E9, E8.
2. **Cheap edits to strong posts**: E2, E4, E5, E6, E7, E11, E12.
3. **Biggest gaps with full Fall slides**: N10, N9, N11, N15, N16, N13.
4. **Distributed and kernels**: E3, N6, N5, N7, N3, N4, N12, N8.
5. **RL and post-training**: E10, N17, N18, N19.
6. **Inference**: N21, N23, N22, N24, N32.
7. **Applications**: N26, N27, N28.
8. **Case studies**: N14, N20.
9. **Waiting on the site or a check**: N25, N29, N30, N31.

## Before writing

- arXiv papers can be read through `export.arxiv.org`. In cloud sessions `github.com` pages of other
  repositories are refused, but single files load from `raw.githubusercontent.com`.
- These hosts cited by the course are not on the cloud environment's allow list: `huggingface.co`,
  `developer.nvidia.com`, `docs.nvidia.com`, `jax-ml.github.io`, `horace.io`, `kellerjordan.github.io`.
  Allow the ones a post needs before starting it.
