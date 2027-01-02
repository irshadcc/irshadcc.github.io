# TO-DO: quantum computing series, from qubits to research

Goal: a series of 26 posts on quantum computing for computer scientists, from a first qubit to open
research problems. The existing overview draft, [quantum-computing.mdx](../src/content/posts/quantum-computing.mdx),
becomes the series hub: it is trimmed to an overview and links to the new posts. Sources for each
post are listed in the task, and each task names its own sources.

There are 27 tasks: 1 hub edit (H) and 26 new posts (A, B, C, D, E). They are listed in the order to
do them, so a task's dependencies always come before it.

| Marker | Meaning |
| --- | --- |
| `[ ]` | Open |
| `[~]` | Claimed: someone is working on it |
| `[x]` | Done |
| `[!]` | Blocked: the reason is in the task |

## How to do a task

1. Read this file, [AGENTS.md](../AGENTS.md) and [README.md](../README.md). Where they differ on
   branches or claiming, this file wins.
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

- Write from the primary paper or code. Every number is computed by a script kept in the session
  scratchpad, never in the repo, and cross-checked against an independent tool (Qiskit `Statevector`,
  NumPy, or a closed form). Record the check in a sidenote.
- Every equation that is not a definition is derived step by step, as AGENTS.md asks. Every `\approx`
  says what it drops.
- Hardware numbers, benchmark results and resource estimates carry a date and a citation. If a source
  cannot be read, leave the claim out.
- Existing components first: `BlochSphere`, `CircuitSteps`, `BasisMeasurement`, `ProbabilityBars`,
  `LineChart`, `DataPlot`, `DataBars`, `HeatTable`, `SequenceSteps`, `BoxDiagram`, `DependencyGraph`,
  `GlSurface`. Build a new component only where none fits, in `src/utils/quantum/`, with logic in a
  sibling `.ts` file and a demo page. The existing quantum simulator is `src/utils/quantum/quantum.ts`.
- Link only to posts that exist. If a task links a post that is not yet written, leave the link out
  and add it when that post is written.
- New posts get `tags: [Quantum computing, Draft]`, an entry in `src/utils/postVisuals.ts`, and a
  `## Background` and `## Summary` as AGENTS.md describes.
- Label anything that could not be run here, such as hardware experiments.

## Series map

| Track | Lessons | Level |
| --- | --- | --- |
| A. Foundations | A1–A6 | Basics |
| H. Hub | H1 (trims the existing post) | — |
| B. Algorithms | B1–B7 | Core to advanced |
| C. Hardware and programming | C1–C3 | Core to advanced |
| D. Error correction | D1–D5 | Core to research |
| E. Research frontier | E1–E5 | Research |

---

## Track A: Foundations

### A1. Qubits and amplitudes `[x]` ([post](/blog/qubits-and-amplitudes/))

- Slug: `qubits-and-amplitudes`
- Depends on: none
- Teaches: classical probability vs complex amplitudes; Dirac notation; inner products; why amplitudes
  interfere.
- Worked example: $(\lvert0\rangle + i\lvert1\rangle)/\sqrt2$; both outcomes have probability $\tfrac12$.
- Figures: reuse `BlochSphere`; new amplitude-vs-probability chart.
- Sources: Nielsen & Chuang, *Quantum Computation and Quantum Information* (2010), ch. 1–2.

### A2. Measurement and the Born rule `[x]` ([post](/blog/measurement-and-the-born-rule/))

- Slug: `measurement-and-the-born-rule`
- Depends on: A1
- Teaches: projective measurement, collapse, shot statistics, standard error.
- Worked example: 1,000 shots of $\lvert+\rangle$ give $\hat p$ with standard error
  $\sqrt{0.25/1000} \approx 0.016$.
- Figures: reuse `BasisMeasurement`, `ProbabilityBars`.
- Sources: Nielsen & Chuang ch. 2.2.

### A3. Single-qubit gates `[ ]`

- Slug: `single-qubit-gates`
- Depends on: A2
- Teaches: unitaries; H, S, T, Pauli gates; rotations $R_x, R_y, R_z$; Euler decomposition.
- Worked example: $H^2 = I$; $H\lvert0\rangle = \lvert+\rangle$, with each matrix product written out.
- Figures: reuse `BlochSphere` (animated rotations), `CircuitSteps`.
- Sources: Nielsen & Chuang ch. 4.2.

### A4. Entanglement and no-cloning `[ ]`

- Slug: `entanglement-and-no-cloning`
- Depends on: A3
- Teaches: tensor products; Bell states; the no-cloning proof from linearity; superdense coding;
  teleportation.
- Worked example: the Bell state, then superdense coding of two bits in one qubit.
- Figures: reuse `CircuitSteps` (Bell and teleport presets).
- Sources: Wootters & Zurek (1982); Bennett & Wiesner (1992); Bennett et al. (1993) for teleportation.

### A5. Phase kickback and Deutsch's algorithm `[ ]`

- Slug: `phase-kickback-and-deutsch`
- Depends on: A4
- Teaches: interference, phase kickback, Deutsch's algorithm as one query that decides constant vs
  balanced.
- Figures: reuse `CircuitSteps`; new phase-kickback stepper.
- Sources: Deutsch (1985); Cleve et al. (1998) for the phase kickback view.

### A6. Density matrices and noise `[ ]`

- Slug: `density-matrices-and-noise`
- Depends on: A4
- Teaches: mixed states; density operators; partial trace; Kraus channels for depolarising and
  amplitude damping.
- Worked example: the Bell state's reduced single-qubit state is $I/2$ (partial trace, written out).
- Figures: new Kraus-channel viewer; reuse `BlochSphere` to show damping toward $\lvert0\rangle$.
- Sources: Nielsen & Chuang ch. 2.4 and 8.2.

---

## Track H: Hub

### H1. Trim the overview into the series hub `[ ]`

- File: `src/content/posts/quantum-computing.mdx` (edit, not a new post)
- Depends on: A1, A2, A3, A4
- Work: keep the Background, the overview of qubits and algorithms, and the Summary. Replace the
  detailed sections that now have their own post with a short paragraph and a link
  (`/blog/<slug>/`). Keep the recent-milestones section and its dates, and check each date again.
- Checks: every link resolves after `npm run build`; no section is lost without a link to its
  replacement.
- Sources: the existing references in the post.

---

## Track B: Algorithms

### B1. Oracles and query complexity `[ ]`

- Slug: `oracles-and-query-complexity`
- Depends on: A5
- Teaches: the oracle model; Deutsch–Jozsa and Bernstein–Vazirani; why query counts are a fair
  measure.
- Worked example: recovering an $n$-bit secret in 1 quantum query vs $n$ classical queries.
- Figures: reuse `CircuitSteps`.
- Sources: Bernstein & Vazirani (1997); Deutsch & Jozsa (1992).

### B2. Grover's search `[ ]`

- Slug: `grovers-search`
- Depends on: B1
- Teaches: the rotation by $2\theta$ in a two-dimensional plane; the success probability
  $\sin^2((2k+1)\theta)$ with $\sin\theta = \sqrt{M/N}$; the optimal iteration count; the
  $\Omega(\sqrt N)$ lower bound (sketch).
- Worked example: $N = 8$, one marked item; two iterations give success about 94.5%, checked by script.
- Figures: new rotation viewer; `LineChart` of success vs $k$.
- Sources: Grover (1996); Boyer, Brassard, Høyer & Tapp (1998); Bennett, Bernstein, Brassard & Vazirani (1997).

### B3. The quantum Fourier transform and phase estimation `[ ]`

- Slug: `qft-and-phase-estimation`
- Depends on: B1
- Teaches: the DFT as a unitary matrix; the QFT circuit with about $n^2/2$ gates; Kitaev's phase
  estimation and the precision it gives.
- Worked example: 3-bit QPE on phase $1/8$ (exact outcome) and on phase $1/3$ (spread distribution).
- Figures: `ProbabilityBars`; new QPE histogram stepper.
- Sources: Coppersmith (1994); Kitaev (1995); Nielsen & Chuang ch. 5.

### B4. Shor's algorithm `[ ]`

- Slug: `shors-algorithm`
- Depends on: B3
- Teaches: factoring reduces to order finding; continued fractions recover the order; when the
  reduction fails and retries.
- Worked example: $N = 15$, $a = 7$. The order is 4 (powers $7, 4, 13, 1$), and
  $\gcd(7^2-1, 15) = 3$, $\gcd(7^2+1, 15) = 5$. Check by hand and by script.
- Figures: `CircuitSteps` plus a modular-power table; new order-finding figure.
- Sources: Shor (1994, 1997); Nielsen & Chuang ch. 5.3.

### B5. Hamiltonian simulation `[ ]`

- Slug: `hamiltonian-simulation`
- Depends on: B3
- Teaches: Trotter–Suzuki product formulas (first and second order) and their error bounds; a pointer
  to qubitisation and linear combination of unitaries.
- Worked example: 2-qubit Heisenberg model; error vs number of Trotter steps on a log–log plot, with
  the measured slope against the bound.
- Figures: `LineChart` or `DataPlot`.
- Sources: Lloyd (1996); Suzuki (1991); Childs et al. (2021), "Theory of Trotter error".

### B6. Variational algorithms `[ ]`

- Slug: `variational-algorithms`
- Depends on: B1, A6
- Teaches: VQE and QAOA; ansatz design; the parameter-shift rule (derived); noise in gradients.
- Worked example: $\langle Z \rangle = \cos\theta$ for $R_y(\theta)\lvert0\rangle$; check the
  parameter-shift rule against finite differences.
- Figures: `GlSurface` for a loss landscape (this is a real $z = f(x, y)$ subject, so the surface is
  allowed); new ansatz circuit.
- Sources: Peruzzo et al. (2014); Farhi, Goldstone & Gutmann (2014); Mitarai et al. (2018) and Schuld
  et al. (2019) for parameter-shift.

### B7. Quantum linear algebra and dequantisation `[ ]`

- Slug: `quantum-linear-algebra`
- Depends on: B4
- Teaches: HHL; block encoding; quantum singular value transformation; the input-model caveats (state
  preparation, condition number, readout); dequantisation.
- Figures: `DataPlot` for runtime vs condition number; new pipeline diagram.
- Sources: Harrow, Hassidim & Lloyd (2009); Gilyén, Su, Low & Wiebe (2019); Tang (2019) on
  dequantising recommendation systems.

---

## Track C: Hardware and programming

### C1. Circuits, compilation and routing `[ ]`

- Slug: `circuits-compilation-and-routing`
- Depends on: B1
- Teaches: writing circuits in Qiskit and Cirq; transpilation; basis gates; SWAP routing overhead on a
  line and on heavy-hex.
- Worked example: a CNOT between qubits 0 and 4 on a 5-qubit line needs 2 SWAPs, each of 3 CNOTs, so 6
  extra CNOTs in total.
- Figures: `CircuitSteps`; new routing stepper.
- Sources: Qiskit and Cirq documentation (pinned version); Li, Ding & Xie (2019) on SABRE.

### C2. Hardware platforms `[ ]`

- Slug: `hardware-platforms`
- Depends on: none
- Teaches: superconducting, trapped-ion, neutral-atom, photonic and spin qubits; speed, connectivity,
  and two-qubit error rates.
- Worked example: a comparison table of one representative published device per platform, each with
  its date and source.
- Figures: `HeatTable`, `DataBars`; connectivity graphs with `DependencyGraph`.
- Sources: one primary paper per platform (Google Quantum AI, Quantinuum, QuEra, PsiQuantum, and
  others); list each with its date.

### C3. Noise, benchmarking and reading advantage claims `[ ]`

- Slug: `noise-benchmarking-and-advantage-claims`
- Depends on: C2, A6
- Teaches: randomised benchmarking decay $F = Ap^m + B$; cross-entropy (XEB) benchmarks; what a
  "quantum advantage" claim does and does not establish.
- Worked example: an RB fit on sample data; an XEB estimate from sample counts.
- Figures: `LineChart` for RB decay; `DataPlot` for XEB.
- Sources: Knill et al. (2008) randomised benchmarking; Arute et al. (2019) and Boixo et al. (2018) on
  XEB.

---

## Track D: Error correction

### D1. Repetition codes and syndromes `[ ]`

- Slug: `repetition-codes-and-syndromes`
- Depends on: A4
- Teaches: classical repetition codes; why phase and bit errors need different treatment; syndrome
  measurement without reading the data.
- Worked example: the 3-qubit bit-flip code; syndrome table for every single error.
- Figures: reuse the bit-flip figure from the hub.
- Sources: Shor (1995); Steane (1996); Nielsen & Chuang ch. 10.

### D2. The stabiliser formalism `[ ]`

- Slug: `stabilizer-formalism`
- Depends on: D1
- Teaches: the Pauli group; commuting stabilisers; the Steane $[[7,1,3]]$ code; the Gottesman–Knill
  theorem (Clifford circuits are classically simulable).
- Worked example: the Bell state's stabilisers $XX$ and $ZZ$; a 3-qubit stabiliser tableau updated
  gate by gate.
- Figures: new tableau stepper.
- Sources: Gottesman (1997 thesis; 1998); Aaronson & Gottesman (2004) for the tableau.

### D3. The surface code and decoding `[ ]`

- Slug: `surface-code-and-decoding`
- Depends on: D2
- Teaches: plaquettes and logical operators; the threshold; logical error scaling
  $p_L \approx A(p/p_\text{th})^{(d+1)/2}$ (state the assumption); decoders (minimum-weight perfect
  matching, union-find).
- Worked example: distance 3 uses 17 physical qubits (9 data, 8 ancilla); count them in the figure.
- Figures: new surface-code lattice; `LineChart` of $p_L$ vs $p$ for several distances.
- Sources: Kitaev (2003); Dennis et al. (2002); Fowler et al. (2012) "Surface codes: towards practical
  large-scale quantum computation"; Google Quantum AI (2024), "Quantum error correction below the
  surface code threshold".

### D4. Magic states and universality `[ ]`

- Slug: `magic-states-and-universality`
- Depends on: D3
- Teaches: Clifford+T universality; the Eastin–Knill theorem (no universal transversal set); magic-state
  distillation.
- Worked example: 15-to-1 distillation, output error about $35p^3$ (state the leading order and the
  condition); one round by script.
- Figures: new distillation curve.
- Sources: Bravyi & Kitaev (2005); Eastin & Knill (2009); Litinski (2019) on magic-state cost.

### D5. Resource estimates and qLDPC codes `[ ]`

- Slug: `resource-estimates-and-qldpc`
- Depends on: D3, B4
- Teaches: turning logical qubits into physical qubits and time; a worked resource estimate for
  factoring; quantum LDPC codes and their overhead.
- Worked example: a scaled-down estimate (the assumptions stated), then the published figure for
  RSA-2048 with its date.
- Figures: `DataBars`, `HeatTable`.
- Sources: Gidney & Ekerå (2021); Gidney (2025), "How to factor 2048 bit RSA integers with less than a
  million noisy qubits" (check the figure against the paper); Bravyi et al. (2024), "High-threshold and
  low-overhead fault-tolerant quantum memory".

---

## Track E: Research frontier

### E1. Complexity of quantum computation `[ ]`

- Slug: `complexity-of-quantum-computation`
- Depends on: B1
- Teaches: BQP and its relations to BPP, NP, PP and PSPACE; oracle separations; what is known and what
  is conjectured.
- Figures: `DependencyGraph` of the classes (inclusions drawn only where proved).
- Sources: Bernstein & Vazirani (1997); Aaronson (2013), *Quantum Computing since Democritus*.

### E2. Sampling hardness `[ ]`

- Slug: `sampling-hardness`
- Depends on: E1, C3
- Teaches: boson sampling and random-circuit sampling; anticoncentration; which hardness results are
  proved and which are conjectures.
- Figures: `ProbabilityBars`.
- Sources: Aaronson & Arkhipov (2011); Arute et al. (2019); Bouland et al. (2022) on anticoncentration.

### E3. Adiabatic computing and annealing `[ ]`

- Slug: `adiabatic-and-annealing`
- Depends on: B6
- Teaches: the adiabatic theorem; the role of the spectral gap; equivalence with the circuit model.
- Worked example: a two-level system with gap $\Delta$; the runtime scales as the inverse square of the
  minimum gap (state the rule of thumb and its assumptions).
- Figures: `LineChart` of gap vs time; `BlochSphere` for the adiabatic path.
- Sources: Farhi et al. (2000); Aharonov et al. (2007), "Adiabatic quantum computation is equivalent to
  standard quantum computation".

### E4. Quantum cryptography `[ ]`

- Slug: `quantum-cryptography`
- Depends on: A4, B4
- Teaches: BB84 and the intuition behind its security; the limits of QKD; how Shor's algorithm threatens
  RSA and elliptic curves; NIST's post-quantum standards (FIPS 203, 204 and 205, 2024).
- Figures: `SequenceSteps` for the BB84 protocol.
- Sources: Bennett & Brassard (1984); Shor (1994); NIST (2024) FIPS 203, 204 and 205.

### E5. Open problems and reading path `[ ]`

- Slug: `open-problems-and-reading-path`
- Depends on: E1, E2, E3, E4, D5
- Teaches: open questions (the quantum PCP conjecture, practical error-correction thresholds, the
  resource gap between estimates and hardware); a curated reading path back through the series.
- Figures: `BoxDiagram` of the series map with links.
- Sources: Preskill (2018), "Quantum Computing in the NISQ era and beyond"; Aharonov & Naveh (2002) on
  quantum NP.

---

## Task summary

| Task | Post | Depends on |
| --- | --- | --- |
| A1 | `qubits-and-amplitudes` | none |
| A2 | `measurement-and-the-born-rule` | A1 |
| A3 | `single-qubit-gates` | A2 |
| A4 | `entanglement-and-no-cloning` | A3 |
| A5 | `phase-kickback-and-deutsch` | A4 |
| A6 | `density-matrices-and-noise` | A4 |
| H1 | hub edit (`quantum-computing`) | A1–A4 |
| B1 | `oracles-and-query-complexity` | A5 |
| B2 | `grovers-search` | B1 |
| B3 | `qft-and-phase-estimation` | B1 |
| B4 | `shors-algorithm` | B3 |
| B5 | `hamiltonian-simulation` | B3 |
| B6 | `variational-algorithms` | B1, A6 |
| B7 | `quantum-linear-algebra` | B4 |
| C1 | `circuits-compilation-and-routing` | B1 |
| C2 | `hardware-platforms` | none |
| C3 | `noise-benchmarking-and-advantage-claims` | C2, A6 |
| D1 | `repetition-codes-and-syndromes` | A4 |
| D2 | `stabilizer-formalism` | D1 |
| D3 | `surface-code-and-decoding` | D2 |
| D4 | `magic-states-and-universality` | D3 |
| D5 | `resource-estimates-and-qldpc` | D3, B4 |
| E1 | `complexity-of-quantum-computation` | B1 |
| E2 | `sampling-hardness` | E1, C3 |
| E3 | `adiabatic-and-annealing` | B6 |
| E4 | `quantum-cryptography` | A4, B4 |
| E5 | `open-problems-and-reading-path` | E1, E2, E3, E4, D5 |
