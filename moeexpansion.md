# Implementation Specification: Dynamic Expert-Budget Expansion for Mistral 5 Nano

**Technical document — Layer-scoped hybrid routing for sparse MoE**

> **Implementation note (ds4 fork).** This document started as the design spec
> for a vLLM-side experiment; the shipping implementation in this fork is
> native to ds4 — the `--moe-expand` option (CUDA kernel in
> `ds4_mistral5_cuda.cuh`, exact CPU reference path in `ds4.c`, parity suite
> in `tests/test_mistral5_parity.py`). Defaults: all 28 MoE layers expanded,
> threshold 0.80, budget 20, decay 0.99 → 0.50, mandatory renormalization.
> Metal is unsupported: the expansion runs on single-GPU CUDA, with `--cpu`
> as the reference. Measured A/B results: see §8.


## 1. Objective and Scope

Apply the **Layer-Scoped Expert-Budget Expansion** technique (Agrillo, 2026)
to **Mistral 5 Nano (95B-A7B)**. The intervention is **training-free and
inference-only**: only the router's runtime behavior changes, the model
weights are untouched.

The expansion is confined to the **MoE layers** (by default all 28 of them;
any trailing subset can be selected) according to the strategy validated in
the reference paper.


## 2. MoE Layer Map of Mistral 5 Nano

Mistral 5 Nano has **72 Megatron-style sublayers**: 32 DeltaProduct mixers
(`M`), 8 sparse attention layers (`*`), **28 MoE layers (`E`)** and 4 dense
FFN layers (`-`). The hybrid pattern is:

```
M-M-M*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

The 28 `E` layers are the only ones containing a router with **512 routed
experts, native top-10**. Each `E` is stored on the index of the mixer that
precedes it (`shortcut_moe_pos1: true`), so MoE layers are not contiguous in
absolute layer indexing.

### Selecting the expanded layers

`--moe-expand-layers N` expands the **last N MoE layers** of the sequence
(default: all 28). The procedure is deterministic once the hybrid pattern is
read from the model configuration: the layers with ordinal ≥ `n_moe − N` are
expanded, all others keep the native **top-10** routing.


## 3. Configuration Parameters

| Parameter | Symbol | Value for Mistral 5 Nano | Notes |
|---|---|---|---|
| Native per-token budget | `K` | 10 | Official router configuration |
| Expanded maximum budget | `N` | 20 | Hard cap; slots beyond the admitted ones stay empty |
| Relative probability threshold | `T` | 0.80 (default) | Candidate admitted iff `score > T × score_of_Kth`; validated value in the paper: 0.80 |
| Initial influence factor | `α_start` | 0.99 | First added expert (rank 11) |
| Final influence factor | `α_end` | 0.50 | Last admitted expert (rank 20) |
| Decay | linear | 0.99 → 0.50 across the added ranks | As in the paper |
| Post-expansion normalization | — | **mandatory** | Active expert weights are renormalized to their native sum |
| Expanded layers | — | all 28 (default) | Trailing subset selectable via `--moe-expand-layers` |
| Shared expert | — | unchanged | Not subject to routing |


## 4. Expanded Routing Algorithm (Functional Specification)

The modification applies to the expanded MoE blocks only. For each token,
inside an expanded layer, the router performs the following steps.

### 4.1 Score computation

The router reads the **3,072-dimension input** and computes a score for each
of the **512 experts** through the native scoring function (sigmoid with the
load-balancing bias). Scores are sorted in descending order.

### 4.2 Stable core (guaranteed top-10)

The **first 10 experts** of the ranking are **always activated** with their
original router weights. This stable core preserves the model's baseline
quality.

### 4.3 Dynamic candidate selection (ranks 11–20)

Each candidate in ranking positions **11–20** is admitted only if it passes
the **relative probability threshold**:

- the threshold is `score_of_Kth × T`, with `T = 0.80` by default;
- a candidate is admitted only if its score exceeds the threshold;
- a rejected candidate is skipped regardless of how many experts are active.

This yields a variable number of added experts per token (0 to 10). The
threshold is **dynamic and relative**: if the 10th expert scores high, the
barrier is high and few candidates pass.

### 4.4 Progressive weight scaling

Each admitted expert's weight is multiplied by a **linearly decaying
influence factor** depending on its rank:

- rank 11 (first added): factor **0.99**;
- rank 20 (last admitted): factor **0.50**;
- intermediate ranks: linear interpolation.

The decay applies **only to the added experts' weights**; the top-10 core
keeps its original weights. The scaling limits the influence of low-score
candidates on the final weighted sum.

### 4.5 Weight normalization

After selection and scaling, the weights of **all active experts** (core +
added) are **renormalized** to sum to their native total. This step is
**critical**: without renormalization the MoE output scale would vary with
the number of activated experts, destabilizing the network.

### 4.6 Output combination

The active experts' outputs are combined through the **weighted sum** with
the normalized weights. The result then passes through the architecture's
**RMSNorm** before the projection back to the original 3,072 dimensions. The
shared expert continues to be processed separately and is not affected.

### 4.7 Runtime parameters

The configuration is **injectable at runtime** (no recompilation) for
controlled experiments: `--moe-expand` (enable, defaults), 
`--moe-expand-threshold`, `--moe-expand-budget`, `--moe-expand-layers`,
`--moe-expand-decay START,END`. `K=10` is unchanged and read from the model
configuration. The engine validates the result against the model at open
time and refuses combinations the CUDA router cannot run (multi-GPU,
tensor-parallel, Metal).


## 5. Performance and Stability Considerations

### 5.1 Variable compute cost

The number of active experts per token is **variable** (10–20) in expanded
layers, introducing per-token computational unpredictability absent from the
native fixed-budget routing. Worst case is `N=20` experts per token on all
expanded layers (double the native expert compute); measured admission at
`T=0.80` is ~11–12 experts/token on average (see §8), i.e. the threshold
rejects most candidates.

### 5.2 Numerical stability

**Mandatory renormalization** of the active weights is the main stability
guarantee. The progressive decay (0.99 → 0.50) further bounds the impact of
low-score candidates.

### 5.3 Expected effect: succinct convergence

The predicted phenomenon is **succinct convergence**: at equal final
accuracy, the model reaches the correct conclusion through **shorter
reasoning trajectories**. In the reference paper (Qwen3.6-35B-A3B, MMLU-Pro,
layers 27–39, N=20, T=0.8) the mean reduction in reasoning tokens was 8.5%
(median 2.7%) with 10.9% lower end-to-end latency, at accuracy statistically
indistinguishable from native routing (600/714 vs 603/714; p=0.77).

**Warning**: those results are specific to Qwen3.6-35B-A3B. On Mistral 5
Nano the effect must be **measured experimentally** — see §8 for the
measured outcome on the full ds4-eval suite.

### 5.4 Experimental calibration

`T`, `N` and the layer range are **critical hyperparameters**:

- **`T` too high**: few candidates admitted; the expansion's effect fades
  toward native behavior.
- **`T` too low**: many candidates pass; compute grows without a
  guaranteed quality benefit.
- **Layer range too wide or too narrow**: extending the expansion to early
  layers can introduce instability without efficiency gains; confining it to
  late layers confines succinct convergence to late reasoning.


## 6. Summary of the Specification

| Item | Specification |
|---|---|
| Target model | Mistral 5 Nano (95B-A7B), 28 MoE layers, native top-10 |
| Expanded layers | all 28 (default); trailing subset selectable |
| Native budget `K` | 10 |
| Maximum budget `N` | 20 |
| Relative threshold `T` | 0.80 |
| Influence decay | linear, 0.99 (rank 11) → 0.50 (rank 20) |
| Normalization | mandatory, native weight sum |
| Shared expert | unchanged, not subject to routing |
| Modification | training-free, inference-only |
| Intervention point | router function, CUDA kernel + CPU reference (this fork) |
| Expected effect | shorter reasoning at equal accuracy (to be measured per model) |


## 7. Implementation in This Fork

- **Option**: `--moe-expand` (+ `--moe-expand-threshold`, `-budget`,
  `-layers`, `-decay`), shared by `ds4`, `ds4-server` and `ds4-agent`.
- **CUDA**: expanded router kernel (`ds4_mistral5_cuda.cuh`); unused slots
  carry index −1 and weight 0; an atomic counter reports the exact number of
  active routes per pass.
- **CPU**: exact reference path (`mistral5_ref_moe`) used by the parity
  suite; the two must agree.
- **Metal**: refuses the expansion before any graph runs.
- **Guardrails**: the engine refuses the option on multi-GPU, tensor-parallel
  and non-CUDA backends; SSD streaming is exercised by the parity suite and
  must stay bit-identical to the resident run.


## 8. Measured Results (Full 142-Case Suite, 32k Budget)

Setup: Mistral 5 Nano Q8_0-MXFP4 (54.49 GiB resident), NVIDIA GB10
(DGX-Spark-class, CUDA 13.0), `ds4-eval --suite all` (25 GPQA Diamond,
25 SuperGPQA, 25 AIME 2025, 17 COMPSEC, 30 MMLU-Pro, 10 OlympiadBench,
5 LiveBench, 5 NIST Juliet), greedy decoding. Both configs were evaluated
over all 142 cases; the 15 cases whose first pass ended without a parseable
answer or near the generation cap were then re-run at **32,000 tokens** with
the same greedy settings. Results below are reported at the 32k budget,
which removes budget censorship from the comparison.

### 8.1 Accuracy at 32k

Both configs reach exactly the same score over the full suite:
**128/142 passed (90.1%) — accuracy parity.**

On the 15 re-run cases the residual asymmetries compensate exactly:

| # | sorgente | stock @32k | expanded @32k |
|---:|---|---|---|
| 49 | GPQA Diamond | ✅ P (28,691 tok) | ❌ F (15,133 tok) |
| 52 | GPQA Diamond | ❌ F (31,495) | ❌ F (31,495) |
| **66** | AIME2025 | ✅ P (13,117) | ✅ **P** (28,846) |
| 70 | GPQA Diamond | ❌ I | ❌ I |
| **72** | AIME2025 | ✅ P (25,040) | ✅ **P** (26,170) |
| **104** | MMLU-Pro | ✅ P (5,466) | ✅ **P** (6,689) |
| **114** | MMLU-Pro | ✅ P (5,166) | ✅ **P** (3,591) |
| 123 | OlympiadBench | ✅ P (16,450) | ✅ P (18,976) |
| 125 | OlympiadBench | ❌ I | ❌ I |
| **126** | OlympiadBench | ✅ **P** (18,130) | ❌ F (31,980) |
| 127 | OlympiadBench | ❌ I | ❌ F (31,784) |
| **128** | OlympiadBench | ✅ **P** (18,533) | ✅ **P** (19,514) |
| **129** | OlympiadBench | ✅ P (8,613) | ❌ I (not recovered) |
| **131** | OlympiadBench | ❌ I | ✅ **P** (25,318) |
| 132 | OlympiadBench | ❌ F (16,952) | ❌ F (9,730) |

Asymmetric wins: **stock** takes 49, 126 and 129; **expanded** takes 131 —
plus the two default-budget wins on cases 82 (COMPSEC) and 94 (MMLU-Pro),
which stand unchanged. Net: **3 vs 3**. Four of the fifteen cases (52, 70,
125, 132) fail under every configuration and budget; their failure modes
are invariant (identical token burns across settings — e.g. case 52 at
exactly 31,495 tokens three times).

### 8.2 Token cost and throughput

| Metric | Stock | Expanded |
|---|---:|---:|
| Reasoning tokens, 15 censored cases @32k | 315,653 | 345,226 (+9.4%) |
| Generation throughput (2048–16k ctx, `ds4-bench`) | 30.3–31.9 tok/s | 27.4–28.9 tok/s (**−9.3%**) |
| Actually admitted experts per token | 10 | **~11–12** (T=0.80 rejects ~8 of 10 candidates) |

On the hard tail the expanded reasons **longer** (it concludes cases such as
66 or 128 only with the larger budget) — the −3.4% token saving measured on
the full suite at the default budget comes from the easy majority, not from
the hard tail.

### 8.3 Threshold/layer sensitivity (T=0.70, trailing 20 layers, 32k)

Re-run of the expanded's 20 failed cases with `T=0.70` on only the trailing
20 MoE layers: 1 win (case 66, 8,428 tokens — the fastest result ever
recorded for that case), 1 loss (case 72: incompletes even at 32k, where
T=0.80 passed), 8 unchanged failures. Lowering the threshold changes
trajectories but does **not** produce a net gain; the 28-layer T=0.80 default
remains the best latency-rational configuration.

### 8.4 Known upstream issue

Case 41 (SuperGPQA/Military, `e78e4e539d6f…`, expected H) is answered
**E** by Mistral 5 Nano (stock and expanded, every setting) **and** by
DeepSeek V4 Flash (independent community run, M5 Max): a three-run
agreement on the same wrong answer strongly suggests a mislabeled key in the
embedded case, not a model failure.


## 9. Conclusion

At a doubled generation budget the two configurations are **exactly tied on
the full 142-case suite: 128/142 passed (90.1%) each**, with a perfectly
compensating 3–3 split of asymmetric wins. Expert-budget expansion does not
change what the model can solve; it changes *which* problems converge within
a given budget — on this suite it costs **−9.3% throughput**, saves tokens
on the easy majority and spends more on the hard tail (case 66 is the
exception where it is strictly better). All residual differences are
budget-censorship events or single-case trajectory flips, not capability
changes. The feature is retained as an opt-in research tool; upstream
defaults remain the latency-rational choice.


---

*Document based on: Agrillo, V. (2026). "Layer-Scoped Expert-Budget
Expansion Discovers Succinct Convergence in Sparse Mixture-of-Experts
Reasoning." Zenodo; Raschka, S. "Mistral 5 Nano Preview 95B-A7B
Architecture"; layer map from the Mistral 5 Nano `params.json`. Measured
results: this fork, 2026-12-22/23, runs archived with the project.*
