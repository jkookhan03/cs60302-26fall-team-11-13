# Gemma 4 BOS-inclusive allocation results

**Both BOS experiments are complete and audited. BF16 has the lowest test NLL
in both models.** Small positive weight/cache nonadditivity appears in both at
the nominal 95% interval level, but an interaction-aware allocation advantage
is not established. A validation-reranking benefit is not established in the
BOS runs:
E2B selects the same candidate with or without reranking, and E4B's reranking
interval spans zero. E4B sensitivity allocation improves over independent at
the nominal level. These are qualified findings from a repeated, previously
exposed test set, with eight unadjusted contrasts per model.

This is the primary report for the BOS-corrected E2B and E4B experiments. The
[earlier no-BOS report](gemma-results.md) remains a secondary input-format
sensitivity comparison. Its scores, fitted policies, and conclusions are not
carried into this run.

The [BOS protocol](gemma-bos-protocol.md) was frozen before this rerun, but after
the earlier no-BOS test results had been inspected. A separate training-only
BOS diagnostic motivated the correction. This is therefore a post hoc format
correction on previously exposed test partitions, not a newly untouched
confirmatory holdout. New allocations and validation choices are locked before
the BOS test pass.

## Method and setup

Both pretrained models use the pinned environment in
[requirements-gemma.txt](../requirements-gemma.txt): PyTorch 2.11.0+cu128 and
Transformers 5.26.0 on a 24 GB RTX 4090. E2B uses revision
`433813a669639fd7eaa83155828e9000ed357d53`; E4B uses
`11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd`. Parameters are BF16, native RoPE
buffers remain FP32, attention uses native PyTorch SDPA, and optional Hub kernels
are disabled. The invalid initial runs that rounded RoPE buffers are excluded.

The same WikiText-2 split, seed 42, and 8/16/32 profiling/validation/test
documents are retained. Each archived raw 1,024-token manifest is reused
unchanged. The loaded text configuration's BOS token is prepended once; no EOS
or chat template is added. Effective length is 1,025 and prefix length is 257,
with batch size one and chunks of 128. The same 768 target tokens per document
are scored, giving 24,576 targets per completed test condition. BOS is context,
not an additional scored target.

Profiling, candidate generation, validation selection, and test scoring are
recomputed from scratch for each model. E2B has 35 weight units and 15 physical
KV producers; E4B has 42 and 24. Shared-cache consumers use their producer's KV
decision. Interaction probes upgrade a decoder layer's weights and its physical
cache source together. QDQ simulates 4/8-bit decoder attention/MLP weights and
physical KV caches; embeddings, per-layer embeddings/projections, norms, and
the output head retain their original precision.

Independent allocation uses separate weight/cache sensitivities. Sensitivity
and interaction each rank four alternatives, then validation selects among
them and the independent incumbent. Formula-only uses the first
interaction-surrogate candidate; candidates-only validates those four without
the incumbent. W-only and KV-only use the independent allocation on the named
axis and original precision on the other. All eight conditions and contrasts
are fixed before BOS test scoring.

## Measured fit and reference checks

The BOS fit gate uses profiling data only: finite 768-target losses, cache
correctness at the effective shapes, exact BF16 restoration, and at least
1,536 MiB estimated free VRAM. Headroom is allocator-based rather than a
continuously sampled global minimum. Both models passed; E4B proceeded under
the requested measured stop/go rule.
Official-wrapper reference checks use only the first profiling document.

| Model | BOS fit gate | Peak allocated MiB | Peak reserved MiB | Estimated minimum free MiB | Official-wrapper check |
| --- | --- | ---: | ---: | ---: | --- |
| E2B | Passed | 9,170.49 | 9,450 | 13,502 | Exact match |
| E4B | Passed | 14,606.39 | 14,940 | 8,012 | Exact match |

Both restored BF16 baselines exactly and scored all 768 targets in every fit
condition. The official full wrapper matches the evaluator's first profiling
window exactly for each model (absolute NLL difference 0, tolerance 1e-7), with
BOS ID 2 and identical raw targets. This validates that reference window, not
all contexts or decoding shapes. [E2B fit](assets/gemma-bos-results/e2b/preflight.json),
[E2B reference](assets/gemma-bos-validation/e2b-official-reference.json),
[E4B reference](assets/gemma-bos-validation/e4b-official-reference.json),
and [E4B fit](assets/gemma-bos-results/e4b/preflight.json).

## Test results

Both model columns use completed, audited BOS archives. NLL is nats per token; PPL
is `exp(NLL)`. Lower is better. No no-BOS scores are reused.

| Condition | E2B NLL | E2B PPL | E4B NLL | E4B PPL |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 2.116111 | 8.298802 | 1.959119 | 7.093075 |
| W only | 2.164793 | 8.712802 | 2.185135 | 8.891846 |
| KV only | 2.125324 | 8.375613 | 1.966435 | 7.145158 |
| Independent | 2.177535 | 8.824528 | 2.201912 | 9.042289 |
| Sensitivity | 2.177100 | 8.820693 | 2.196565 | 8.994068 |
| Interaction | 2.177535 | 8.824528 | 2.198418 | 9.010746 |
| Formula only | 2.181330 | 8.858081 | 2.198990 | 9.015901 |
| Candidates only | 2.181330 | 8.858081 | 2.198418 | 9.010746 |

E2B sensitivity selects an alternative to independent. Interaction retains the incumbent;
formula-only and candidates-only select the same candidate. Validation NLL is
2.055334 for sensitivity, 2.056141 for independent/interaction, and 2.056352 for
formula/candidates-only. Exact equality in the test table reflects shared
policies and shared scores, not general algorithm equivalence.
[E2B summary](assets/gemma-bos-results/e2b/summary.csv),
[selection lock](assets/gemma-bos-results/e2b/selection-lock.json),
[raw test scores](assets/gemma-bos-results/e2b/test-document-scores.csv).

E4B sensitivity and interaction both select alternatives to independent;
interaction and candidates-only select the same map. Validation NLL is
2.086492 for independent, 2.082975 for sensitivity, 2.072782 for
interaction/candidates-only, and 2.075233 for formula-only.
[E4B summary](assets/gemma-bos-results/e4b/summary.csv),
[selection lock](assets/gemma-bos-results/e4b/selection-lock.json),
[raw test scores](assets/gemma-bos-results/e4b/test-document-scores.csv).

Completed document-policy evaluations (identical final policies share scores):

| Model | Profiling | Validation | Test | Unique test policies |
| --- | ---: | ---: | ---: | ---: |
| E2B | 688 | 144 | 192 | 6 |
| E4B | 872 | 144 | 224 | 7 |

## All paired contrasts

The protocol uses 5,000 document-paired percentile bootstrap resamples, seed
42, and nominal 95% intervals. All eight contrasts per model are reported
without multiplicity correction. Intervals condition on fitted policies and
validation choices; they omit profiling/selection uncertainty and do not undo
prior exposure to the same 32 test documents. An interval spanning zero does
not establish equivalence.

| Contrast, nats/token | E2B estimate [95% interval] | E4B estimate [95% interval] |
| --- | ---: | ---: |
| `A = independent - w_only - kv_only + bf16` | +0.003529 [+0.000224, +0.006983] | +0.009462 [+0.006066, +0.012830] |
| Sensitivity - independent | -0.000435 [-0.002002, +0.001098] | -0.005347 [-0.007867, -0.002802] |
| Interaction - independent | +0.000000 [+0.000000, +0.000000] | -0.003494 [-0.012740, +0.006988] |
| Interaction - sensitivity | +0.000435 [-0.001098, +0.002002] | +0.001853 [-0.007329, +0.012040] |
| Formula only - candidates only | +0.000000 [+0.000000, +0.000000] | +0.000572 [-0.001903, +0.003108] |
| Candidates only - independent | +0.003795 [+0.000599, +0.007060] | -0.003494 [-0.012740, +0.006988] |
| Formula only - independent | +0.003795 [+0.000599, +0.007060] | -0.002923 [-0.012066, +0.007472] |
| Formula only - interaction | +0.003795 [+0.000599, +0.007060] | +0.000572 [-0.001903, +0.003108] |

`A` measures nonadditivity of joint weight/cache quantization. It is distinct
from allocation benefit: negative interaction-minus-sensitivity favors the
interaction method. Positive formula-only-minus-candidates-only favors
validation reranking within the interaction candidate set.

Both positive `A` estimates have nominal intervals excluding zero. They indicate
small excess joint degradation over the additive prediction in this fixed
sample, not an allocation benefit. Interaction-minus-sensitivity spans zero
in both models. For E2B, interaction-minus-independent and
formula-minus-candidates are exactly zero because their policy pairs are
identical; no reranking gain is observed. Candidates-only is worse than the
independent incumbent by 0.003795 nats/token, with a nominal interval excluding
zero. Thus the incumbent fallback protects the selected interaction method
from the candidate penalty in this run. Formula-minus-independent and
formula-minus-interaction repeat the same contrast through policy identity.

In E4B, sensitivity-minus-independent is -0.005347 nats/token with a nominal
interval excluding zero. Interaction does not establish an advantage over
sensitivity or independent. Formula-minus-candidates is +0.000572 with an
interval spanning zero, so the reranking benefit is not established. Here
interaction and candidates-only are the same map; their repeated contrasts
are not independent evidence.
[All E2B contrasts](assets/gemma-bos-results/e2b/contrasts.csv),
[all E4B contrasts](assets/gemma-bos-results/e4b/contrasts.csv).

## Exact storage budgets

Equal-cost groups assign `floor(group_size / 2)` units to 8 bits and the rest
to 4 bits. Candidate swaps remain within groups, preserving each axis's exact
bit-weighted cost. Odd groups round down. With BOS, global KV producers retain
1,024 positions rather than the no-BOS run's 1,023; sliding producers still
retain 511. Thus an unchanged raw manifest does not imply an unchanged logical
KV budget. The following budgets come from the completed BOS search plans.

| Model | Axis | Targeted scalars | 4-/8-bit units | Nominal payload bits | Weighted average bits/scalar |
| --- | --- | ---: | ---: | ---: | ---: |
| E2B | W | 1,835,532,288 | 18 / 17 | 10,928,259,072 | 5.953728 |
| E2B | KV | 6,285,312 | 8 / 7 | 35,614,720 | 5.666341 |
| E4B | W | 3,890,216,960 | 22 / 20 | 22,963,814,400 | 5.902965 |
| E4B | KV | 18,853,888 | 12 / 12 | 113,123,328 | 6.000000 |

E2B's local KV group has 12 units costing 261,632 scalars each (six at 8 bits);
its global group has three units costing 1,048,576 scalars each (one at 8 bits).
E4B has 20 local KV units costing 523,264 scalars each (ten at 8 bits), and
four global units costing 2,097,152 scalars each (two at 8 bits).
[Exact E2B cost groups and allocations](assets/gemma-bos-results/e2b/search-plan.json),
[E4B cost groups and allocations](assets/gemma-bos-results/e4b/search-plan.json).

Nominal payload excludes scale metadata and untargeted parameters. QDQ tensors
remain BF16, and native cache views can retain larger backing allocations.
These budgets are not measured memory savings, and no packed-kernel speed or
memory-reduction claim follows.

## Interpretation and scope

BF16 has the lowest NLL among all eight tested conditions in both models.
Independent exceeds BF16 by 0.061424 nats/token in E2B and 0.242793 in E4B.
The no-BOS BF16 NLLs were 3.387463 and 3.029996, versus 2.116111 and 1.959119
with BOS on the same respective targets. The apparent quantization advantage
from the no-BOS runs does not recur, and neither model reproduces a supported
reranking gain. Input formatting therefore materially changes the earlier
interpretation; the no-BOS findings should remain secondary evidence.

The positive nonadditivity estimates do not establish that modeling those
interactions yields better allocations. E4B's sensitivity improvement over
independent is a separate, nominal finding. E2B's exact-zero contrasts arise
from policy identity and fallback, not proof that the algorithms are generally
equivalent. These results support an empirical comparison under the stated
format, sample, and budget constraints.

Do not pool BOS and no-BOS rows: the new input format also changes profiling,
selected allocations, and global KV costs. The retained targets allow a useful
format sensitivity comparison, but not an isolated causal estimate of BOS for
adaptively selected quantized policies.

Results apply to this fixed sample, BF16/QDQ path, and 257-token prefix
with 128-token chunks. They do not establish serial-decoding equivalence or
generalization to other contexts. Qwen differs in tokenizer, FP16 precision,
architecture, and feasible allocation space; compare allocation methods within
models rather than ranking raw cross-family NLL. Gemma 3 4B remains untested
pending model access.

## Evidence and reproduction

Both completed archives passed independent CPU audits. Their manifests,
protocols, selection/test-start locks, document scores, summaries, and
completion hashes bind the following runs:

| Model | Protocol ID prefix | Archived evidence |
| --- | --- | --- |
| E2B | `48236beea9e4` | [Protocol](assets/gemma-bos-results/e2b/protocol.json), [manifest](assets/gemma-bos-results/e2b/manifest.json), [test-start lock](assets/gemma-bos-results/e2b/test-start-lock.json), [completion](assets/gemma-bos-results/e2b/completion.json) |
| E4B | `e0fd861780162` | [Protocol](assets/gemma-bos-results/e4b/protocol.json), [manifest](assets/gemma-bos-results/e4b/manifest.json), [test-start lock](assets/gemma-bos-results/e4b/test-start-lock.json), [completion](assets/gemma-bos-results/e4b/completion.json) |

[Source provenance](assets/gemma-bos-validation/source-provenance.json) binds
all seven executed sources to implementation commit `18b4daa`, recording
exact-byte SHA-256 and LF-normalized hashes for Windows/Git line-ending
comparison. The BOS protocol was fixed before GPU execution. The 39-test suite
passed; both independent official-wrapper reference checks passed. These checks
complement rather than replace artifact audit and statistical limitations.
[Reproduction checks](assets/gemma-bos-validation/reproduction-checks.json)
record both audit passes, all-document raw-manifest/768-target equality,
reference agreement, the 39-test result, and source/link verification.

The CPU-only audit replays selection, budget checks, means, and paired
intervals; it checks artifact integrity, while reference checks address model
and scoring correctness:

```powershell
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py audit --model e2b --input-format bos --output docs/assets/gemma-bos-results/e2b
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py audit --model e4b --input-format bos --output docs/assets/gemma-bos-results/e4b
```

The [BOS protocol](gemma-bos-protocol.md) is the interpretation contract. The
[no-BOS report](gemma-results.md) is retained as secondary evidence, not the
primary native-input experiment.
