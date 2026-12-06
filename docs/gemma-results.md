# Gemma allocation results: no-BOS reference

This report preserves the earlier no-BOS experiment. The
[BOS-inclusive rerun](gemma-bos-results.md) is the primary follow-up; scores from
the two input formats are never pooled.

Both corrected Gemma 4 runs are complete under the inherited **no-BOS** protocol.
They support validation reranking over the formula-only candidate at the nominal
95% interval level. Neither establishes an
interaction-aware allocation advantage over the sensitivity or independent
methods, and neither establishes nonzero weight/cache nonadditivity. E2B and
E4B both fit the tested 24 GB GPU. An independent E2B official-wrapper check
matches the scorer exactly, but adding BOS substantially lowers BF16 loss on
the eight profiling documents. The separate BOS-inclusive experiment addresses
that input-format limitation. Gemma 3 4B is deferred pending model access.

Only corrected runs are reported below. Initial runs were invalidated because
a whole-model BF16 cast rounded native FP32 rotary-position (RoPE) buffers.
Their scores and calibration were discarded; the current archives come from
fresh runs preserving those buffers and have passed copied-folder audits.

## Protocol and measured fit

The [fixed protocol](gemma-experiments.md) uses pretrained checkpoints,
WikiText-2, seed 42, and separate 8/16/32-document profiling/validation/test sets.
Each document contributes one 1,024-token window with 256 prefix tokens and
768 scored targets; batch size is one and scoring chunks contain 128 tokens.
Tokenization uses `add_special_tokens=False`, so these windows omit BOS.
Each test condition has 24,576 scored targets. All eight conditions and paired
contrasts were declared before test scoring.

Compared with Qwen, this extension uses BF16 rather than FP16 model weights and
learns new allocations for Gemma's unequal weight costs and shared physical KV
caches. Native higher-precision buffers retain their loaded dtypes. E2B has
35 weight units and 15 physical KV producers; E4B has 42 and 24. Each layer's
interaction probe upgrades its weight unit and physical cache source, including
shared consumers. Equal-cost groups constrain the search, so its feasible
allocations differ from Qwen's. Tokenizers also differ: raw NLL/PPL should not
be used to rank the model families.

| Model | Corrected fit gate | Peak allocated MiB | Peak reserved MiB | Estimated minimum free MiB | Result status |
| --- | --- | ---: | ---: | ---: | --- |
| Gemma 4 E2B | Passed | 9,170.48 | 9,452 | 13,500 | Complete, archived and audited |
| Gemma 4 E4B | Passed | 14,606.86 | 14,940 | 8,012 | Complete, archived and audited |
| Gemma 3 4B | Not run | N/A | N/A | N/A | Model access pending |

The RTX 4090 reports 24,563.5 MiB total memory. The gate uses profiling data only
and requires at least 1,536 MiB estimated headroom. Both models' BF16, all-4-bit,
mixed, and restored-BF16 checks scored 768 targets; restoration was exact.
Headroom is an allocator-based estimate, not continuous sampling of global GPU
free memory. E4B therefore passed the requested measured stop/go gate.
[Archived E2B fit measurements](assets/gemma-results/e2b/preflight.json),
[E4B fit measurements](assets/gemma-results/e4b/preflight.json).

## Test results

NLL is in nats per token; PPL is `exp(NLL)`. `w_only` and `kv_only` use the
independent allocation on the indicated axis and the original precision on the
other. The validation-selected methods each compare four surrogate-ranked
candidates with the independent incumbent. `formula_only` selects the top
interaction-surrogate candidate; `candidates_only` uses validation to select
among those four without the incumbent. The eight labels correspond to seven
unique evaluated policies per model (224 document-policy evaluations each).

### E2B

| Condition | Validation NLL | Test NLL | Test PPL |
| --- | ---: | ---: | ---: |
| BF16 | N/A | 3.387463 | 29.590787 |
| W only | N/A | 3.036205 | 20.826057 |
| KV only | N/A | 3.068008 | 21.499036 |
| Independent | 2.682551 | 2.766997 | 15.910779 |
| Sensitivity | 2.681270 | 2.766251 | 15.898925 |
| Interaction | 2.659756 | 2.754639 | 15.715371 |
| Formula only | 2.703005 | 2.799456 | 16.435711 |
| Candidates only | 2.659756 | 2.754639 | 15.715371 |

[Full summary](assets/gemma-results/e2b/summary.csv),
[selection lock](assets/gemma-results/e2b/selection-lock.json), and
[paired document scores](assets/gemma-results/e2b/test-document-scores.csv).

### E4B

| Condition | Validation NLL | Test NLL | Test PPL |
| --- | ---: | ---: | ---: |
| BF16 | N/A | 3.029996 | 20.697154 |
| W only | N/A | 2.865299 | 17.554297 |
| KV only | N/A | 3.045141 | 21.012997 |
| Independent | 2.739466 | 2.861789 | 17.492794 |
| Sensitivity | 2.728151 | 2.860195 | 17.464926 |
| Interaction | 2.735855 | 2.859393 | 17.450933 |
| Formula only | 2.751485 | 2.872627 | 17.683418 |
| Candidates only | 2.735855 | 2.859393 | 17.450933 |

[Full summary](assets/gemma-results/e4b/summary.csv),
[selection lock](assets/gemma-results/e4b/selection-lock.json), and
[paired document scores](assets/gemma-results/e4b/test-document-scores.csv).

In both models, sensitivity and interaction selected alternatives to
independent. Interaction and candidates-only selected the same map, so
incumbent fallback had no observed effect for either interaction candidate set.

## Paired contrasts

These are document-paired percentile bootstrap 95% intervals, using 5,000
resamples and seed 42. They condition on the fitted maps and validation
selection; they do not include uncertainty from redoing profiling or selecting
policies on new validation sets. The test sample is only 32 documents. Intervals
are contrast-specific: eight predeclared contrasts were examined per model,
without a familywise multiplicity adjustment. Interval exclusions are nominal
evidence rather than multiplicity-controlled conclusions.

| Contrast, nats/token | E2B estimate | E2B 95% interval | E4B estimate | E4B 95% interval |
| --- | ---: | ---: | ---: | ---: |
| `A = independent - w_only - kv_only + bf16` | +0.050247 | [-0.021003, +0.120360] | -0.018655 | [-0.052634, +0.016929] |
| Sensitivity - independent | -0.000745 | [-0.002225, +0.000713] | -0.001594 | [-0.006203, +0.002886] |
| Interaction - independent | -0.012357 | [-0.026053, +0.001845] | -0.002396 | [-0.013738, +0.008315] |
| Interaction - sensitivity | -0.011612 | [-0.025017, +0.002847] | -0.000802 | [-0.013215, +0.010818] |
| Formula only - candidates only | +0.044817 | [+0.008641, +0.079007] | +0.013234 | [+0.009689, +0.016820] |
| Formula only - independent | +0.032460 | [-0.003311, +0.069290] | +0.010838 | [-0.000537, +0.021587] |

Positive `A` means joint NLL exceeds the additive prediction from separate
weight and cache changes. Its point estimate is positive in E2B and negative in
E4B, but both intervals span zero: neither establishes nonzero nonadditivity.
This is distinct from allocation benefit. Interaction-minus-sensitivity is the
direct comparison, where negative values favor interaction-aware allocation.
Both point estimates favor interaction, but both intervals span zero; neither
benefit nor equivalence is established.

Formula-only minus candidates-only is positive with intervals excluding zero
in both models. This supports validation reranking over the formula's first
candidate within each fitted candidate set. It does not establish that
interaction-based candidate generation outperforms sensitivity-based generation.
Interaction and candidates-only are identical in both models, so
formula-minus-interaction duplicates the reranking contrast, and
candidates-minus-independent duplicates interaction-minus-independent.
[All E2B contrasts](assets/gemma-results/e2b/contrasts.csv),
[all E4B contrasts](assets/gemma-results/e4b/contrasts.csv).

## Storage budgets

Each equal-cost group assigns `floor(group_size / 2)` units to 8 bits and the
remainder to 4 bits. Candidate swaps stay inside these groups, preserving the
exact bit-weighted sum on each axis. Odd groups round down; the budget is not
exactly six bits per scalar.

| Model | Axis / group | Scalars per unit | Units | 8-bit units |
| --- | --- | ---: | ---: | ---: |
| E2B | W, local producers | 35,389,440 | 12 | 6 |
| E2B | W, global producers | 42,467,328 | 3 | 1 |
| E2B | W, local consumers | 62,914,560 | 16 | 8 |
| E2B | W, global consumers | 69,206,016 | 4 | 2 |
| E2B | KV, local producers | 261,632 | 12 | 6 |
| E2B | KV, global producers | 1,047,552 | 3 | 1 |
| E4B | W, local consumers | 89,128,960 | 15 | 7 |
| E4B | W, local producers | 91,750,400 | 20 | 10 |
| E4B | W, global consumers | 99,614,720 | 3 | 1 |
| E4B | W, global producers | 104,857,600 | 4 | 2 |
| E4B | KV, local producers | 523,264 | 20 | 10 |
| E4B | KV, global producers | 2,095,104 | 4 | 2 |

All five joint allocation conditions share these budgets within each model:

| Model | Axis | Targeted scalars | 4-/8-bit units | Nominal payload bits | Weighted average bits/scalar |
| --- | --- | ---: | ---: | ---: | ---: |
| E2B | W | 1,835,532,288 | 18 / 17 | 10,928,259,072 | 5.953728 |
| E2B | KV | 6,282,240 | 8 / 7 | 35,598,336 | 5.666504 |
| E4B | W | 3,890,216,960 | 22 / 20 | 22,963,814,400 | 5.902965 |
| E4B | KV | 18,845,696 | 12 / 12 | 113,074,176 | 6.000000 |

KV costs count retained K and V scalars once per physical producer at the fixed
window length. These are ideal packed-payload budgets, excluding scale metadata
and untargeted parameters; they are not measured VRAM savings. QDQ leaves
tensors in BF16, and cache views may retain larger backing allocations.
[Exact E2B groups, maps, and budgets](assets/gemma-results/e2b/search-plan.json),
[E4B groups, maps, and budgets](assets/gemma-results/e4b/search-plan.json).

## Scope and remaining validation

All quantized E2B conditions have lower NLL than BF16 here; independent reduces
NLL by 0.620466. E4B independent also reduces NLL (by 0.168207), while its KV-only
condition increases NLL. These observations are conditional on the checkpoints,
dataset sample, numerical path, and evaluation format. They do not show that
quantization generally improves Gemma. The inherited window protocol uses
`add_special_tokens=False`: random contiguous windows omit BOS although the
Gemma 4 tokenizer defaults to adding it. Tokenizer-native BOS formatting has not
been evaluated in the held-out experiment.

The completed independent E2B reference check loads the official full
`Gemma4ForConditionalGeneration` wrapper with native FP32 RoPE buffers and the
same text SDPA backend. On the first profiling window, its BF16 NLL is
4.4089964683698595, exactly matching the corrected evaluator across 768 targets
(absolute difference 0; tolerance 1e-7). This supports the evaluator's loading
and scoring path for that window; it does not validate the no-BOS input format
as representative of native Gemma use.

An exploratory BF16-only check then adds the configured BOS token to all eight
fixed E2B profiling windows. The sequence/prefix lengths change from 1,024/256
to 1,025/257, preserving the same 768 target tokens per document and chunk size
128. Mean training NLL falls from **3.592357 to 2.222607** (change -1.369750),
with lower loss on all eight documents. No validation or test scores, selected
maps, or quantized policies were changed or evaluated by this diagnostic.
These training means must not be compared directly with the test table above.
[Official-wrapper and BOS evidence](assets/gemma-validation/official-wrapper-bos-e2b.json),
[executed diagnostic script](../scripts/diagnostics/verify_gemma_native_wrapper.py).

The size of this format effect motivated the separately frozen BOS-inclusive
protocol, which repeats profiling, candidate generation, validation selection,
and test scoring for every condition in both models. The diagnostic itself does not determine quantized-method
rankings with BOS, establish the E4B BOS effect, or prove that BOS fully explains
the observed quantized-versus-BF16 differences. Current allocation conclusions
remain conditional on the completed no-BOS protocol.

The corrected-loader training-only diagnostic still shows sequence-shape
sensitivity: BF16 math attention had cross-shape per-token NLL MAE 0.173897,
versus 0.00001530 after converting the same loaded weights to FP32 while
preserving the native FP32 rotary buffers. Same-shape cached/uncached logits
agreed exactly, as did hooked/unhooked text-model scoring over a full training
window. These checks complement the independent official-wrapper comparison
above. The FP32 diagnostic is not a separate FP32 checkpoint or a repeat
of the experiment. [Corrected diagnostic](assets/gemma-validation/diagnose-e2b-fp32.json),
[executed FP32 diagnostic script](../scripts/diagnostics/diagnose_e2b_fp32.py).

Results apply to fixed 128-token chunks with a 256-token prefix, not serial
decoding or arbitrary chunk sizes. Only targeted decoder attention/MLP linear
weights and physical KV caches are simulated as quantized; embeddings,
per-layer embeddings and their projections, normalization, the tied output
head, and multimodal encoders are outside the weight target. There is no packed
low-bit kernel, throughput, or end-to-end memory-reduction result.

## Cross-model interpretation

The shared result is a benefit from validating and reranking the formula's
candidate set, with nominal 95% intervals excluding zero in both separately
fitted models. The data do not establish that adding interaction terms improves
allocation over sensitivity-only search, or that weight/cache nonadditivity is
nonzero. The two signs of `A` also argue against claiming a consistent direction
from these runs. These are within-model conclusions under one fixed no-BOS protocol,
not a ranking of model quality or a general cross-architecture law. Gemma 3 4B
remains untested.

## Evidence and audit

The corrected archives bind each run through its manifest, protocol,
test-start lock, and completion record:

| Model | Protocol ID prefix | Archived evidence |
| --- | --- | --- |
| E2B | `564ec8ef3f31` | [Manifest](assets/gemma-results/e2b/manifest.json), [protocol](assets/gemma-results/e2b/protocol.json), [test-start lock](assets/gemma-results/e2b/test-start-lock.json), [completion](assets/gemma-results/e2b/completion.json) |
| E4B | `57cd7643fe43` | [Manifest](assets/gemma-results/e4b/manifest.json), [protocol](assets/gemma-results/e4b/protocol.json), [test-start lock](assets/gemma-results/e4b/test-start-lock.json), [completion](assets/gemma-results/e4b/completion.json) |

Both archives record FP32 rotary buffers and exclude the invalid initial runs.

The CPU-only audit verifies hashes, split separation, selection replay, budgets,
scores, and bootstrap contrasts from archived artifacts. It verifies internal
consistency, while model correctness additionally requires the numerical and
reference checks above:

```powershell
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py audit --model e2b --output docs/assets/gemma-results/e2b
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py audit --model e4b --output docs/assets/gemma-results/e4b
```

See [execution and audit instructions](gemma-experiments.md) for pinned setup and
preflight/run and diagnostic commands. Both corrected experiment archives and
the E2B official-wrapper/BOS diagnostic are complete. See the separate
[BOS-inclusive report](gemma-bos-results.md) for the corrected format and its
repeated-test limitations.
