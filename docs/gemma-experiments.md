# Gemma cross-model experiments

The first extension evaluates the pretrained `google/gemma-4-E2B` and
`google/gemma-4-E4B` checkpoints. Gemma 3 4B is deferred pending model access.
E4B must pass the measured fit gate before the full experiment runs. No model is
replaced with a prequantized checkpoint to make it fit.

Use `--input-format bos` for the BOS-inclusive experiment. The CLI keeps
`no-bos` as its compatibility default, so the flag is explicit in every command
below. The [BOS rerun protocol](gemma-bos-protocol.md) fixes the comparison and
documents prior exposure to the same test documents.

## Fixed protocol

- Use an isolated Python 3.12 environment and `pip install -r requirements-gemma.txt`.
  The verified runtime uses CUDA 12.8 on an RTX 4090. Set `HF_HOME` to a cache
  drive with sufficient free space before downloading or running models.
- Model revisions are pinned in `src/gemma_experiment.py`.
- WikiText-2 uses the original pinned dataset revision, seed 42, 8 profiling
  articles, 16 validation articles, and 32 held-out test articles.
- The raw manifest retains each article's 1,024-token window. BOS mode prepends
  the loaded model's BOS token once: effective length 1,025 and prefix 257, with
  the original 768 targets unchanged. No EOS or chat template is appended.
  Batch size is one and scoring chunks contain 128 tokens. The original no-BOS
  variant uses length 1,024 and prefix 256; its scores stay in a separate archive.
- The Gemma extension uses a BF16 model and QDQ simulation. Embeddings, per-layer
  embeddings, normalization, and multimodal encoders are outside the decoder
  linear-weight quantization target. Actual tensors remain 16-bit.
- Allocation is learned independently for each model. Existing Qwen layer maps,
  profiling scores, or candidate selections are never reused.
- All contrasts, including the candidates-only ablation, are fixed before the
  new test scoring. BOS profiles and selections are recomputed. The same Gemma
  test documents were inspected in the earlier no-BOS run, so this is a corrected
  repeated evaluation, not a new untouched confirmatory holdout.

## Physical cache units and equal budgets

Gemma 4 shares KV caches. E2B has 35 decoder layers but only 15 physical cache
producers; E4B has 42 decoder layers and 24 producers. A KV decision is assigned
to each producer, and all consumers see that producer's quantized cache.

Weights are profiled per decoder layer. Cache sensitivities are profiled per
physical producer. For W layer `i`, the interaction probe upgrades that layer
and its physical cache source together. The surrogate includes this interaction
when both decisions are 8-bit, counting the cache's own sensitivity only once.

Because layers and cache geometries differ, merely counting 8-bit layers would
not preserve storage budgets. W units are grouped by targeted parameter count;
KV units by retained scalar count at the fixed sequence length. Each equal-cost
group has `floor(group_size / 2)` units at 8 bits and the remainder at 4 bits.
Candidate swaps remain within their groups. Singleton groups remain at 4 bits.
The budget therefore can be slightly below six bits on average, and its exact
value is recorded in `search-plan.json`. Nominal packed payload excludes scales
and other model tensors and is not measured GPU memory.
The KV budget counts logical retained elements. Native sliding-cache views can
keep larger backing storage; the fit gate measures actual GPU memory separately.
BOS mode retains 1,024 positions per global producer and 511 per sliding
producer, versus 1,023 and 511 in the no-BOS variant.

## Fit gate

```powershell
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py preflight --model e4b --input-format bos
```

The fit gate runs the scorer smoke checks and scores a full training window with
BF16, all-4-bit, mixed-budget, and restored-BF16 policies. It requires finite
loss, 768 scored targets, restored baseline agreement, and at least 1,536 MiB of
estimated minimum globally free VRAM. This conservative estimate subtracts the
difference between peak and current reserved memory from current global free
memory; it is not a continuously sampled minimum. The gate records both current
free memory and this estimate, peak allocated and reserved memory, elapsed time,
and any failure in `preflight.json`. Initialization errors, including an OOM
while loading weights, are recorded in `initialization-failure.json`.
No validation or test loss is used to decide whether a model
fits. A failed gate blocks the experiment; E4B should be dropped if its measured
gate fails on the intended 24GB GPU.

The scorer disables optional Hub kernels and uses native PyTorch SDPA.
Correctness gates compare native versus QDQ-hooked caches at identical chunk
sizes, cached versus uncached logits at identical sequence shapes (including
sliding-window rollover), causal suffix invariance, and exact
weight restoration. Cross-shape BF16 errors are recorded as diagnostics.
An initial run was superseded after detecting a loader error: a whole-model BF16
cast rounded native FP32 RoPE frequency buffers. Fresh loading now casts only
injected-model parameters, preserves native buffer values, and rejects non-FP32
RoPE buffers. Regression tests check both buffer values and dtypes against
Transformers loading. All reported results must come from the corrected loader;
initial scores and calibration artifacts are excluded.
Comparisons fix the prefix for each input format (257 with BOS, 256 without)
and the 128-token chunk size; they do not establish serial-decoding equivalence.
The corrected-loader E2B FP32 diagnostic records measured errors, train-window
checks, and environment. FP32 checks use the same BF16-loaded weights converted
to FP32, preserving native FP32 rotary buffers; they are not a separate checkpoint.

## Run and resume

```powershell
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py preflight --model e2b --input-format bos
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py run --model e2b --input-format bos
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py preflight --model e4b --input-format bos
.\.venv\Scripts\python.exe scripts/run_gemma_experiments.py run --model e4b --input-format bos
```

Run models sequentially on the single GPU. Output defaults to
`results/gemma-bos/<model>` for BOS or `results/gemma/<model>` without it; both
are ignored by Git. `--output PATH` selects another
directory. `--max-minutes N` pauses at a per-document checkpoint; repeating the
same command resumes only missing scores. Source files, model revision,
environment, geometry, and token manifest are frozen in the protocol. A change
requires a fresh output directory. Do not relax a frozen protocol to reuse
incompatible scores.
Version 2 protocols additionally freeze the raw/effective lengths, BOS ID,
formatted-window hash, and KV budget length. Version 1 no-BOS archives remain
CPU-auditable; source changes prevent resuming them with the current runner.

The training stage scores an all-4-bit baseline, every individual W upgrade,
every physical KV upgrade, and every W/cache-source joint upgrade. It then
generates four sensitivity candidates and four interaction candidates under the
same budget. Validation selects the best map with independent as incumbent; a
separate selection excludes independent for the candidates-only ablation.

Final conditions are BF16, W-only, KV-only, independent, sensitivity-selected,
interaction-selected, formula-only, and candidates-only. Identical final maps
share raw evaluations. Policies and contrasts are frozen before any test score
is computed. Reported intervals use 5,000 paired document bootstrap resamples,
seed 42. They condition on the fitted allocation and do not include uncertainty
from choosing a different profiling sample.
The direct interaction-minus-sensitivity contrast tests the allocation benefit
of modeling interactions; a negative value favors the interaction method.

## Verify the completed evidence

```powershell
python scripts/run_gemma_experiments.py audit --model e2b --input-format bos
python scripts/run_gemma_experiments.py audit --model e4b --input-format bos
```

The audit needs Python only. It recomputes profiling effects, candidate rankings,
validation selections, final means, and every paired interval from the raw CSVs;
it also checks the fit gate, CSV exports, manifest and selection/completion hashes. Important artifacts are
`protocol.json`, `manifest.json`, `preflight.json`, the three document-score CSVs,
`profile-plan.json`, `search-plan.json`, `selection-lock.json`,
`test-start-lock.json`, `summary.csv`, `contrasts.csv`, `results.json`, and
`completion.json`.

Compare allocation methods within each model. Tokenizers differ across model
families, so raw NLL/perplexity values should not be ranked directly between
Qwen and Gemma. BF16 versus the original Qwen FP16 run, different architectures,
and the fixed per-cost-group search space are explicit scope differences.

## Independent reference and input-format diagnostics

For either BOS model, run the independent full-wrapper comparison after its
preflight and before its full experiment, with no other GPU job running:

```powershell
.\.venv\Scripts\python.exe scripts/diagnostics/verify_gemma_bos_reference.py --reference-dir results/gemma-bos/e2b --output results/gemma-bos/e2b-official-reference.json
.\.venv\Scripts\python.exe scripts/diagnostics/verify_gemma_bos_reference.py --reference-dir results/gemma-bos/e4b --output results/gemma-bos/e4b-official-reference.json
```

This loads the pinned official `Gemma4ForConditionalGeneration`, derives BOS
inputs independently from the raw manifest, and compares the first profiling
window's BF16 score at absolute tolerance 1e-7. It reads no validation/test scores.
`--cache-dir PATH` overrides the local checkpoint cache.

The completed E2B official full-wrapper check exactly matches the corrected
scorer on the first profiling window. A separate exploratory check on all eight
profiling windows adds BOS while preserving the same scored tokens: sequence
length becomes 1,025 and prefix length 257. Mean BF16 training NLL changes from
3.592357 to 2.222607. No validation/test data or quantized policies enter this
check. See the [results and limitations](gemma-results.md) and
[archived diagnostic](assets/gemma-validation/official-wrapper-bos-e2b.json).

Run this diagnostic only when the experiment GPU queue is idle:

```powershell
.\.venv\Scripts\python.exe scripts/diagnostics/verify_gemma_native_wrapper.py --reference-dir docs/assets/gemma-results/e2b --cache-dir D:/codex-gemma-cache/hub --output results/gemma/official-wrapper-bos-e2b.json
```

The [executed FP32 diagnostic](../scripts/diagnostics/diagnose_e2b_fp32.py) and
its [output](assets/gemma-validation/diagnose-e2b-fp32.json) additionally document
cross-shape arithmetic sensitivity. Neither diagnostic replaces the frozen
experiment or changes its selection. BOS runs use fresh profiling, selection,
and test scores for every method; do not mix those scores into the no-BOS archives.
