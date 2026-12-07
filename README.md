# CS60302 Fall 2026 · Team 11/13

This project evaluates layer-wise precision choices for model weights (W) and the key/value (KV) cache of Qwen2.5-1.5B on fixed WikiText-2 windows. It uses quantize-dequantize simulation to measure held-out language-model loss.

| Experiment | Comparison |
| --- | --- |
| A | Compare FP16, weight-only quantization, KV-only quantization, and joint quantization to measure the W×KV interaction. |
| B | Compare independent, sensitivity-selected, and interaction-aware allocations under the same 4/8-bit layer budgets. |
| C (optional) | Compare LLM-proposed layer allocations with a formula baseline under the same constraints. |

The completed runs and slide plan are available in the [final experiment report](docs/final-results.md) and [final presentation outline](docs/final-presentation.md).

## Start in Colab

Each [notebook](notebooks) includes the shared Python code. Upload the assigned IPYNB to Colab, select **Runtime → Change runtime type → GPU**, and choose **Runtime → Run all**. Authorize Drive access when prompted. Outputs and checkpoints go to **My Drive → WKV_experiments** by default.

| Runner | Notebook | Layers | Output |
| --- | --- | --- | --- |
| 1 | [01 Profile runner 1](notebooks/01_profile_runner1.ipynb) | 0–6 | `profile_01.csv` |
| 2 | [02 Profile runner 2](notebooks/02_profile_runner2.ipynb) | 7–13 | `profile_02.csv` |
| 3 | [03 Profile runner 3](notebooks/03_profile_runner3.ipynb) | 14–20 | `profile_03.csv` |
| 4 | [04 Profile runner 4](notebooks/04_profile_runner4.ipynb) | 21–27 | `profile_04.csv` |

The four runners can profile in parallel on separate Colab sessions and Drives. Use the same settings everywhere. Each session measures a uniform W4/KV4 baseline and all three precision changes for its assigned layers. It also checks layer 0 on two documents to detect mismatches across GPUs.

When profiling finishes, send the original CSVs to runner 2, who collects them for runner 3. If the automatic browser download is blocked, retrieve the CSVs from Drive. To use a shared Drive folder, point every notebook at that folder in its first settings cell.

Use the English notebooks together in a fresh results folder when switching from the earlier Korean notebooks. The translated proposal prompt is part of the shared source, so older profile CSVs carry a different protocol fingerprint.

## Validate candidates and report results

1. Runner 3 opens [05 Validate candidates](notebooks/05_validate_candidates.ipynb) and uploads the four profile CSVs when prompted. The notebook checks compatibility, merges the profiles, and validates the candidates for experiment B. With the default settings, it downloads `test_inputs.zip`. To also run experiment C, set `PREPARE_OPTIONAL_C = True` before running notebook 05.
2. For experiment C, runner 3 sends `optional_c_prompt.txt` from notebook 05 to the team's chosen LLM. In [06 Validate optional C](notebooks/06_validate_optional_c.ipynb), enter the displayed model name and JSON response in `LLM_MODEL` and `LLM_RESPONSE`. If the response violates the constraints, make one correction with `LLM_ATTEMPT = 2`. Use `SKIP_C = True` to record a decision to stop the optional run. Notebook 06 produces `test_inputs.zip`.
3. Runner 4 opens [07 Final evaluation](notebooks/07_final_evaluation.ipynb) and uploads the handoff ZIP when prompted. Teammates using one shared Drive folder can reuse the locked files there. Final outputs appear under `results/main` and include `summary.csv`, `contrasts.csv`, `results.json`, and PNG plots.

The handoff ZIP contains the fixed window manifest, the selected allocations for B, and any finalized decision or result for C. Run notebooks 05–07 in order, with one person per stage when using a shared folder. The test notebook locks the allocations before opening the held-out split.

## Keep runs within Colab limits

- The notebooks retain Colab's CUDA-enabled PyTorch, keep one FP16 model on the GPU, and store original linear weights on the CPU. Scoring uses batch size one.
- Rerun with the same settings and Drive folder after a disconnect. Completed profiling layers are reused. An interrupted layer is measured again with the new session's baseline. Validation and testing reuse completed scores from a matching code, data, and GPU environment.
- Set `MAX_GPU_MINUTES` to pause at a checkpoint after the allotted time. The default value of zero runs until the stage completes.
- To reduce profiling time, agree on `TRAIN_DOCUMENTS = 4` before starting. If VRAM is tight, agree on `CHUNK_TOKENS = 64`. Change the settings in every notebook and start in a new results folder.
- If the shared layer check flags a mismatch, the affected runner should set `RERUN_LAYERS`. Keep the same `REPAIR_ID` while resuming one repair and increase it for a new repair. Before candidate selection begins, runner 3 can set `REPLACE_PROFILE_CSVS = True` in notebook 05 to upload corrected CSVs. After its inputs are frozen, use a new folder for a changed profile.
- If there is only time for experiment A, set `MODE = 'uniform_A_only'` in notebook 07. It evaluates four uniform 4-bit and FP16 conditions and saves them under `results/uniform_a`.

Free-tier GPU availability and session limits vary. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

The smoke checks cover FP16 scoring, KV cache updates, weight restoration, and replay with a fixed chunk size. Low-bit differences between token-by-token and chunked scoring are recorded separately. All experiment comparisons use one chunk configuration.

## Analyze candidate prediction errors

Compare the archived train-profile surrogate predictions against the nine-policy
validation run, expressing every candidate's change relative to independent:

```sh
python scripts/analyze_candidate_predictions.py
# Optional figure, with matplotlib installed:
python scripts/analyze_candidate_predictions.py --plot
```

Outputs go to `results/candidate_analysis/`. S1–S4 and I1–I4 identify the
sensitivity and interaction shortlists in their original rank order. Negative
NLL changes indicate improvement. The script checks that the archived profiles
reproduce both shortlists. It uses no model, GPU, or test scores. This diagnostic
compares train-derived predictions with validation observations; it cannot by
itself distinguish a change of precision background from a data-split effect.

## Develop and test

### Repeat A/B with fresh Qwen2.5-7B allocations on server GPU 0

Completed A/B and Run 09/10 results, limitations, and archived evidence are in
[the Qwen2.5-7B report](docs/qwen7b-results.md). Verify the archived numbers with
`python scripts/verify_qwen7b_results.py` (no GPU or network). Optional C has a
prepared prompt and runner, but no completed LLM evaluation in this archive.

`scripts/run_qwen7b.py` uses `/data/LLMs/Qwen2.5-7B`. It measures new 7B train
profiles and chooses new 7B allocations; it does **not** reuse the 1.5B bit maps
or compare 7B scores to the 1.5B archive as replay drift. The shared QDQ,
28-layer / 14-high-bit budgets, 38,808-neighbor ranking, validation selection,
paired bootstrap, and A/B reporting are reused. Optional experiment C is not run.

Activate the existing `duo` environment. Keep the packages in
`requirements-server.txt`; dataset reading needs `pyarrow`, and final plots need
`matplotlib`. First run only the smoke checks:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b.py --stage smoke
```

Then run the entire sequence on physical GPU 0:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b.py --stage all
```

The default directory is `results/qwen7b_fresh/`. The stages are:

| Stage | Work and outputs |
| --- | --- |
| `prepare` | Hash local model/tokenizer files and save train/validation windows; no model inference or test read. Can run without the GPU launcher. |
| `smoke` | Shared checks with native FP16-head diagnostics; save `smoke.json`. |
| `profile` | Sequentially run all four layer shards on one GPU; save `profile_01.csv` through `profile_04.csv`. `--runner 2` limits this stage to layers 7–13. |
| `search` | Merge 7B train profiles, rank candidates, validate up to 9 unique maps on 16 validation documents, and freeze `policies.json`. |
| `diagnose` | Four-condition swap decomposition around the **7B** independent map on validation; save `diagnostics/rank1/results.json` and per-document scores. `--candidate-rank 4` selects another shortlisted candidate. |
| `test` | After policy locks, read 32 held-out test documents; save A/B tables, confidence intervals, and figures under `results/main/`. |
| `all` | Smoke → profile → search → diagnose → test, sharing one loaded model. |

The default is 8 train, 16 validation, 32 test articles, 1,024 tokens per window,
256 prefix tokens and 768 scored targets. Selection is deterministic with seed
42 and the pinned WikiText revision, using the **local 7B tokenizer**. Test
windows are first materialized after the final policy inputs are locked. The
local checkpoint's Hub revision is not claimed to be verified; hashes identify
the actual model/tokenizer files instead.

As in the successful server pilot, the default uses math SDPA, stable numerical
settings and an FP32 output projection with FP16 decoder/KV. The additional FP32
head copy is about 2.03 GiB for this model. Actual fit and smoke tolerance on the
4090 must be checked by running `--stage smoke`; no 7B GPU experiment was run
while preparing the script. Low-bit serial/chunk differences remain diagnostics,
not a hard gate: inspect `smoke.json` before interpreting small effects.

Repeat the same command to resume. Completed compatible layer shards and
document scores are reused. Profiles interrupted midway through a layer are
remeasured with a new session baseline by the shared profiler. Use
`--max-gpu-minutes 30` for a resumable time budget (exit code 75 means paused).
After changing code, model files, GPU/software, chunk size or precision, use a
new `--output-dir`; incompatible resumes are rejected. For example, an OOM
fallback with chunk 64 must use that setting throughout the new run:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b.py --stage smoke \
  --chunk-tokens 64 --output-dir results/qwen7b_chunk64
```

The validation swap report is exploratory, since those same validation documents
helped choose candidates. A/B test results are the held-out comparison. The
reported profiling/search costs are allocation costs; QDQ does not establish
packed low-bit inference speed or memory savings.

### Add optional C, Run 09 and Run 10 to the completed 7B run

`scripts/run_qwen7b_followups.py` reads the completed `results/qwen7b_fresh/`
run and writes to **`results/qwen7b_followups/`**. It does not rewrite the original
policies, profiles, smoke report or A/B results. The original scoring code and
runner files are deliberately unchanged, preserving their frozen fingerprints.
The new runner verifies model hashes and requires the same GPU/software,
chunk size, math SDPA and output-head precision as the completed base run.

Prepare the policy locks and the train-only LLM prompt without loading a GPU
model or reading the fresh articles:

```sh
python scripts/run_qwen7b_followups.py --stage prepare
```

Run 09 and Run 10 need no LLM response and can run immediately:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b_followups.py --stage ablations
```

- **Run 09:** compare independent, sensitivity-selected, interaction-selected,
  and the formula's rank-1 allocation on 32 articles from WikiText-2 train that
  were not used for the 7B profiles. Select windows deterministically with seed
  20261202, excluding entire profiling articles.
- **Run 10:** choose the lowest-validation-NLL alternative among the four
  interaction candidates, excluding independent. Compare it with rank 1 and
  independent on the **same** 32 articles as Run 09.
- The two policy sets are locked together **before** any fresh score is read.
  This differs from the original 1.5B Run 10's post-hoc choice after Run 09;
  the same fixed-policy contrasts are still reported. Both remain follow-ups
  motivated by the original A/B results, not independent repetitions.
- Equal policies are scored once. In the current 7B run, formula rank 1 is also
  the validated interaction winner and the winner without independent. Some
  contrasts will therefore be **exactly zero with `same_policy: true`**. This
  is not evidence that W and KV are independent. Do not force different maps
  simply to obtain a nonzero comparison.

For **experiment C**, open `results/qwen7b_followups/c_prompt.txt` and send only
that text to a separate fresh LLM conversation. Do not include validation/test
scores or the previous discussion of winners. Record the actual proposing
model/version/settings, and save its raw JSON response to a file, for example
`results/qwen7b_followups/llm_response.json`. The script does not fabricate a
response or make a paid API call. The response must propose four distinct,
non-incumbent W/KV swaps under the original 14/14 budget.

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b_followups.py \
  --stage c-validate \
  --llm-response results/qwen7b_followups/llm_response.json \
  --llm-model 'ACTUAL_MODEL_VERSION_AND_SETTINGS'

bash scripts/run_gpu0.sh python -u scripts/run_qwen7b_followups.py --stage c-test
```

C compares the formula shortlist and LLM shortlist, including independent in
both validation pools. It reuses exact matching A/B validation/test scores and
measures only missing policies. The selected maps are locked before C's test
stage. Since the original 32 test articles have already been evaluated, the C
report explicitly labels this a **post-hoc evaluation on the original test**.
One response plus at most one constraint-only repair is allowed. For an invalid
first response, obtain a repair without revealing any performance results and
rerun with `--attempt 2`. A valid response cannot be replaced after evaluation.
On resume, a locked response can be used without repeating the response flags.

Once the response exists, all remaining stages can also run in one process:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_qwen7b_followups.py --stage all \
  --llm-response results/qwen7b_followups/llm_response.json \
  --llm-model 'ACTUAL_MODEL_VERSION_AND_SETTINGS'
```

Reports under `run09/`, `run10/` and `experiment_c/` contain `summary.csv`,
`contrasts.csv`, `document_scores.csv`, `results.json`, `comparison.png` and a
completion record. Formula/LLM proposal overlap and equal-policy contrasts are
explicit. Repeating a command resumes its per-document checkpoints. Shared
Run 09/10 scores and inherited A/B scores must not be double-counted as new GPU
work. `--max-gpu-minutes` pauses with exit code 75, as in the base runner.
Change `--base-dir` only to another completed compatible 7B run; use a new
`--output-dir` if follow-up code or sampling settings change.

CPU regression tests cover interrupted/resumed scoring, immutable base results,
fresh-article exclusion, single-repair validation, identical-candidate reuse,
and mismatched runtime/checkpoint rejection. No GPU experiment is run by tests.

### Diagnose interaction candidate swaps on the server

The server runner uses the local `/data/LLMs/Qwen2.5-1.5B` model and reconstructs
only archived train or validation windows from the pinned WikiText revision.
It requires the Transformers stack in `requirements-server.txt`, existing CUDA
PyTorch, and `pyarrow` for reading the dataset. The first dataset download needs
network access. Run the shared smoke checks first (no experiment document scoring):

```sh
bash scripts/run_gpu0.sh python -u scripts/run_interaction_diagnostic.py --documents 2 --smoke-only
```

On success, run the two-document validation pilot with the same configuration:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_interaction_diagnostic.py --documents 2
```

The four conditions are independent, W swap only, KV swap only, and both swaps
for interaction candidate rank 1. All keep the original 14/14 bit budgets.
`results.json` includes the two reference policies' drift from archived validation
scores. Inspect that drift and `smoke.json` before interpreting a new runtime's
results. A two-document run checks execution and replay; it is not a final result.

The default `--sdpa-backend math --numerics stable --logits-precision fp32`
uses math SDPA and disables TF32 and reduced-precision FP16 matrix-multiply
reductions. The decoder, tied input embeddings and KV remain FP16. The output
projection itself now runs in FP32, using a cached FP32 copy of the existing
FP16 head weights (about 890 MiB extra for Qwen2.5-1.5B). Casting already rounded
FP16 logits to FP32 only for cross-entropy cannot recover their precision.
This is an explicit server scoring variant, not an unchanged all-FP16 model:
the same output-head precision applies to the smoke checks and every policy.
The archived Colab scorer and notebooks remain unchanged.

The shared acceptance threshold remains 0.005; the selected scoring path must
still pass it. The smoke report additionally records uncached-versus-native-cache
error with the original FP16 head as a diagnostic control. This control does not
override any failed check. Per-token NLL differences for the selected scoring
path are saved even if its tolerance check fails. The changes do not guarantee
every discrepancy disappears; the real Qwen model needs a GPU smoke run to
establish this. Failed checks save `smoke.json` with `status: failed` and stop.
Passing smoke checks permit scoring but do not establish agreement with the
original Colab runtime: inspect `archived_replay_drift` in `results.json` as well.
Use `--logits-precision fp16` for a separate native-head comparison; add
`--sdpa-backend auto --numerics legacy` to also restore the previous automatic
backend and inherited precision flags. Do not pool scores from different output
precisions or backend settings. `--smoke-only` uses the same frozen run
configuration as a full run; removing that flag continues into document scoring
after repeating the smoke checks.

To measure all original profiling and validation documents after that check:

```sh
bash scripts/run_gpu0.sh python -u scripts/run_interaction_diagnostic.py --split train --documents 8
bash scripts/run_gpu0.sh python -u scripts/run_interaction_diagnostic.py --split validation --documents 16
```

Use `--candidate-rank 4` for the best validated interaction alternative, and
`--chunk-tokens` for an explicitly separate chunk-size check. Default output
directories separate split, document count, rank, chunk size, SDPA backend,
numerical mode and output projection precision under
`results/interaction_diagnostic/`. Resume by repeating the exact same command;
completed document scores are saved atomically. Model hashes, code, token windows,
GPU and environment are locked, and mismatched resumes are rejected. Use a new
`--output-dir` after changing model files, environment or source code.
New directories end in `_sdpa_math_numerics_stable_logits_fp32_v3` by default; all older
directories are preserved. Numerical backend flags are recorded in the
run configuration, and runs with different settings cannot share checkpoints.

The reported swap interaction is joint minus W swap minus KV swap plus independent;
it differs from experiment A's FP16-based contrast and includes multiple changed
layers. These experiments can narrow the cause of surrogate prediction errors,
but do not uniquely isolate every cross-layer interaction. Reconstructed tokens
are saved for this run, but are not independently checked against the original
tokenized manifest. Local model files are hashed for resume integrity; those
hashes are not compared to the expected Hub revision. The shared low-bit chunk
smoke tolerance remains diagnostic rather than a hard gate.

### Run on server GPU 0

In the activated server environment with CUDA PyTorch already installed, install
the shared notebooks' compatible Transformers stack:

```sh
python -m pip install -r requirements-server.txt
python -m pip check
```

Keep these three packages pinned together; upgrading `huggingface-hub` alone to
1.x or later is incompatible with this Transformers release. This requirements
file fixes the Transformers stack only; it does not install PyTorch or all
optional notebook and plotting dependencies.

Launch GPU commands through `scripts/run_gpu0.sh` to restrict CUDA to the GPU
listed at index 0 by `nvidia-smi`. The launcher resolves its UUID before starting
Python, overrides inherited CUDA visibility settings, and exposes it as `cuda:0`.
For example, check the selected device with:

```sh
bash scripts/run_gpu0.sh python -c 'import torch; print("Visible GPUs:", torch.cuda.device_count()); print("GPU:", torch.cuda.get_device_name(0))'
```

Use the same prefix before an experiment command or a Jupyter server command.
Start a new process through the launcher; it cannot change an already running
notebook kernel. `python scripts/verify_final_results.py` audits archived CSVs
using only the CPU and does not need the launcher.

### Shared code and checks

Shared code lives in [`src`](src). Regenerate every notebook after editing the shared code so teammates use identical embedded sources. The pipeline detects profiles from incompatible code or data manifests.

```sh
python build_notebooks.py
python -m unittest discover -s tests -v
```

The workflow tests use synthetic scores to exercise checkpointing, merging, validation, and final reporting. The Qwen2 cache integration test also runs when PyTorch and Transformers 4.57.1 are installed.
