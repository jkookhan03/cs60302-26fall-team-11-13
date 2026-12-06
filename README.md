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

## Develop and test

The [Gemma 4 extension](docs/gemma-experiments.md) runs E2B and E4B on one GPU
with model-specific weight layers and shared KV-cache producers. See the
[BOS-inclusive Gemma results](docs/gemma-bos-results.md) for measured fit, accuracy,
paired intervals, and limitations. The [earlier no-BOS comparison](docs/gemma-results.md)
is retained separately. Its isolated GPU environment is pinned in
[`requirements-gemma.txt`](requirements-gemma.txt).

Shared code lives in [`src`](src). Regenerate every notebook after editing the shared code so teammates use identical embedded sources. The pipeline detects profiles from incompatible code or data manifests.

```sh
python build_notebooks.py
python -m unittest discover -s tests -v
```

The workflow tests use synthetic scores to exercise checkpointing, merging, validation, and final reporting. Qwen2 integration supports the original Transformers 4.57.1 runtime and the Gemma environment. Gemma integration tests use Transformers 5.26.0; GPU dependencies are optional for the remaining tests.
