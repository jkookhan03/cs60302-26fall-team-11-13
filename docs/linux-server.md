# Linux GPU server guide

The server CLI runs the Llama 3.2 1B experiments from one Linux process without Colab or Google Drive. It keeps resumable scores and checkpoints in `results/llama32-1b/full`; pilot artifacts go to the separate `results/llama32-1b/pilot` directory. Full profiling does not start unless you run `profile` or `all`.

## Environment and model access

The available `llama` and `ouro` environments use Python 3.10 and PyTorch 2.6.0 built with CUDA 12.4. Keep those environments unchanged. Transformers 4.57.1 is the reference version. Install it into a temporary overlay so it takes precedence without changing conda:

```sh
conda activate llama   # Or: conda activate ouro
python --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -m pip install --no-deps --target /tmp/wkv-transformers-4.57.1 'transformers==4.57.1'
export PYTHONPATH="/tmp/wkv-transformers-4.57.1${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import transformers; print(transformers.__version__)'
```

Alternatively, use a cloned conda environment and install the versions used by the existing notebooks there: `transformers==4.57.1`, `huggingface-hub==0.36.0`, `tokenizers==0.22.1`, `pyarrow==22.0.0`, and `matplotlib`. Do not upgrade packages in `llama`, `ouro`, or the system Python. If you intentionally use a different Transformers version, pass `--allow-transformers-version`; the actual version is saved in `environment.json`.

Select one GPU explicitly; the process uses only CUDA device 0 in this visible set:

```sh
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
```

You may set `CUDA_VISIBLE_DEVICES=1` to select the other 3080. The CLI checks CUDA before scoring and records the selected GPU. Run GPU stages in a terminal process that can access the NVIDIA driver. A restricted agent or container process may report CUDA unavailable even when the host terminal can see the cards; verify in the same terminal where you will launch the CLI.

The target is the base model `meta-llama/Llama-3.2-1B`, pinned to the cached Hugging Face commit `4e20de362430cd3b72f300e6b0f18e50e7166e08`. Its verified configuration is 16 layers, hidden size 2048, 32 attention heads, 8 KV heads, head dimension 64, intermediate size 8192, vocabulary 128256, and tied embeddings. The model is gated: authenticate interactively with `hf auth login` or use an existing Hugging Face login. Never put a token in a command, source file, or log.

Preflight and prepare the full-run manifest before scoring:

```sh
python -m src.server_cli preflight --model llama32-1b
python -m src.server_cli prepare --model llama32-1b
```

`prepare` checks the model configuration, tokenizer, and pinned WikiText-2 data while writing the model, environment, protocol, and tokenized manifest records. A local cached model snapshot is also supported:

```sh
python -m src.server_cli prepare --model llama32-1b \
  --model-path /path/to/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --local-files-only
```

`--local-files-only` applies to model and tokenizer loading. WikiText-2 is fetched from its pinned public dataset revision if it is not already cached. The default run uses 8 profiling, 16 validation, and 32 test documents, sequence length 1024, prefix 256, 768 scored tokens, chunk size 128, FP16, SDPA, batch size 1, and paired bootstrap with 5000 resamples and seed 42.

## Pilot and full run

Run a GPU smoke check, then a small isolated pilot over layers 0 and 1. The pilot uses two documents per split and never contributes scores to the formal run:

```sh
python -m src.server_cli smoke --model llama32-1b
python -m src.server_cli pilot --model llama32-1b
```

After the pilot succeeds, run the full workflow in stages. Profiling covers all 16 layers sequentially on the selected GPU; completed layer scores are checkpointed and reused when you resume with the same command and settings:

```sh
python -m src.server_cli profile --model llama32-1b
python -m src.server_cli merge --model llama32-1b
python -m src.server_cli validate --model llama32-1b
python -m src.server_cli test --model llama32-1b
python -m src.server_cli run09 --model llama32-1b
```

To pause after validation for optional Experiment C, set that decision when you start validation:

```sh
python -m src.server_cli validate --model llama32-1b --prepare-c
```

Then provide the actual external model response as a file, or explicitly record that C is skipped. The program does not invent proposals:

```sh
python -m src.server_cli optional-c --model llama32-1b \
  --response-file /path/to/llm-response.json --llm-model 'provider/model-name'
# Or, when choosing not to run C:
python -m src.server_cli optional-c --model llama32-1b --skip-c
python -m src.server_cli test --model llama32-1b
python -m src.server_cli run09 --model llama32-1b
```

The full stage can also be started with `all`. Experiment C is optional and is excluded by default. Use `--prepare-c` only when you intend to collect an external response or explicitly record a skip; that setting pauses before test evaluation:

```sh
python -m src.server_cli all --model llama32-1b --prepare-c
# After optional-c is completed or skipped:
python -m src.server_cli all --model llama32-1b --prepare-c
```

For a bounded wall-clock session, add `--max-minutes 60` to a stage. It pauses at a checkpoint; resume by issuing the same stage with the same model, revision, output directory, and chunk size. Logs are written under the selected output's `logs/` directory. Use `--chunk-tokens 64` only when needed, and keep it fixed across all stages. Changing source code or protocol settings changes the fingerprint; use a fresh output directory for a new protocol rather than mixing checkpoints.

The allocation methods retain the original sensitivity and interaction formulas, the one-swap search, and the four-candidate shortlist per surrogate. Llama has 8 INT4 and 8 INT8 layers per axis. Its profiling uses 33 unique conditions for the independent allocation and 49 for the interaction-aware allocation. The joint one-swap neighborhood contains 4224 non-incumbent policies. Each search method validates the independent policy plus four candidates; the two methods share duplicate policies, for at most nine distinct validation policies total. Reports separate nominal conditions and theoretical candidate counts from actual document evaluations and GPU runtime.

The completed A/B run used `--prepare-c` unset, so C was not run. Run 09 selects 32 new WikiText-2 training articles after excluding archived Qwen article IDs, the Llama profiling/validation/test IDs, and archived fresh-panel IDs. Its seed is `20261202`; the article/offset selection follows the existing SHA256 rule. The original Run 09 selection implementation is absent from the archive, so exact reproduction of its old selection cannot be claimed. Run 09 reports the newly measured Llama scores and aliases duplicate policies. See the [Llama results](llama32-1b-results.md) for measured results and interpretation.

## Outputs and verification

Full results and run records are stored under `results/llama32-1b/full`; pilot files remain under `results/llama32-1b/pilot`. The output includes model revision/configuration, environment and protocol, manifest, raw profiles and scores, candidate rankings, selected policies, reports, memory estimates, cost counts, timing, and logs. The reported memory budget is theoretical packed storage. This QDQ experiment still stores and computes with FP16 tensors; it does not measure packed-kernel memory use or deployment throughput.

The final-source GPU smoke check and pilot passed on GPU 0 (RTX 3080) with Transformers 4.57.1. Smoke covered all 16 layers under all-4 and mixed policies, cache paths, FP16 comparison/restoration, replay, and causality. Its short diagnostic used a 24-token window, prefix 8, and chunk 7: low-bit serial/chunk NLL MAE was 0.344094 for W4/KV4 and 0.085213 for the mixed policy. These observed differences are recorded without changing tolerance; formal experiment comparisons use the fixed chunk size 128. The pilot profiled layers 0 and 1 and evaluated two documents per split at length 1024, prefix 256, and chunk 128. The standard CPU/unit workflow suite (18 tests) and archived Qwen result verifier also passed.

The full A/B profiling, validation, and test stages, followed by the fresh-article Run 09 evaluation, have now completed on GPU 0. Experiment C was not prepared or run. The raw scores and independent audit are in the [Llama results archive](assets/llama32-1b/) and [results report](llama32-1b-results.md); the archived Qwen result verifier still reproduces the prior Qwen results.

Run the CPU unit and workflow checks, then verify the archived Qwen results are still reproducible:

```sh
python -m unittest discover -s tests -v
python scripts/verify_final_results.py
```

To audit the checked-in Llama measurements and require the current source files to match the recorded run, also run:

```sh
python scripts/verify_llama_results.py --check-source
```

The tiny-model tests validate cache and quantization paths on CPU. Actual Llama GPU smoke, pilot, A/B, and Run 09 checks have passed. The archive verifier recalculates the formal result summaries from the saved raw scores. Do not treat pilot or smoke scores as experiment results. Do not run Run 10 as part of this study.

## Changed files and reasons

- `src/model_config.py` centralizes the pinned Qwen and Llama identities, geometry, and separate W/KV group sizes.
- `src/allocation.py`, `src/layer_profile.py`, and `src/pipeline.py` derive policies, profiling ranges, bit budgets, candidate search, and nominal costs from the configured layer count while retaining the Qwen defaults.
- `src/qwen_eval.py` supports Qwen and Llama decoder scoring, uses group size 128 for weights and the model head dimension for KV cache QDQ, and records the loaded model geometry.
- `src/records.py` and `src/windows.py` build model-specific tokenizer manifests, enforce model/revision provenance, and support cached gated models.
- `src/server_cli.py` provides the Linux stages, logging, checkpoint resume, environment capture, GPU checks, pilot, and output generation.
- `src/followup.py` reconstructs Run 09 on fresh Llama articles and records the archived selection limitation.
- `build_notebooks.py` and all seven generated notebooks keep the existing Colab workflow synchronized with shared source changes.
- `tests/test_llama_scoring.py` checks tiny Llama quantization, cache updates, FP16 restoration, causality, and scoring. `tests/test_llama_workflow.py` checks 16-layer allocation and the server workflow with synthetic scores, including Run 09.
- `README.md` links to this guide; `docs/linux-server.md` documents setup, commands, outputs, and validation.

- `scripts/verify_llama_results.py` independently recalculates the published Llama results using only the Python standard library. `tests/test_llama_archive.py` checks successful verification and rejects damaged or numerically inconsistent exports.
- `docs/assets/llama32-1b/` preserves 39 measured files and a SHA-256 inventory; `docs/llama32-1b-results.md` and `docs/llama32-1b-results-audit.md` explain the findings and reproducibility.
- `PR_BODY.md` contains the copy-ready pull request description.
