# Llama 3.2 1B result audit

The report's source files are collected in [`assets/llama32-1b/`](assets/llama32-1b/). `files.json` lists each archived file's original run path, size, and SHA-256 checksum, along with checksums for the source files used by the run. The archive preserves the measured files byte-for-byte and keeps them separate from the Qwen result archive.

From the repository root, activate the Python 3.10 `llama` or `ouro` environment and run:

```sh
conda activate llama  # Or: conda activate ouro
python scripts/verify_llama_results.py --check-source
python -m unittest discover -s tests -v
python scripts/verify_final_results.py
```

The Llama verifier checks all 39 archived files against `files.json` and recomputes provenance, layer effects, the independent policy, four-candidate rankings, validation winners, document-level test means, perplexities, and paired bootstrap intervals. `--check-source` additionally requires the current measured source files to match the archived run. The verifier uses only the Python standard library and does not require a GPU, model download, or Hugging Face login. The existing Qwen verifier confirms that the archived Qwen experiment still reproduces its own results.

The formal Llama run completed on 2026-12-07 using the base checkpoint at revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`, dataset revision `b08601e04326c79dfdd32d625aee71d232d685c3`, Transformers 4.57.1, PyTorch 2.6.0+cu124, and one RTX 3080 selected with `CUDA_VISIBLE_DEVICES=0`. Its protocol, environment, manifests, test locks, raw scores, candidate rankings, theoretical memory estimates, stage timings, smoke record, and regression logs are included in the archive.

The run explicitly set `prepare_optional_c` to false. No Experiment C LLM proposal or score is included. Run 10 was not part of the work. The archived Run 09 selection code was unavailable; the report documents the reconstructed article-selection rule and does not claim exact reproduction of the original panel.

The archived `verification/unit-workflow.log` preserves the original 15-test run. The current suite has 18 tests after adding three checks for the committed archive, checksum corruption, and changed raw loss with an updated checksum. The recorded log is not rewritten to describe tests that were added later.
