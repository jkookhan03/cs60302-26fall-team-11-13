<!-- Suggested title: Add Llama 3.2 1B W/KV experiments and audited results -->

## Summary

Extend the W/KV mixed-precision quantization workflow from Qwen2.5-1.5B to the base Llama 3.2 1B model. Preserve the Qwen workflow and results, add a resumable single-GPU Linux CLI, and include the completed Llama A/B and Run 09 score archive with a standalone verifier.

Based on `docs/final-experiment-results` at `b62578c635c5f6a7d0d9bd9cef9731f72459e261`.

## Results

Lower NLL is better. All NLL values are nats/token.

| Allocation | Main test NLL | Fresh Run 09 NLL | Nominal profiling conditions |
|---|---:|---:|---:|
| Independent | 2.486665 | 2.429977 | 33 |
| Sensitivity-selected | **2.472010** | **2.415766** | 33 |
| Interaction-aware | 2.477810 | 2.421045 | 49 |

The interaction-aware allocation improved on independent in the main test (0.008855 nats/token; 95% CI 0.002296 to 0.015159). Sensitivity-selected had a lower point estimate than interaction-aware, but the paired interval includes zero (-0.013499 to 0.001163 nats/token for sensitivity minus interaction-aware). The larger interaction-aware profiling design therefore showed no established advantage over the sensitivity-only search in this run. Experiment A's W×KV interaction was positive (0.013046; 95% CI 0.007015 to 0.019334).

Run 09 used 32 fresh articles and measured four distinct policies. Sensitivity minus independent was -0.014210 nats/token (95% CI -0.021418 to -0.006703); formula-only minus validated interaction-aware was 0.002532 (95% CI -0.002617 to 0.008230).

## Implementation

- Generalize layer policies, profiling, manifests, and provenance to model configuration; retain Qwen defaults.
- Keep W group size 128 and use the Llama head dimension (64) for per-token, per-head KV QDQ.
- Add the single-GPU Linux CLI, resumable stages, isolated pilot outputs, and Run 09 fresh-article evaluation.
- Preserve the Colab workflow and regenerate its seven notebooks from shared source.
- Archive model/environment metadata, protocol and manifests, profile and document scores, selection locks, plots, and checksums under `docs/assets/llama32-1b/`.

## Validation

- 18 unit and synthetic workflow tests pass, including Qwen regression coverage and Llama cache/policy/workflow/archive checks.
- Actual Llama GPU smoke and isolated pilot pass on one RTX 3080 using Transformers 4.57.1.
- Existing Qwen archived result verification passes.
- The Llama result verifier checks all 39 archived files and independently recalculates layer effects, candidate rankings, policy choices, NLL, perplexity, and paired intervals; `--check-source` confirms the current measured source.

Reproduce the checks from the repository root in the environment described in the server guide:

```sh
python scripts/verify_llama_results.py --check-source
python -m unittest discover -s tests -v
python scripts/verify_final_results.py
```

## Scope and limitations

Experiment C was excluded by the run configuration and produced no LLM proposals or scores. Run 10 is unchanged. The original Run 09 sampler implementation was absent; the fresh Llama panel uses the archived seed and documented SHA256 selection rule with Qwen, prior fresh-panel, and Llama A/B article exclusions, so exact old-panel reproduction is not claimed. Quantization is simulated with FP16 tensors; theoretical packed-memory figures are not deployment memory measurements. The main-panel difference between sensitivity-selected and interaction-aware policies is statistically unresolved.

See [`docs/llama32-1b-results.md`](docs/llama32-1b-results.md) for the report, [`docs/llama32-1b-results-audit.md`](docs/llama32-1b-results-audit.md) for reproducibility, and [`docs/linux-server.md`](docs/linux-server.md) for execution commands.
