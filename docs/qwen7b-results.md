# Qwen2.5-7B replication and follow-up results

This contribution adds server runners and the completed Qwen2.5-7B experiments
from `owokwan`. The model was reprofiled and its allocations were selected from
its own train/validation scores. The 1.5B allocations were not transferred.

**Completed:** profiling, A/B, rank-1 swap diagnosis, Run 09 and Run 10.
**Prepared but not executed:** optional experiment C. There is no recorded LLM
response or C score; `c_prompt.txt` is only the train-derived proposal prompt.

## Protocol and reproducibility

- Model: local Qwen2.5-7B, 28 layers, hidden size 3,584, 28 query and 4 KV heads.
- Data: pinned WikiText-2 raw; 8 train / 16 validation / 32 original test articles,
  1,024-token windows and 768 scored targets per document.
- W and KV each receive fourteen 4-bit and fourteen 8-bit layers. The shared
  symmetric group-128 QDQ and one-round candidate search are retained.
- Runtime: RTX 4090, PyTorch 2.4.0+cu124, Transformers 4.57.1; math SDPA and
  stable reduction settings. Decoder/KV are FP16; output projection is FP32.
- The FP32 output head is an explicit difference from the archived 1.5B Colab
  scorer. Do not describe the two runs as differing only in model size.
- Local checkpoint and tokenizer hashes are recorded. The original Hub revision
  of the local checkpoint was not independently verified.

The [archive](assets/qwen7b-results/) preserves the original score tables, token
windows, policy locks, numerical settings, smoke reports and completion records.
Absolute paths in those records describe the original execution, not checkout
instructions. Archived files are evidence; run new experiments in `results/`.
Do not resume into the archive or change its configuration hashes.

Recompute the results and confidence intervals without a GPU or network:

```sh
python scripts/verify_qwen7b_results.py
```

The [README](../README.md#repeat-ab-with-fresh-qwen25-7b-allocations-on-server-gpu-0)
documents fresh runs, resumable stages, GPU 0 selection and optional C input.

## A: excess joint quantization loss

| Condition | Original test NLL |
| --- | ---: |
| FP16 decoder/KV baseline | 1.948606 |
| W only | 2.002632 |
| KV only | 2.536345 |
| W + KV (independent allocation) | 2.648031 |

`I = L(W,KV) - L(W) - L(KV) + L(FP16)` is **+0.057661 nats/token**, with
paired-document bootstrap 95% CI **[-0.023589, +0.133261]**. The positive point
estimate is not conclusive evidence of excess joint loss. The interval includes
zero; this also does not demonstrate independence.

![Experiment A](assets/qwen7b-results/qwen7b_fresh/results/main/a6034245d4f8b7aa/experiment_A.png)

## B: allocation selection and held-out evaluation

| Allocation | Validation NLL | Original test NLL | Test NLL minus independent |
| --- | ---: | ---: | ---: |
| Independent | 2.643927 | 2.648031 | 0 |
| Sensitivity search | 2.610563 | 2.655998 | +0.007967 |
| Interaction-aware search | 2.598192 | 2.669008 | +0.020977 |

The sensitivity method selected shortlist rank 3; interaction-aware selected
rank 1. Both maps differ from independent. The interaction-minus-independent
test interval is **[-0.028349, +0.076692]**; the sensitivity-minus-independent
interval is **[-0.015575, +0.032227]**. These results do not establish a test
improvement for either search, or prove the independent map is superior or
equivalent. The selected interaction map's perplexity point estimate is 2.12%
higher than independent on this test panel.

![Experiment B](assets/qwen7b-results/qwen7b_fresh/results/main/a6034245d4f8b7aa/experiment_B.png)

## Rank-1 swap diagnosis on validation

The W-only swap changes validation NLL by -0.049195, the KV-only swap by
+0.011661, and both swaps by -0.045735 relative to independent. Their additional
swap interaction is **-0.008202**, CI **[-0.055590, +0.056753]**.

The joint improvement is sensitive to one validation article: its difference
is -0.702252, whereas the remaining fifteen articles average -0.001967. This is
a descriptive sensitivity check, not a justification to remove that article.
The same validation documents helped choose this candidate, so this diagnostic
is exploratory and does not provide an independent test of the selection rule.

## Run 09 and Run 10: 32 unused profiling-split articles

The additional sample contains 32 articles from the official WikiText train
split, excluding all 7B profiling articles, selected with seed 20261202. Both
policy sets were locked before these scores were read. Run 09 and Run 10 share
the same sample and cached scores; they are not independent replications.

| Allocation | Fresh-sample NLL |
| --- | ---: |
| Independent | 2.496002 |
| Sensitivity-selected | 2.487598 |
| Formula rank 1 | 2.506296 |
| Interaction-selected | 2.506296 |
| Best interaction candidate excluding independent | 2.506296 |

For this 7B run, formula rank 1, the validation-selected interaction map and the
winner without independent are **the same allocation**. Consequently the Run
09 formula-versus-validated contrast and Run 10 reranking contrast are exactly
zero. That identity cannot be interpreted as absence of W/KV interaction.

- Sensitivity minus independent: **-0.008404**, CI **[-0.030014, +0.013052]**.
- Candidates-only minus independent: **+0.010294**, CI **[-0.024897, +0.045746]**.

Independent has lower mean NLL than the interaction candidate on this sample,
but the interval includes zero. The original full interaction method actually
selected the candidate, not independent. Thus the inherited contrast name
`independent_fallback` is a fixed-policy comparison here, not an observed causal
benefit from a fallback decision. The 1.5B Run 10 was planned after its Run 09;
these 7B follow-up policy sets were instead locked together in advance.

![Run 10](assets/qwen7b-results/qwen7b_followups/run10/comparison.png)

## Costs, numerical checks and scope

The original run contains 728 exported profile rows (722 actual evaluations,
including session baselines/probes), 144 candidate-validation scores, another
32 swap-diagnostic validation scores, and 192 original test scores. The fresh
follow-ups require **96 unique document scores total**, not 96 plus 64: Run 10
reuses a subset of Run 09.

Nominal independent-method allocation cost is 57 profile conditions times
8 documents = 456 evaluations. Standalone interaction-aware selection uses
85 times 8 plus 5 times 16 = 760. The 40% reduction is an evaluation-count
comparison excluding probes, repeated session baselines, smoke, diagnostics and
final tests. It is not a measured end-to-end time or inference-speed reduction.

The selected FP16-decoder / FP32-head path passed the short smoke gates:
uncached-versus-cached MAE 0.003664 and serial-versus-chunk MAE 0.001804, both
below 0.005. Same-chunk repeat and weight-restoration errors were zero.
**Low-bit serial/chunk sensitivity remains unresolved:** the diagnostic MAE
was 0.556621 for W4/KV4 and 0.084001 for a mixed map. These are recorded rather
than rejected by the existing shared smoke protocol. Experimental comparisons
use chunk size 128 throughout; a passing smoke status does not resolve this
limitation. QDQ tensors remain floating point, so no packed low-bit memory or
inference-speed benefit is demonstrated.

The results support reporting that this interaction-aware local search did not
establish an improvement over independent allocation in the tested settings.
They do not establish that quantization interactions are absent or that a
separable surrogate is universally optimal.
