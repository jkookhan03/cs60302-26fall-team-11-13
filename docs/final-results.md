# Final experiment results

All planned core experiments (A and B) and the optional LLM follow-up (C) completed. The clearest result is that the interaction-aware search retained the independent allocation. That allocation had lower test NLL than the sensitivity-selected swap under the same bit budgets.

## Setup

- We evaluated Qwen2.5-1.5B on WikiText-2 (`wikitext-2-raw-v1`). The fixed splits supply 8 training documents for layer profiling, 16 validation documents for candidate selection, and 32 test documents for final scoring.
- Each test document contributes one 1,024-token window with a 256-token prefix and 768 scored targets, totaling 24,576 targets per reported condition. Lower next-token negative log-likelihood (NLL) is better. NLL is reported in nats/token.
- The scorer uses FP16 quantize-dequantize simulation. Mixed allocations in B and C each use 14 four-bit layers and 14 eight-bit layers for weights (W), with the same separate counts for the key/value cache (KV).
- B checks four local alternatives per search method plus the shared independent allocation. C compares four formula alternatives with four LLM proposals, includes the same independent incumbent on both sides, and selects by validation NLL.
- Test contrasts use paired document-level percentile bootstrap intervals (5,000 resamples, seed 42) for the selected allocations.

## A. Joint quantization had a small positive interaction estimate

| Condition | Test NLL | Difference from FP16 |
| --- | ---: | ---: |
| FP16 | 2.275312 | 0.000000 |
| W only | 2.351971 | +0.076659 |
| KV only | 2.393945 | +0.118633 |
| W + KV | 2.478989 | +0.203677 |

The W-only and KV-only conditions use the corresponding part of the joint allocation and leave the other component at FP16. Summing the individual increases gives an expected joint NLL of **2.470604**. The observed joint NLL was **2.478989**. The interaction contrast, `NLL(W+KV) − NLL(W) − NLL(KV) + NLL(FP16)`, was **+0.008385**, with a 95% interval of **[−0.001126, +0.017874]**. The estimated excess is positive and its direction remains uncertain because the interval spans zero. [Experiment A figure](assets/final-results/experiment_A.png)

## B. Interaction-aware search retained the independent allocation

| Allocation | Validation NLL | Test NLL |
| --- | ---: | ---: |
| Independent | 2.397126 | 2.478989 |
| Sensitivity-selected | 2.392624 | 2.488873 |
| Interaction-aware | 2.397126 | 2.478989 |

The sensitivity search promoted weight layer 8 from 4 to 8 bits and demoted weight layer 25 from 8 to 4 bits (zero-based indices). It kept the KV allocation and both bit budgets fixed. The swap reduced validation NLL by **0.004502** and increased test NLL by **0.009884**. The ranking reversed between the two splits in this run.

The test contrast `NLL(sensitivity) − NLL(interaction)` was **+0.009884**, with a 95% interval of **[+0.004634, +0.015717]**. The independent and interaction-aware methods selected the same map, so their test difference is exactly zero. This result concerns the tested allocations in the search neighborhood. [Experiment B figure](assets/final-results/experiment_B.png)

## C. The LLM and formula nominated the same four alternatives

GPT-6.2 Sol (Work, Medium) generated four proposals in one response using the training-profile summary. The four proposals matched the formula shortlist in the same order. Both selection procedures retained the independent allocation after including it as the common incumbent. Both final test NLLs were **2.478989**, and `NLL(formula) − NLL(LLM)` was exactly **0** with a **[0, 0]** interval because the allocations were identical. [Full prompt and response](experiment-c-transcript.md)

C reused all **80** validation scores needed for the incumbent and the four alternatives and added **zero** test scores. The full validation and test score tables are byte-identical across the two runs. This was a follow-up on the same 32 test documents after the original A+B run. The 4/4 overlap describes this one response and one candidate set. [Experiment C figure](assets/final-results/experiment_C.png)

## Run records and verification

- The original A+B notebook log records a completed Tesla T4 run with five unique allocations × 32 test documents = **160** scored windows. The reported scorer time was **71.8 seconds**. The A+B+C export includes eight condition labels mapped to those same five unique allocations.
- Recalculation from the archived document scores reproduced the reported validation and test NLLs, selection decisions, and all paired 95% intervals for both runs. The four runner profile exports also reproduced the layer effects and proposal lists. [Audit guide and evidence](final-results-audit.md)
- Recorded runtime and peak allocation describe this simulated evaluation. Scope is one model, one corpus, one bit budget, and one local search setting. Deployment measurements would require packed kernels and a separate memory and throughput benchmark.

The run exports contain the full precision maps, scores, and runtime metadata. [Condition scores](assets/final-results/summary.csv) · [Paired contrasts](assets/final-results/contrasts.csv) · [Full result JSON](assets/final-results/results.json)
