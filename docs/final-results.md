# Final experiment results

The strongest result came from run 09. Under the same W and KV bit budgets, the allocation selected after validation had lower NLL than the interaction formula’s first choice on **30 of 32 previously unused articles**. The formula-only allocation had **2.42% higher perplexity**. Validation selected the original independent allocation.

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

## Run 09. Validation screened out the formula’s first choice

The follow-up evaluates the ablation proposed at the midterm. The three distinct allocations were fixed before scoring: the independent allocation retained by interaction-aware validation, the sensitivity-selected allocation, and the first-ranked interaction formula candidate selected by the formula alone. We used 32 articles from the official WikiText-2 training split that were unused in the project. Their article IDs and token windows are disjoint from the original profiling, validation, and test samples. The model, bit budgets, scoring protocol, and 768 targets per document stayed fixed.

| Allocation | Fresh-test NLL | Fresh-test perplexity |
| --- | ---: | ---: |
| Independent and interaction-validated | **2.480326** | **11.9452** |
| Sensitivity-selected | 2.482722 | 11.9738 |
| Interaction formula only, rank 1 | 2.504252 | 12.2344 |

The formula predicted that its first choice would reduce NLL by **0.06416** relative to the incumbent. Actual validation NLL rose by **0.01781**, so the search rejected that candidate and retained the independent map. On the fresh article panel, `NLL(formula only) − NLL(interaction-validated)` was **+0.023926 nats/token**, with a paired 95% interval of **[+0.018431, +0.030014]**. Formula-only perplexity was **2.42% higher** relative to the validated allocation (95% interval **[+1.86%, +3.05%]**). The validated map had lower NLL on **30 of 32** articles.

![Run 09 NLL differences and paired intervals. The formula-only difference is positive and the sensitivity comparison spans zero.](assets/final-results/followup-09/experiment_followup.png)

The sensitivity comparison became less conclusive on the fresh panel. `NLL(sensitivity) − NLL(independent)` was **+0.002397**, with a 95% interval of **[−0.002023, +0.006829]**. The point estimate had the same direction as the original result, and the interval includes zero. Run 09 used the first-round allocations with 96 document evaluations across three distinct maps. [Run 09 scores](assets/final-results/followup-09/summary.csv) · [Paired contrasts](assets/final-results/followup-09/contrasts.csv) · [Run details](assets/final-results/followup-09/results.json)

## C. The LLM and formula nominated the same four alternatives

GPT-6.2 Sol (Work, Medium) generated four proposals in one response using the training-profile summary. The four proposals matched the formula shortlist in the same order. Both selection procedures retained the independent allocation after including it as the common incumbent. Both final test NLLs were **2.478989**, and `NLL(formula) − NLL(LLM)` was exactly **0** with a **[0, 0]** interval because the allocations were identical. [Full prompt and response](experiment-c-transcript.md)

C reused all **80** validation scores needed for the incumbent and the four alternatives and added **zero** test scores. The full validation and test score tables are byte-identical across the two runs. This was a follow-up on the same 32 test documents after the original A+B run. The 4/4 overlap describes this one response and one candidate set. [Experiment C figure](assets/final-results/experiment_C.png)

## Run records and verification

- The original A+B notebook log records a completed Tesla T4 run with five unique allocations × 32 test documents = **160** scored windows. The reported scorer time was **71.8 seconds**. The A+B+C export includes eight condition labels mapped to those same five unique allocations.
- Recalculation from the archived document scores reproduced the reported validation and test NLLs, selection decisions, and all paired 95% intervals for both runs. The four runner profile exports also reproduced the layer effects and proposal lists. [Audit guide and evidence](final-results-audit.md)
- For run 09, the archived raw scores reproduced all condition means and both paired 95% intervals. The run records link the tested maps to the original validation lock and the follow-up’s fresh evaluation plan. [Run 09 audit](final-results-audit.md#run-09-audit) · [Run 09 document scores](assets/final-results/followup-09/test_document_scores.csv)
- Recorded runtime and peak allocation describe this simulated evaluation. Scope is one model, one corpus, one bit budget, and one local search setting. Deployment measurements would require packed kernels and a separate memory and throughput benchmark.

The run exports contain the full precision maps, scores, and runtime metadata. [Condition scores](assets/final-results/summary.csv) · [Paired contrasts](assets/final-results/contrasts.csv) · [Full result JSON](assets/final-results/results.json)
