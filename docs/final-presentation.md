# Final presentation outline

**Joint Layer-Wise Precision Allocation for Weights and the KV Cache**

Build the talk around run 09. The original experiments show why validation rejected the formula’s first choice. Run 09 evaluates that decision on previously unused articles, and Run 10 immediately follows with a breakdown of the gap on those same 32 articles.

| Slide | Title | What to show and say |
| --- | --- | --- |
| 1 | Can interaction scores choose better W and KV allocations? | Show weights and KV cache as two separate precision decisions. Ask how to choose layers under fixed bit budgets, and introduce the comparison between the formula’s first choice and the map selected after validation. |
| 2 | How we selected and evaluated the allocations | Show 8 profiling articles, 16 validation articles, and 32 original test articles. Add a separate 32-article follow-up sample drawn from unused articles in the official WikiText-2 training split. State Qwen2.5-1.5B, FP16 quantize-dequantize simulation, 768 targets per article, and 14 four-bit plus 14 eight-bit layers on each axis for the allocation comparisons. |
| 3 | A. The direction of excess joint loss was uncertain | Show FP16, W only, KV only, and W+KV. Highlight the interaction estimate of +0.00838 nats/token and the paired 95% interval [−0.00113, +0.01787]. [A figure](assets/final-results/experiment_A.png) |
| 4 | B. Validation kept the independent allocation | Show the predicted and observed validation change for the interaction formula’s first choice. The formula forecast a 0.06416 reduction in NLL, but its actual validation NLL rose by 0.01781 relative to independent. The sensitivity swap improved validation and had higher NLL on the original test panel. [B figure](assets/final-results/experiment_B.png) |
| 5 | Run 09. The validated allocation scored better on 30 of 32 fresh articles | Give this figure the most space. Put the measured perplexities **11.95** and **12.23** next to the validation and formula-only labels. Show formula-only perplexity **+2.42%** relative to the validated map (95% CI [1.86%, 3.05%]). The right panel shows the equivalent NLL contrast, +0.02393 [0.01843, 0.03001] nats/token. [Run 09 figure](assets/final-results/followup-09/experiment_followup.png) |
| 6 | Run 10. How validation and the independent option contributed | Show the three-step NLL comparison below on the same 32 articles as Run 09. Reranking improved the formula’s first choice, and making the independent allocation eligible improved the result further. Add the 456 versus 760 document evaluations as a separate cost callout. Close by noting that full interaction-aware search kept the independent allocation at this budget. [Run 10 paired contrasts](https://github.com/jkookhan03/cs60302-26fall-team-11-13/blob/989f7f096bc0a6cd126a3ad3a51ef3857016907f/docs/assets/final-results/followup-10/experiment_followup_10_contrasts.png) |

## Slide 6 evidence

| Allocation rule | NLL on the Run 09 articles | NLL reduction from the preceding row (paired 95% CI) |
| --- | ---: | ---: |
| First-ranked interaction formula candidate | 2.50425 | — |
| Lowest validation NLL among the four interaction candidates | 2.48634 | 0.01791 [0.01195, 0.02444] |
| Lowest validation NLL with the independent allocation eligible | **2.48033** | 0.00602 [0.00219, 0.00990] |

Label Run 10 as a post-hoc breakdown on the same 32 Run 09 articles. The two steps account for the observed 0.02393 nats/token gap on this sample. [Run 10 report and scope](https://github.com/jkookhan03/cs60302-26fall-team-11-13/blob/989f7f096bc0a6cd126a3ad3a51ef3857016907f/docs/experiment-run10.md)

**Cost callout.** Independent allocation requires **456 selection-stage document evaluations** (57 profiling conditions × 8 documents). Interaction-aware search with validation requires **760** (85 × 8 for profiling and 5 × 16 for validation). The two methods selected the same map. The **40% reduction** is based on these standalone evaluation counts, which count a shared profiling baseline once and exclude duplicate session work and final test scoring. A wall-clock speedup requires a separate timing comparison. [Run 10 cost calculation](https://github.com/jkookhan03/cs60302-26fall-team-11-13/pull/5)

## Appendix

### Sensitivity comparison across the two samples

| Sample | Sensitivity minus independent (nats/token) | Paired 95% interval |
| --- | ---: | --- |
| Original test articles | +0.00988 | [+0.00463, +0.01572] |
| Fresh run 09 articles | +0.00240 | [−0.00202, +0.00683] |

A positive value means the sensitivity-selected allocation has higher NLL. The fresh interval includes zero.

### Additional evidence

- **C, the optional LLM comparison.** One LLM response matched the formula’s four alternatives in order. Both selected the same incumbent, giving zero test difference. [C figure](assets/final-results/experiment_C.png) · [Prompt and response](experiment-c-transcript.md)
- **Exact maps and validation.** Include the weight-only sensitivity swap at zero-based layers 8 (4→8 bits) and 25 (8→4 bits), the definition of the A contrast, and the document-level bootstrap procedure. [Full results and precision maps](final-results.md) · [Audit evidence](final-results-audit.md)
- **Systems scope.** Show profiling and scoring cost as measured for the simulated experiment. Treat packed memory and inference latency as separate deployment measurements.
