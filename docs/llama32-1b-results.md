# Llama 3.2 1B W/KV allocation results

## Executive summary

On the Llama 3.2 1B WikiText-2 evaluation, sensitivity-selected allocation had the lowest observed test NLL in both the original test panel and Run 09's fresh-article panel. In the original test, interaction-aware allocation improved on the independent allocation, but its difference from sensitivity-selected allocation was uncertain. The additional joint-upgrade profiling conditions therefore produced no demonstrated benefit over the sensitivity-only search in this run.

Experiment A found a positive W×KV interaction on the selected mixed policy. This shows that the interaction term was measurable in this setting; it does not show that using the term improved allocation selection.

These results compare quantize-dequantize simulations for one model, dataset, bit budget, and local candidate search. They do not establish a universal ranking or measure packed-kernel deployment performance.

## Experimental setup

The target was the base checkpoint `meta-llama/Llama-3.2-1B` at Hugging Face revision [`4e20de362430cd3b72f300e6b0f18e50e7166e08`](https://huggingface.co/meta-llama/Llama-3.2-1B/tree/4e20de362430cd3b72f300e6b0f18e50e7166e08). Its verified configuration has 16 decoder layers, hidden size 2048, 32 attention heads, 8 KV heads, head dimension 64, intermediate size 8192, vocabulary size 128256, and tied embeddings. WikiText-2 raw used the repository's pinned dataset revision, `b08601e04326c79dfdd32d625aee71d232d685c3`.

The evaluation used eight profiling, 16 validation, and 32 test documents; 1,024 tokens per document; a 256-token prefix; 768 scored target tokens; chunk size 128; batch size one; FP16 execution; and SDPA. Paired intervals use 5,000 document-level bootstrap resamples with seed 42. The Llama tokenizer generated a new manifest. Qwen token IDs, profiling scores, and selected policies were not used.

W quantization uses 128-element groups. KV quantization uses one 64-element group per token and head, separately for K and V. This remains an FP16 quantize-dequantize simulation; the theoretical packed-memory estimates do not measure actual packed storage or deployment speed.

## Experiment A: the measured interaction was positive

| Condition | Test NLL (nats/token) | Difference from FP16 |
|---|---:|---:|
| FP16 W / FP16 KV | 2.285420 | 0.000000 |
| Mixed W / FP16 KV | 2.382839 | +0.097420 |
| FP16 W / mixed KV | 2.376199 | +0.090780 |
| Mixed W / mixed KV | 2.486665 | +0.201245 |

The paired W×KV interaction contrast was **+0.013046 nats/token**, 95% CI **[+0.007015, +0.019334]**. The interval excludes zero. This is evidence of interaction for this allocation and test panel, not evidence that interaction-aware selection is more effective.

![Experiment A test scores and paired interaction interval](assets/llama32-1b/run-ab/experiment_A.png)

## Experiment B: sensitivity-only search used fewer profiling conditions

Each policy assigns eight layers per axis to INT4 and eight to INT8. The independent allocation uses the per-layer sensitivity surrogate. Sensitivity-selected and interaction-aware searches each rank four one-swap candidates, then compare those candidates with the independent policy on validation data.

| Allocation | Validation NLL | Test NLL | Test perplexity | Nominal profiling conditions |
|---|---:|---:|---:|---:|
| Independent | 2.378013 | 2.486665 | 12.0211 | 33 |
| Sensitivity-selected | **2.361659** | **2.472010** | **11.8462** | 33 |
| Interaction-aware | 2.366494 | 2.477810 | 11.9151 | 49 |

The interaction-aware result improved on independent by **0.008855 nats/token** (95% CI **[+0.002296, +0.015159]** for independent minus interaction-aware). Sensitivity-selected was lower than interaction-aware by **0.005801 nats/token**, but the 95% interval for sensitivity minus interaction-aware, **[−0.013499, +0.001163]**, includes zero. Its lower point estimate is not a confirmed advantage over interaction-aware selection.

The nominal profiling design has 33 unique conditions for independent/sensitivity and 49 for interaction-aware: a 48.5% increase in condition count. These are design counts, not separate measured method runtimes. The implementation shares overlapping scores. In this run it measured 392 profiling documents across 398 exported rows, including six reused probe rows; validation used 112 document scores over seven unique policies, and test used 192 scores over six unique policies. The two candidate shortlists overlap on two policies. The complete joint one-swap neighborhood contains 4,224 non-incumbent candidates, from which each surrogate retains four.

Recorded scorer elapsed time was 33.62 seconds for profiling, 9.68 seconds for validation, 16.65 seconds for test, and 11.02 seconds for Run 09. These times include policy-switch overhead and are not isolated CUDA-kernel timings or complete process wall times. CPU candidate ranking took 0.0034 seconds. They describe this run and host; they do not convert nominal condition counts into a general runtime ratio.

![Experiment B allocation scores and paired contrasts](assets/llama32-1b/run-ab/experiment_B.png)

## Run 09: fresh article panel

Run 09 compared the independent, sensitivity-selected, validated interaction-aware, and interaction-formula-only top-ranked policies on 32 fresh WikiText-2 training articles. The sensitivity-selected allocation had the lowest point estimate.

| Allocation | Fresh-panel NLL | Fresh-panel perplexity |
|---|---:|---:|
| Independent | 2.429977 | 11.3586 |
| Sensitivity-selected | **2.415766** | **11.1983** |
| Interaction-aware, validation-selected | 2.421045 | 11.2576 |
| Interaction formula only, rank 1 | 2.423577 | 11.2862 |

Sensitivity minus independent was **−0.014210 nats/token**, 95% CI **[−0.021418, −0.006703]**. Formula-only minus validated interaction-aware was **+0.002532**, 95% CI **[−0.002617, +0.008230]**, which includes zero. The 32-article panel favors sensitivity-selected over independent in this comparison; the formula-only contrast does not establish a difference from the validated interaction policy.

Run 09 scored 128 documents across four distinct policies. The original Run 09 selection implementation was absent from the repository archive. The Llama panel uses the archived seed `20261202`, the existing SHA256 article/offset rule, and exclusions for archived Qwen articles, all Llama A/B articles, and the archived fresh-panel IDs. Exact reproduction of the original Run 09 article selection is not claimed.

![Run 09 fresh-panel scores and paired contrasts](assets/llama32-1b/run09/experiment_run09.png)

## Interpretation and limits

The Llama run supports a narrow conclusion: the sensitivity-only candidate search achieved a lower point estimate than interaction-aware selection with fewer nominal profiling conditions, while the paired test interval does not establish that the two selected policies differ. The positive Experiment A interaction remains compatible with that outcome: measuring an interaction and improving allocation decisions by searching with it are separate claims.

The study covers one base model revision, one corpus, one 8/8 layer budget, and one one-swap search neighborhood. Run 09's original sampler code could not be recovered. Low-bit serial/chunk differences appeared in a short smoke diagnostic (24 tokens, prefix 8, chunk 7): NLL MAE was 0.344094 for W4/KV4 and 0.085213 for a mixed policy. Tolerances were not widened; all formal comparisons used the same 128-token chunk configuration.

## Reproducibility files

The [result archive](assets/llama32-1b/) contains model and environment metadata, protocol and manifests, raw document scores, profiling effects, ranked candidates, selection locks, reports, plots, and a file/checksum index. Use the [audit guide](llama32-1b-results-audit.md) to verify the archive and recalculate the reported statistics. Linux setup and staged commands are in the [server guide](linux-server.md).
