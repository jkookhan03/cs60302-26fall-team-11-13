# Final presentation outline

**Joint Layer-Wise Precision Allocation for Weights and the KV Cache**

On Qwen2.5-1.5B at fixed W and KV bit budgets, interaction-aware search kept the independent allocation. The sensitivity-based weight swap scored better on validation and worse on the held-out test.

| Slide | Title | What to show and say |
| --- | --- | --- |
| 1 | Two precision budgets, one accuracy question | Show model weights and KV cache as separate precision decisions. Ask whether modeling their interaction helps choose layers under fixed budgets. |
| 2 | How the allocations were selected and tested | Show an `8 profile → 16 validation → 32 test` pipeline. Label the model, WikiText-2, FP16 quantize-dequantize simulation, and the 14×4-bit / 14×8-bit budget on each axis for B and C. State that lower NLL is better. |
| 3 | A. Does joint quantization add extra loss? | Show all four conditions and highlight the contrast of +0.00838 nats/token, 95% interval [−0.00113, +0.01787]. Say that the estimated interaction is positive and its direction is uncertain. [A figure](assets/final-results/experiment_A.png) |
| 4 | B. Interaction-aware search kept the independent allocation | Use the figure and the small table below. Emphasize the held-out difference of +0.00988 nats/token [0.00463, 0.01572] against the sensitivity-selected swap and the exact tie with independent. Show the W-layer swap and the validation-to-test ranking reversal. [B figure](assets/final-results/experiment_B.png) |
| 5 | C. The LLM and formula nominated the same four alternatives | Use a simple diagram with two proposal sources pointing to “4 of 4 shared alternatives,” then “same independent allocation,” then “test Δ = 0.” Give the model and one-response setting. Label C as a follow-up on the same test sample. [Original C plot](assets/final-results/experiment_C.png) |
| 6 | What this run supports | Summarize A as uncertain, B as a held-out advantage over the tested sensitivity swap with no map change from independent, and C as identical proposals and allocation in one trial. Keep the conclusions scoped to the fixed model, budget, and search neighborhood. Report NLL as the measured outcome. |

## Slide 4 table

| Allocation | Validation NLL ↓ | Test NLL ↓ |
| --- | ---: | ---: |
| Independent and interaction-aware | 2.39713 | **2.47899** |
| Sensitivity-selected | **2.39262** | 2.48887 |

Label the weight-layer swap `8: 4→8 bits` and `25: 8→4 bits`, using zero-based indices. The KV allocation is identical for these two maps.

## If time is short

Keep the setup, A and B in the main deck and move C to the appendix. Keep a backup slide with the evaluation unit (32 documents, 768 scored tokens each), the definition of the paired contrasts, the fixed bit maps, and the distinction between simulated NLL and deployment performance. [Full results and exact precision maps](final-results.md)
