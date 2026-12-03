# Run 10 — Interaction candidates without independent fallback

Source commit: `b62578c635c5f6a7d0d9bd9cef9731f72459e261`
Selected interaction rank: 4; W swap [20, 15], KV swap [18, 19]; archived validation NLL 2.405666635.

## Results

| Policy | Validation NLL | Evaluation NLL | PPL | Source |
|---|---:|---:|---:|---|
| formula_only | 2.414932 | 2.504252 | 12.234403 | run10 |
| candidates_only | 2.405667 | 2.486341 | 12.017225 | run10 |
| independent | 2.397126 | 2.480326 | 11.945153 | run10 |

## Paired contrasts

| Contrast | NLL difference | 95% CI | Interpretation |
|---|---:|---|---|
| validation_reranking | +0.017911 | [+0.011951, +0.024438] | candidates_only has lower NLL on these windows. |
| independent_fallback | +0.006015 | [+0.002190, +0.009896] | independent has lower NLL on these windows. |
| total_formula_minus_independent | +0.023926 | [+0.018431, +0.030014] | independent has lower NLL on these windows. |

## Scope and limitations

The candidate was selected exclusively from archived validation results, excluding the independent policy. The evaluation uses previously examined Run 09 article windows; this is a post-hoc follow-up, not a new untouched test. The contrasts decompose the observed differences between three fixed policies, not universal causal effects.
Original manifest token verification: False. If false, token IDs are reconstructed from the pinned tokenizer, dataset and article offsets but have not been independently checked against the original manifest.
All three policies rescored in the same run configuration: True. Runtime: Tesla T4; PyTorch 2.14.1+cu130; CUDA 13.0; Transformers 4.57.1.
See results.json, run-config.json and window-provenance.json for score provenance and reference drift. No quantized kernels or actual memory savings are measured.
