# Final experiment audit

Run this from the repository root to reproduce the layer effects, validation selections, test means, and paired intervals from the exports using Python alone.

```sh
python scripts/verify_final_results.py
```

The verifier uses the recorded window order, which preserves the pairing and the seeded bootstrap draws. It checks the selected policies and provenance links for the original A+B run, the A+B+C follow-up, and the separate fresh-article evaluation in run 09.

## Shared scores

The two Drive exports contain byte-identical copies of these score tables. The audit records one copy for both runs.

| Stage | What the files contain |
| --- | --- |
| Training profiles | 728 exported rows from four runners, including 722 measurements and 6 reused rows. The aggregated table contains 28 layer effects. [Runner 1](assets/final-results/audit/train-profile-01.csv) · [Runner 2](assets/final-results/audit/train-profile-02.csv) · [Runner 3](assets/final-results/audit/train-profile-03.csv) · [Runner 4](assets/final-results/audit/train-profile-04.csv) · [Layer effects](assets/final-results/audit/layer-effects.csv) |
| Validation | 144 scores from nine distinct allocations over 16 documents. [Validation scores](assets/final-results/audit/validation-document-scores.csv) |
| Test | 160 scores from five distinct allocations over 32 documents. Each row reports the NLL sum for 768 target tokens. [Test scores](assets/final-results/audit/test-document-scores.csv) |
| Window order | The index was derived from the manifest and preserves the order of all 8 training, 16 validation, and 32 test window IDs. [Window index](assets/final-results/audit/window-index.csv) |

## Run records

- The original A+B folder contains the original score summary, paired contrasts, search plan, validation lock, and test start and completion records. [Original A+B records](assets/final-results/audit/run-ab)
- The A+B+C follow-up folder contains its own run records, C validation lock, and the recorded LLM prompt and reply. The top-level final results export contains the follow-up summary and figures. [Follow-up run records](assets/final-results/audit/run-abc) · [Follow-up results](assets/final-results/results.json)
- The full Drive ZIPs, tokenized manifests, nested handoffs, and session diagnostics are preserved in the local project archive. The window index provides the split and pairing information for reviewing the published scores.

## Verification outcome

| Contrast | Estimate (nats/token) | Recomputed 95% interval |
| --- | ---: | --- |
| A joint interaction | +0.008385 | [−0.001126, +0.017874] |
| B sensitivity minus interaction-aware | +0.009884 | [+0.004634, +0.015717] |
| B independent minus interaction-aware | 0.000000 | [0.000000, 0.000000] |
| B independent minus sensitivity | −0.009884 | [−0.015717, −0.004634] |
| C formula minus LLM | 0.000000 | [0.000000, 0.000000] |

Both runs reproduced the saved values exactly at full precision. The locked LLM reply matched the four formula candidates in order. Both retained the same independent allocation, which gave a paired difference of exactly zero for each test document. C reused the scores for all 80 of its validation comparisons and all final test conditions.

## Run 09 audit

Run 09 scored three distinct allocations on 32 project-unused WikiText-2 articles, with 768 targets per article. The archive includes 96 document scores, the fresh article index, the frozen allocation choices, and the completion record. The three maps come from the original independent allocation, the sensitivity validation winner, and the first-ranked interaction formula candidate. The validated interaction map is an alias of the independent map. [Run 09 audit files](assets/final-results/followup-09)

| Contrast | Estimate (nats/token) | Recomputed 95% interval |
| --- | ---: | --- |
| Formula only minus interaction-validated | +0.023926 | [+0.018431, +0.030014] |
| Sensitivity minus independent | +0.002397 | [−0.002023, +0.006829] |

The verifier checks the maps against the original policy lock, excludes previously used article IDs, and reproduces both intervals from the 96 raw rows. The original local Drive ZIP retains the full tokenized manifest. The fresh article index is sufficient for the published score audit. [Fresh article index](assets/final-results/followup-09/window_index.csv) · [Raw document scores](assets/final-results/followup-09/test_document_scores.csv)
