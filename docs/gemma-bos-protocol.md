# Gemma 4 BOS rerun protocol

This protocol was written before the BOS-inclusive profiling and test pass on
2026-12-06. It corrects the input format of the completed no-BOS experiment.
The model revisions, documents, raw token windows, allocation methods, and
contrasts are retained. Every profile, candidate selection, and test score is
computed again in a separate output directory.

## Input and numerical controls

- Pretrained E2B revision `433813a669639fd7eaa83155828e9000ed357d53` and E4B
  revision `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd`.
- Reuse each archived 1,024-token raw manifest exactly. Prepend the actual
  loaded text configuration's BOS token once; append no EOS or chat template.
- Effective sequence length 1,025, context prefix 257, chunk size 128, batch
  size one. The 768 scored targets are identical to the no-BOS experiment.
- BF16 parameters, native FP32 rotary buffers, native PyTorch SDPA, optional
  Hub kernels disabled. The pinned environment is `requirements-gemma.txt`.
- QDQ simulates 4/8-bit decoder attention/MLP weights and physical KV producers.
  Embeddings, per-layer embeddings/projections, norms and output head retain
  their original precision. No packed kernels or memory-saving claim is made.
- Logical KV budgets reflect the new input length: global producers retain
  1,024 token positions, sliding producers retain 511. Equal-cost groups still
  allocate `floor(group_size / 2)` units to eight bits; all others use four.

## Sequential execution and acceptance

Run E2B then E4B, one GPU process at a time, with `--input-format bos`. Outputs
go to `results/gemma-bos/<model>`. The source fingerprints, input format, BOS ID,
raw/effective lengths, runtime windows, and environment are frozen before
profiling. Old scores cannot be resumed into the new protocol.

Each model must pass the actual BOS fit gate: finite 768-target losses,
native-versus-QDQ cache checks at the effective scoring shapes, exact restored
BF16 agreement, and at least 1,536 MiB estimated free VRAM. Stop E4B if this gate
fails on the 24 GB RTX 4090. Independent official-wrapper checks use only the
first profiling document, never validation or test data.

Use the same eight profiling documents and all W, physical KV, and joint
upgrades. Generate four sensitivity and four interaction candidates, then
select on the same 16 validation documents with the independent incumbent.
Freeze all eight conditions and contrasts before scoring the 32 test documents:
BF16, W-only, KV-only, independent, sensitivity, interaction, formula-only, and
candidates-only. Identical policies may share evaluations within this run.

Recompute each archive's selections, raw means, exports, budget constraints,
hashes and contrasts with the CPU-only audit before reporting. Use the existing
5,000 document-paired percentile bootstrap resamples, seed 42. Report all eight
predeclared contrasts, with nominal 95% intervals and no multiplicity correction.
Do not change the protocol after seeing the BOS test scores.

## Interpretation and prior test exposure

This is a BOS-corrected rerun on the same fixed document partitions. Earlier
no-BOS test outcomes had already been inspected; the format correction was
motivated by a separate training-only BOS diagnostic. Allocations and validation
selection are recomputed and locked before the new test pass. The repeated test
set is not a newly untouched confirmatory holdout.

Intervals condition on the fitted policies and validation choices; they omit
profiling/selection uncertainty. Keep the original no-BOS evidence as a format
sensitivity comparison, without pooling its rows with the BOS results. Compare
methods within each model; tokenizer differences prevent direct NLL rankings
against Qwen. Results do not establish serial-decoding equivalence, packed
inference speed, or generalization beyond this small fixed sample.
