"""Prepare fixed article windows from WikiText-2 raw."""

import hashlib
from collections.abc import Callable, Iterable, Iterator
from itertools import chain, pairwise


DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIGURATION = "wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def _is_article_heading(row: str) -> bool:
    heading = row.strip()
    if not heading.startswith("=") or not heading.endswith("="):
        return False
    title = heading[1:-1].strip()
    return bool(title) and not (
        title.startswith("=") or title.endswith("=") or "\n" in title or "\r" in title
    )


def iter_documents(rows: Iterable[str], split: str) -> Iterator[tuple[str, str]]:
    """Group ordered raw rows by top-level headings, preserving line breaks."""
    start_row = None
    lines = []
    previous = ""
    for row_index, (row, following) in enumerate(pairwise(chain(rows, ("",)))):
        # WikiText puts a blank row on both sides of article headings.
        # This distinguishes headings from equation and table fragments.
        if not previous.strip() and not following.strip() and _is_article_heading(row):
            if start_row is not None:
                yield f"{split}:{start_row:06d}", "".join(lines)
            start_row = row_index
            lines = []
        if start_row is not None:
            lines.append(row if row.endswith(("\n", "\r")) else row + "\n")
        elif row.strip():
            raise ValueError(f"Unexpected text before the first article in {split}, row {row_index}.")
        previous = row
    if start_row is not None:
        yield f"{split}:{start_row:06d}", "".join(lines)


def _selection_digest(seed: int, purpose: str, document_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{purpose}:{document_id}".encode("utf-8")).digest()


def select_windows(
    rows: Iterable[str],
    split: str,
    tokenize: Callable[[str], list[int]],
    document_count: int,
    sequence_tokens: int,
    seed: int,
    excluded_documents: set[str] | None = None,
) -> list[dict]:
    """Select one contiguous token window per distinct eligible article."""
    documents = sorted(
        iter_documents(rows, split),
        key=lambda document: (_selection_digest(seed, "article", document[0]), document[0]),
    )
    selected = []
    for document_id, text in documents:
        if document_id in (excluded_documents or set()):
            continue
        token_ids = tokenize(text)
        window_count = len(token_ids) - sequence_tokens + 1
        if window_count <= 0:
            continue
        offset = int.from_bytes(_selection_digest(seed, "offset", document_id), "big")
        start = offset % window_count
        selected.append({
            "id": f"{document_id}:{start:06d}",
            "document_id": document_id,
            "start": start,
            "tokens": token_ids[start : start + sequence_tokens],
        })
        if len(selected) == document_count:
            return selected
    raise ValueError(
        f"WikiText-2 {split} contains only {len(selected)} eligible articles "
        f"for {sequence_tokens} tokens; requested {document_count}."
    )


def _split_rows(split: str) -> Iterator[str]:
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
        filename=f"{DATASET_CONFIGURATION}/{split}-00000-of-00001.parquet",
        token=False,
    )
    with ParquetFile(path) as shard:
        for batch in shard.iter_batches(columns=["text"], batch_size=512):
            yield from batch.column(0).to_pylist()


def build_manifest(
    model_id: str,
    model_revision: str,
    train_documents: int = 8,
    validation_documents: int = 16,
    test_documents: int = 32,
    sequence_tokens: int = 1024,
    seed: int = 42,
    model_path: str | None = None,
    local_files_only: bool = False,
) -> dict:
    """Return versioned JSON-ready train, validation and test token windows."""
    from transformers import AutoTokenizer

    document_counts = {
        "train": train_documents,
        "validation": validation_documents,
        "test": test_documents,
    }
    if any(type(count) is not int or count <= 0 for count in document_counts.values()):
        raise ValueError("Document counts must be positive integers.")
    if type(sequence_tokens) is not int or sequence_tokens <= 0:
        raise ValueError("sequence_tokens must be a positive integer.")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path or model_id, revision=model_revision, use_fast=True,
        local_files_only=local_files_only,
    )

    def tokenize(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    splits = {
        split: select_windows(
            _split_rows(split), split, tokenize, count, sequence_tokens, seed,
        )
        for split, count in document_counts.items()
    }
    return {
        "manifest_version": 1,
        "model_id": model_id,
        "model_revision": model_revision,
        "dataset_id": DATASET_ID,
        "dataset_configuration": DATASET_CONFIGURATION,
        "dataset_revision": DATASET_REVISION,
        "document_counts": document_counts,
        "sequence_tokens": sequence_tokens,
        "seed": seed,
        "splits": splits,
    }
