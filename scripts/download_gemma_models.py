"""Resume verified HTTP ranges independently of an existing Hugging Face Xet transfer.

Completed chunk files survive interruptions. A model enters the normal HF cache only
after its complete SHA256 matches pinned official metadata and --publish permits it.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import http.client
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid


MODELS = {
    "e2b": {
        "repo": "google/gemma-4-E2B",
        "revision": "433813a669639fd7eaa83155828e9000ed357d53",
        "sha256": "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57",
        "size": 10246621918,
    },
    "e4b": {
        "repo": "google/gemma-4-E4B",
        "revision": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
        "sha256": "43fb96cec3045b72852c787540300dc5b258634b7a025f7c80355ac0788b9651",
        "size": 15992595884,
    },
}
SMALL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")


def emit(event, **fields):
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}), flush=True)


def atomic_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(8 * 1024**2):
            digest.update(data)
    return digest.hexdigest()


def fetch_range(url, start, size, total, timeout):
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{start + size - 1}", "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        expected = f"bytes {start}-{start + size - 1}/{total}"
        length = response.headers.get("Content-Length")
        if (response.status != 206 or response.headers.get("Content-Range") != expected
                or (length is not None and int(length) != size)):
            raise ValueError("Server did not honor the exact bounded byte range")
        # Never read any body before the status and range have been verified.
        data = response.read(size)
        if len(data) != size:
            raise EOFError("Incomplete range response")
        return data


def transfer_chunks(key, spec, directory, workers, chunk_bytes, timeout):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {**spec, "chunk_bytes": chunk_bytes, "protocol": "exact-http-ranges-v1"}
    manifest_path = directory / "download.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing download belongs to a different revision or chunk geometry")
    atomic_json(manifest_path, manifest)
    chunk_directory = directory / "chunks"
    chunk_directory.mkdir(exist_ok=True)
    jobs = []
    existing = 0
    chunks = []
    for index, start in enumerate(range(0, spec["size"], chunk_bytes)):
        size = min(chunk_bytes, spec["size"] - start)
        path = chunk_directory / f"{index:06d}.chunk"
        chunks.append(path)
        if path.exists() and path.stat().st_size == size:
            existing += size
        else:
            jobs.append((index, start, size, path))
    if shutil.disk_usage(directory).free < spec["size"] * 2 - existing:
        raise OSError("Insufficient free space for chunks and verified model assembly")
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/model.safetensors"
    state = {"completed": existing, "chunks": len(chunks) - len(jobs), "retries": 0}
    lock, stopped = threading.Lock(), threading.Event()
    started = time.monotonic()

    def report():
        with lock:
            values = dict(state)
        elapsed = max(time.monotonic() - started, 1e-6)
        speed = (values["completed"] - existing) / elapsed
        progress = dict(model=key, completed_bytes=values["completed"], total_bytes=spec["size"],
                        percent=round(100 * values["completed"] / spec["size"], 2),
                        mib_per_second=round(speed / 1024**2, 3),
                        remaining_seconds=round((spec["size"] - values["completed"]) / speed) if speed else None,
                        completed_chunks=values["chunks"], total_chunks=len(chunks), retries=values["retries"])
        atomic_json(directory / "progress.json", {"utc": datetime.now(timezone.utc).isoformat(), **progress})
        emit("progress", **progress)

    def reporter():
        while not stopped.wait(30):
            report()

    def download(job):
        index, start, size, path = job
        temporary = path.with_suffix(".partial")
        for attempt in range(8):
            if stopped.is_set():
                raise RuntimeError("Transfer stopped after another chunk failed")
            try:
                data = fetch_range(url, start, size, spec["size"], timeout)
                with temporary.open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                del data
                os.replace(temporary, path)
                with lock:
                    state["completed"] += size
                    state["chunks"] += 1
                return
            except (OSError, EOFError, ValueError, http.client.HTTPException, urllib.error.URLError) as error:
                with lock:
                    state["retries"] += 1
                # Exception strings may contain signed URLs; log types/status only.
                if attempt == 7:
                    raise RuntimeError(f"Chunk {index} failed after 8 attempts: {type(error).__name__}") from None
                if stopped.wait(min(2**attempt, 30)):
                    raise RuntimeError("Transfer stopped") from None

    emit("download_started", model=key, workers=workers, chunk_bytes=chunk_bytes,
         resumed_bytes=existing, remaining_chunks=len(jobs))
    thread = threading.Thread(target=reporter, daemon=True)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(download, job) for job in jobs]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stopped.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        stopped.set()
        thread.join()
        report()
    return chunks


def assemble(key, spec, directory, chunks):
    final = directory / "model.safetensors"
    temporary = directory / "model.safetensors.assembling"
    digest = hashlib.sha256()
    emit("assembly_started", model=key)
    with temporary.open("wb") as output:
        for path in chunks:
            with path.open("rb") as source:
                while data := source.read(8 * 1024**2):
                    digest.update(data)
                    output.write(data)
        output.flush()
        os.fsync(output.fileno())
    actual = digest.hexdigest()
    if temporary.stat().st_size != spec["size"] or actual != spec["sha256"]:
        raise ValueError("Assembled model does not match official size/SHA256; cache untouched")
    os.replace(temporary, final)
    atomic_json(directory / "verified.json", {**spec, "sha256_verified": actual,
                "verified_utc": datetime.now(timezone.utc).isoformat()})
    emit("sha256_verified", model=key, sha256=actual, size=spec["size"], staged_path=str(final))
    return final


def publish(key, spec, staged, cache_directory):
    from huggingface_hub import hf_hub_download

    # The weight pointer is the experiment queue's ready signal. Cache metadata
    # first so an offline loader cannot observe weights without its tokenizer.
    for filename in SMALL_FILES:
        hf_hub_download(spec["repo"], filename, revision=spec["revision"], cache_dir=cache_directory)
    repository = cache_directory / ("models--" + spec["repo"].replace("/", "--"))
    blob = repository / "blobs" / spec["sha256"]
    snapshot = repository / "snapshots" / spec["revision"]
    blob.parent.mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    # An active Xet transfer retains its own partial file. Never publish its model
    # unless explicitly included in --publish after the controlling parent allows it.
    if blob.exists():
        if blob.stat().st_size != spec["size"] or file_sha256(blob) != spec["sha256"]:
            raise ValueError("Existing cache blob does not match; refusing to overwrite")
    else:
        try:
            os.link(staged, blob)  # Atomic, no extra copy on the same NTFS volume.
        except FileExistsError:
            raise RuntimeError("Cache blob appeared during publishing; rerun verification") from None
        except OSError:
            temporary = blob.with_name(blob.name + ".http-publish.tmp")
            shutil.copyfile(staged, temporary)
            os.rename(temporary, blob)
    pointer = snapshot / "model.safetensors"
    if not pointer.exists():
        try:
            pointer.symlink_to(os.path.relpath(blob, snapshot))
        except OSError:
            os.link(blob, pointer)
    elif pointer.stat().st_size != spec["size"] or file_sha256(pointer) != spec["sha256"]:
        raise ValueError("Existing snapshot pointer differs; refusing to overwrite")
    resolved = hf_hub_download(spec["repo"], "model.safetensors", revision=spec["revision"],
                               cache_dir=cache_directory, local_files_only=True)
    emit("cache_ready", model=key, local_files_only_verified=True, path=resolved,
         sha256=spec["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["e2b", "e4b"])
    parser.add_argument("--root", type=Path, default=Path("D:/codex-gemma-cache/http-downloads"))
    parser.add_argument("--hub-cache", type=Path, default=Path("D:/codex-gemma-cache/hub"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--publish", nargs="*", choices=MODELS, default=[])
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1 or args.timeout < 1:
        parser.error("Workers, chunk size, and timeout must be positive")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    emit("environment", python=platform.python_version(),
         huggingface_hub=importlib.metadata.version("huggingface_hub"),
         workers=args.workers, chunk_mib=args.chunk_mib, models=args.models, publish=args.publish)
    for key in args.models:
        spec = MODELS[key]
        metadata = get_hf_file_metadata(hf_hub_url(spec["repo"], "model.safetensors", revision=spec["revision"]))
        if (metadata.commit_hash, metadata.etag, metadata.size) != (spec["revision"], spec["sha256"], spec["size"]):
            raise ValueError("Official metadata differs from the pinned checkpoint")
        directory = args.root / key / spec["revision"]
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / "model.safetensors"
        if staged.exists():
            if staged.stat().st_size != spec["size"] or file_sha256(staged) != spec["sha256"]:
                raise ValueError("Existing staged model failed SHA256 verification")
            emit("staged_model_verified", model=key, sha256=spec["sha256"])
        elif args.publish_only:
            raise ValueError("No fully verified staged model is available")
        else:
            chunks = transfer_chunks(key, spec, directory, args.workers, args.chunk_mib * 1024**2, args.timeout)
            staged = assemble(key, spec, directory, chunks)
        if key in args.publish:
            publish(key, spec, staged, args.hub_cache)
        else:
            emit("awaiting_cache_publish", model=key, staged_path=str(staged))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        emit("interrupted", resume="Rerun the same command; completed chunks are retained")
        raise SystemExit(130)
    except Exception as error:
        # Avoid traceback contexts containing signed redirect URLs.
        emit("failed", error_type=type(error).__name__,
             resume="Completed chunks are retained; inspect stage metadata and retry")
        raise SystemExit(1)
