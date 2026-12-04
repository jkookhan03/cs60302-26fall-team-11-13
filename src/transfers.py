"""Validated handoffs for teammates using separate Google Drive folders."""

from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .layer_profile import PROFILE_FIELDS, RANGES, complete_layers, load_sessions, profile_filename
from .pipeline import CORE_LOCK, OPTIONAL_LOCK, load_core, load_optional
from .records import Workspace, json_text, load_json, parse_csv, profile_inputs_frozen, read_csv, save_csv, save_json

TEST_INPUTS = "test_inputs.zip"


def import_profiles(ws, uploads, replace=False):
    pending = {}
    frozen = profile_inputs_frozen(ws.root)
    for filename, data in uploads.items():
        if not filename.lower().endswith(".csv"):
            raise ValueError(f"Expected a profile CSV, received {Path(filename).name}.")
        rows = parse_csv(StringIO(data.decode("utf-8-sig")), PROFILE_FIELDS, Path(filename).name)
        if not rows or rows[0]["runner"] not in {str(runner) for runner in RANGES}:
            raise ValueError(f"Could not identify the runner in {Path(filename).name}.")
        runner = int(rows[0]["runner"])
        sessions = load_sessions(ws, runner, rows)
        if len(complete_layers(ws, runner, sessions)) != len(RANGES[runner]):
            raise ValueError(f"{Path(filename).name} is incomplete; finish runner {runner} first.")
        path = ws.root / profile_filename(runner)
        if path in pending:
            raise ValueError(f"Select only one CSV for runner {runner}.")
        if frozen:
            if not path.exists() or read_csv(path, PROFILE_FIELDS) != rows:
                raise ValueError("The search inputs are frozen. Use a new DRIVE_FOLDER for changed profiles.")
            continue
        if path.exists() and not replace:
            print(f"{path.name} already exists. Use REPLACE_PROFILE_CSVS to update it.")
            continue
        pending[path] = rows
    for path, rows in pending.items():
        save_csv(path, PROFILE_FIELDS, rows)
        print(f"Imported {path.name}")


def export_test_inputs(ws):
    core, policies = load_core(ws)
    files = [ws.manifest_path, ws.root / CORE_LOCK]
    if core["prepare_optional_c"]:
        load_optional(ws, core, policies["independent"])
        files.append(ws.root / OPTIONAL_LOCK)
    target = ws.root / TEST_INPUTS
    with NamedTemporaryFile(dir=ws.root, delete=False, suffix=".zip") as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=path.name)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Final test handoff: {target}")
    return target


def import_test_inputs(root, train_documents, data, chunk_tokens=128):
    manifest_name = f"manifest_train{train_documents}.json"
    expected = {manifest_name, CORE_LOCK}
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        name_set = set(names)
        if len(names) != len(name_set) or name_set not in (expected, expected | {OPTIONAL_LOCK}):
            raise ValueError("Select the test_inputs.zip for the configured TRAIN_DOCUMENTS.")
        if any(item.file_size > 2_000_000 for item in archive.infolist()):
            raise ValueError("Unexpected file size in test_inputs.zip.")
        parsed = {name: json.loads(archive.read(name)) for name in names}
    core = parsed[CORE_LOCK]
    if core.get("prepare_optional_c") is not (OPTIONAL_LOCK in parsed):
        raise ValueError("The archive has an incomplete or unexpected C decision.")
    for name, value in parsed.items():
        path = root / name
        if path.exists() and json_text(load_json(path)) != json_text(value):
            raise ValueError(f"{name} belongs to another run. Choose a new DRIVE_FOLDER.")
    with TemporaryDirectory() as folder:
        staging = Path(folder)
        for name, value in parsed.items():
            save_json(staging / name, value)
        ws = Workspace(staging, train_documents, chunk_tokens)
        validated, policies = load_core(ws)
        if validated["prepare_optional_c"]:
            load_optional(ws, validated, policies["independent"])
    for name, value in parsed.items():
        path = root / name
        if not path.exists():
            save_json(path, value)
