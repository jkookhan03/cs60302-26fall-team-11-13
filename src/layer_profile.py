"""Independent layer jobs and profile merging for the four Colab runners."""

import json
import math
from time import monotonic
from uuid import uuid4

from .allocation import ALL4, profile_policy
from .model_config import QWEN
from .records import (
    DocumentScore, freeze_json, json_text, load_json, profile_inputs_frozen,
    read_csv, save_csv, save_json, score_window,
)

RANGES = QWEN.profiling_ranges()
CHANGES = ("w8", "kv8", "both8")
PROBE_LAYER = 0
# Large differences in a shared layer's per-document contrasts can change the search order.
PROBE_TOLERANCE = 0.005
PROFILE_FIELDS = (
    "protocol_id", "runner", "session", "environment", "layer", "condition",
    "window_id", "nll_sum", "n_tokens", "seconds", "reused",
)


def profile_filename(runner):
    return f"profile_{runner:02d}.csv"


def _ranges(ws):
    return getattr(ws, "profile_ranges", RANGES)


def load_sessions(ws, runner, rows):
    """Keep partial sessions and validate identifiers before selecting complete layer jobs."""
    windows = ws.windows("train")
    all_ids = {window["id"] for window in windows}
    probe_ids = {window["id"] for window in windows[:2]}
    ranges = _ranges(ws)
    if runner not in ranges:
        raise ValueError(f"Unknown profile runner: {runner}")
    sessions = {}
    for row in rows:
        if row["protocol_id"] != ws.protocol_id or row["runner"] != str(runner):
            raise ValueError(f"{profile_filename(runner)} uses another runner, code version, or manifest.")
        layer, condition = int(row["layer"]), row["condition"]
        if layer == -1 and condition == "base":
            expected = all_ids
        elif layer == PROBE_LAYER and condition in tuple(f"probe_{change}" for change in CHANGES):
            expected = probe_ids
        elif layer in ranges[runner] and condition in CHANGES:
            expected = all_ids
        else:
            raise ValueError(f"{profile_filename(runner)} contains an unexpected layer or condition.")
        if not row["session"] or row["window_id"] not in expected:
            raise ValueError("Invalid session or train window in the profile export.")
        if row["reused"] not in {"0", "1"}:
            raise ValueError("Invalid profile reuse flag.")
        env = json.loads(row["environment"])
        if not isinstance(env, dict) or not env:
            raise ValueError("Expected GPU/software information for each profile session.")
        session = sessions.setdefault(row["session"], {"environment": env, "scores": {}})
        if session["environment"] != env:
            raise ValueError("The same profile session lists more than one environment.")
        key = (layer, condition, row["window_id"])
        if key in session["scores"]:
            raise ValueError(f"Duplicate profile row for {row['session']} and {key}.")
        session["scores"][key] = DocumentScore(float(row["nll_sum"]), int(row["n_tokens"]), float(row["seconds"]))
    return sessions


def complete_layers(ws, runner, sessions):
    """A layer and its base/probe must come from the same complete session."""
    ids = [window["id"] for window in ws.windows("train")]
    complete = {}
    ranges = _ranges(ws)
    for tag, session in sessions.items():
        scores = session["scores"]
        if not all((-1, "base", window) in scores for window in ids):
            continue
        if not all((PROBE_LAYER, f"probe_{change}", window) in scores
                   for change in CHANGES for window in ids[:2]):
            continue
        for layer in ranges[runner]:
            if all((layer, change, window) in scores for change in CHANGES for window in ids):
                complete[layer] = (tag, session)
    return complete


def _write_condition(ws, path, rows, scorer, session, environment, runner, layer,
                     condition, policy, windows, budget, reusable=None):
    budget.check()
    start = monotonic()
    scorer.apply_policy(policy.w, policy.kv)
    switch_seconds = monotonic() - start
    pending = []
    reused = reusable or {}
    for window in windows:
        window_id = window["id"]
        if window_id in reused:
            score = DocumentScore(reused[window_id].nll_sum, reused[window_id].n_tokens, 0.0)
        else:
            score = score_window(scorer, window)
        pending.append({
            "protocol_id": ws.protocol_id, "runner": str(runner), "session": session,
            "environment": environment, "layer": layer, "condition": condition,
            "window_id": window_id, "nll_sum": score.nll_sum, "n_tokens": score.n_tokens,
            "seconds": score.seconds + switch_seconds, "reused": int(window_id in reused),
        })
        switch_seconds = 0.0
    if profile_inputs_frozen(ws.root):
        raise ValueError("The search inputs are frozen. Use a new DRIVE_FOLDER to write profiles.")
    save_csv(path, PROFILE_FIELDS, rows + pending)
    rows.extend(pending)
    print(f"Saved {path.name}: layer {layer}, {condition}, {len(pending)} documents", flush=True)
    return {item["window_id"]: DocumentScore(item["nll_sum"], item["n_tokens"], item["seconds"])
            for item in pending}


def _pending_repairs(ws, runner, layers, repair_id, sessions, completed):
    if not layers:
        return set()
    if type(repair_id) is not int or repair_id < 1:
        raise ValueError("REPAIR_ID must be a positive integer.")
    path = ws.root / "repairs" / f"runner_{runner:02d}_{repair_id}.json"
    request = {"protocol_id": ws.protocol_id, "layers": sorted(layers)}
    if path.exists():
        record = load_json(path)
        if any(record.get(key) != value for key, value in request.items()):
            raise ValueError("This repair ID has another configuration. Increase REPAIR_ID for a new request.")
    else:
        record = {**request, "prior_sessions": list(sessions)}
        freeze_json(path, record)
    previous = set(record["prior_sessions"])
    return {layer for layer in layers if layer not in completed or completed[layer][0] in previous}


def run_profile(ws, runner, budget, smoke=True, rerun_layers=(), repair_id=1):
    ranges = _ranges(ws)
    if type(runner) is not int or runner not in ranges:
        raise ValueError(f"Runner must be one of {tuple(ranges)}.")
    layer_range = ranges[runner]
    n_layers = len(getattr(ws, "all4", ALL4).w)
    all4 = getattr(ws, "all4", ALL4)
    path = ws.root / profile_filename(runner)
    rows = read_csv(path, PROFILE_FIELDS) if path.exists() else []
    sessions = load_sessions(ws, runner, rows)
    completed = complete_layers(ws, runner, sessions)
    rerun_layers = set(rerun_layers)
    if not rerun_layers <= set(layer_range):
        raise ValueError("RERUN_LAYERS must belong to this runner.")
    if profile_inputs_frozen(ws.root) and (rerun_layers or len(completed) != len(layer_range)):
        raise ValueError("The search inputs are frozen. Use a new DRIVE_FOLDER to write profiles.")
    rerun_layers = _pending_repairs(ws, runner, rerun_layers, repair_id, sessions, completed)
    layers = [layer for layer in layer_range if layer not in completed or layer in rerun_layers]
    if not layers:
        print(f"All {len(layer_range)} layers are already complete: {path}", flush=True)
        return path

    budget.check()
    scorer = ws.scorer()
    windows = ws.windows("train")
    session = uuid4().hex
    env = json_text(scorer.environment())
    if smoke:
        smoke_metrics = scorer.smoke(windows[0]["tokens"])
        save_json(ws.root / "smoke" / f"runner_{runner:02d}_{session}.json", smoke_metrics)

    def save(layer, condition, policy, selected_windows, reused=None):
        return _write_condition(ws, path, rows, scorer, session, env, runner, layer,
                                condition, policy, selected_windows, budget, reused)

    save(-1, "base", all4, windows)
    probes = {
        change: save(PROBE_LAYER, f"probe_{change}", profile_policy(PROBE_LAYER, change, n_layers), windows[:2])
        for change in CHANGES
    }
    for layer in layers:
        for change in CHANGES:
            reusable = probes[change] if layer == PROBE_LAYER else None
            save(layer, change, profile_policy(layer, change, n_layers), windows, reusable)
    save_json(ws.root / "smoke" / f"runner_{runner:02d}_{session}_runtime.json", scorer.runtime_stats())
    print(f"Runner {runner}: all {len(layer_range)} layers saved to {path}", flush=True)
    return path


def _effects(scores, layer, window_id, probe=False):
    prefix = "probe_" if probe else ""
    base = scores[(-1, "base", window_id)].nll
    w8, kv8, both = [scores[(layer, prefix + change, window_id)].nll for change in CHANGES]
    return {"s_w": w8 - base, "s_kv": kv8 - base, "interaction": both - w8 - kv8 + base}


def merge_profiles(ws):
    ranges = _ranges(ws)
    n_layers = len(getattr(ws, "all4", ALL4).w)
    paths = {runner: ws.root / profile_filename(runner) for runner in ranges}
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Upload the profile CSVs beside the manifest; missing: " + ", ".join(missing))
    complete = {}
    incomplete = []
    total_rows = total_evaluations = 0
    total_seconds = 0.0
    for runner, path in paths.items():
        rows = read_csv(path, PROFILE_FIELDS)
        sessions = load_sessions(ws, runner, rows)
        assignments = complete_layers(ws, runner, sessions)
        complete.update(assignments)
        incomplete.extend(layer for layer in ranges[runner] if layer not in assignments)
        total_rows += len(rows)
        total_evaluations += sum(row["reused"] == "0" for row in rows)
        total_seconds += math.fsum(score.seconds for session in sessions.values()
                                   for score in session["scores"].values())
    if incomplete:
        raise ValueError(f"Profile CSVs are incomplete. Finish these layers: {incomplete}")

    ids = [window["id"] for window in ws.windows("train")]
    reference = complete[0][1]
    maximum_probe_gap = 0.0
    used_sessions = {tag: session for tag, session in complete.values()}
    for tag, session in used_sessions.items():
        for window_id in ids[:2]:
            a = _effects(reference["scores"], PROBE_LAYER, window_id, probe=True)
            b = _effects(session["scores"], PROBE_LAYER, window_id, probe=True)
            gap = max(abs(a[key] - b[key]) for key in a)
            maximum_probe_gap = max(maximum_probe_gap, gap)
            if gap > PROBE_TOLERANCE:
                affected = [layer for layer, (source, _) in complete.items() if source == tag]
                raise ValueError(
                    f"Shared layer-0 check differs by {gap:.6f} nats/token for session {tag[:8]}; "
                    f"rerun layers {affected} in a common GPU environment."
                )
    effects = {}
    for layer in range(n_layers):
        _, session = complete[layer]
        by_document = [_effects(session["scores"], layer, window_id) for window_id in ids]
        effects[layer] = {key: math.fsum(doc[key] for doc in by_document) / len(by_document)
                          for key in by_document[0]}

    save_csv(ws.root / "profiles.csv", ("layer", "s_w", "s_kv", "interaction"),
             [{"layer": layer, **values} for layer, values in effects.items()])
    cost = {"profile_export_rows": total_rows, "profile_evaluations": total_evaluations,
            "profile_elapsed_seconds": total_seconds,
            "profile_sessions_used": len(used_sessions), "profile_max_probe_gap": maximum_probe_gap,
            "profile_probe_tolerance": PROBE_TOLERANCE}
    return effects, cost
