"""Recompute the archived 7B results using the standard library; no GPU/network."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.allocation import Policy, best_policy, paired_ci, rank_candidates
from src.layer_profile import complete_layers, load_sessions, _effects
from src.records import digest

ARCHIVE = ROOT / "docs/assets/qwen7b-results"


def read(path):
    return json.loads(path.read_text())


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11):
        raise ValueError(f"Mismatch: recomputed {a}, archived {b}")


def score_table(path, protocol):
    rows = list(csv.DictReader(path.open(newline="")))
    index = {}
    for row in rows:
        key = (row["policy"], row["window_id"])
        assert key not in index and int(row["n_tokens"]) == 768
        assert row.get("protocol_id", row.get("run_id")) == protocol
        value = float(row["nll_sum"]) / 768
        assert math.isfinite(value) and value >= 0
        index[key] = value
    return index


def contrast(left, right, record):
    values = [a-b for a,b in zip(left,right)]
    close(math.fsum(values)/len(values), record["estimate"])
    lo,hi = paired_ci(values)
    close(lo,record["low"])
    close(hi,record["high"])


def main():
    base = ARCHIVE / "qwen7b_fresh"
    follow = ARCHIVE / "qwen7b_followups"
    config = read(base / "run-config.json")
    protocol = digest(config)
    core = read(base / "policies.json")
    plan = read(base / "search_plan.json")
    done = read(base / "test_completed.json")
    start = read(base / "test_started.json")
    assert core["protocol_id"] == done["protocol_id"] == protocol
    assert digest(plan) == core["search_plan_id"]
    assert digest(start) == done["test_input_id"]
    assert start["input_locks"]["B"] == digest(core)
    for name, expected in config["source_hashes"].items():
        assert hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() == expected, name
    for name, field in [("run_qwen7b.py", "runner_sha256"), ("run_interaction_diagnostic.py", "diagnostic_runner_sha256")]:
        assert hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == config[field]
    windows = {}
    for split, count in config["counts"].items():
        w = read(base / f"windows_{split}.json")
        assert w["protocol_id"] == protocol and digest(w["windows"]) == w["windows_digest"]
        assert len(w["windows"]) == count
        assert len({x["document_id"] for x in w["windows"]}) == count
        assert all(len(x["tokens"]) == 1024 for x in w["windows"])
        windows[split] = w["windows"]
    ws = SimpleNamespace(root=base, protocol_id=protocol, windows=lambda split: windows[split])
    all_layers = {}
    for runner in range(1,5):
        rows = list(csv.DictReader((base / f"profile_{runner:02d}.csv").open()))
        complete = complete_layers(ws,runner,load_sessions(ws,runner,rows))
        assert len(complete) == 7
        all_layers.update(complete)
    for layer, (_, session) in all_layers.items():
        docs = [_effects(session["scores"],layer,w["id"]) for w in windows["train"]]
        for key in ("s_w","s_kv","interaction"):
            close(math.fsum(d[key] for d in docs)/len(docs), plan["effects"][str(layer)][key])
    independent, sensitivity, interaction = rank_candidates({int(k):v for k,v in plan["effects"].items()})
    assert independent.to_json() == core["policies"]["independent"]
    sig = done["cache_signature"]
    validation = score_table(base / f"scores/validation_{sig}.csv",protocol)
    test = score_table(base / f"scores/test_{sig}.csv",protocol)
    assert len(test) == 192 and len(validation) == 176
    union = {independent,*sensitivity,*interaction}
    means = {p:math.fsum(validation[(p.key,w["id"])] for w in windows["validation"])/16 for p in union}
    for p,mean in means.items():
        close(mean,core["validation_nll"][p.key])
    for name,candidates in [("sensitivity",sensitivity),("interaction",interaction)]:
        assert [p.to_json() for p in candidates] == core["candidates"][name]
        assert best_policy(independent,candidates,means).to_json() == core["policies"][name]
    report = read(base / f"results/main/{sig}/results.json")
    values = {}
    for name,entry in report["scores"].items():
        p = Policy.from_json(entry["policy"])
        values[name] = [test[(p.key,w["id"])] for w in windows["test"]]
        close(math.fsum(values[name])/32,entry["nll"])
    a = [x-w-k+f for x,w,k,f in zip(values["independent"],values["w_only"],values["kv_only"],values["fp16"])]
    contrast(a,[0]*32,report["contrasts"]["interaction_A"])
    for name,l,r in [("gain_B","sensitivity","interaction"),("gain_B_vs_independent","independent","interaction"),
                     ("gain_sensitivity_vs_independent","independent","sensitivity")]:
        contrast(values[l],values[r],report["contrasts"][name])
    follow_config = read(follow / "run-config.json")
    follow_id = digest(follow_config)
    assert follow_config["base_protocol_id"] == protocol
    for name,expected in follow_config["base_files_sha256"].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected,name
    assert hashlib.sha256((ROOT / "scripts/run_qwen7b_followups.py").read_bytes()).hexdigest() == follow_config["runner_sha256"]
    fresh = read(follow / "fresh_windows.json")
    assert fresh["run_id"] == follow_id and digest(fresh["windows"]) == fresh["windows_digest"]
    assert len(fresh["windows"]) == 32
    assert not ({w["document_id"] for w in fresh["windows"]} & {w["document_id"] for w in windows["train"]})
    scores = score_table(follow / "scores/fresh.csv",follow_id)
    assert len(scores) == 96
    lock = read(follow / "ablations-lock.json")
    assert digest(lock) == fresh["policy_lock_id"]
    chosen = min(interaction,key=lambda p:(means[p],p.w,p.kv))
    assert chosen.to_json() == lock["run10"]["candidates_only"] == lock["run10"]["formula_only"]
    for stage in ("run09","run10"):
        r = read(follow / stage / "results.json")
        assert r["run_id"] == follow_id
        vals = {}
        for name,entry in r["scores"].items():
            assert entry["policy"] == lock[stage][name]
            p = Policy.from_json(entry["policy"])
            vals[name] = [scores[(p.key,w["id"])] for w in fresh["windows"]]
            close(math.fsum(vals[name])/32,entry["nll"])
        for d in r["contrasts"].values():
            contrast(vals[d["left"]],vals[d["right"]],d)
            assert d["same_policy"] == (r["scores"][d["left"]]["policy"] == r["scores"][d["right"]]["policy"])
    assert not (follow / "c-response.json").exists() and not (follow / "experiment_c/results.json").exists()
    print("Verified 7B profiles, candidate choices, A/B means and CIs, and run09/run10 means and CIs.")
    print("192 original test scores; 96 shared fresh scores. Optional C: prompt prepared, not executed.")


if __name__ == "__main__":
    main()
