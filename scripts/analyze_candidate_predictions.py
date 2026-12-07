"""Compare archived train-profile predictions with held-out validation losses."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation import Policy, rank_candidates


def surrogate(policy, effects):
    sensitivity = math.fsum(
        effects[i][column]
        for bits, column in ((policy.w, "s_w"), (policy.kv, "s_kv"))
        for i, bit in enumerate(bits) if bit == 8
    )
    interaction = math.fsum(
        effects[i]["interaction"] for i in effects
        if policy.w[i] == policy.kv[i] == 8
    )
    return sensitivity, interaction


def analyze():
    audit = ROOT / "docs/assets/final-results/audit"
    with (audit / "layer-effects.csv").open(newline="") as handle:
        effects = {
            int(row["layer"]): {key: float(row[key]) for key in ("s_w", "s_kv", "interaction")}
            for row in csv.DictReader(handle)
        }
    lock = json.loads((audit / "run-ab/core-policy-lock.json").read_text())
    independent, sensitivity, interaction = rank_candidates(effects)
    if independent != Policy.from_json(lock["policies"]["independent"]):
        raise ValueError("Profile-derived independent allocation differs from the archive.")
    groups = {"sensitivity": sensitivity, "interaction": interaction}
    base_s, base_i = surrogate(independent, effects)
    base_nll = lock["validation_nll"][independent.key]
    rows = []
    for group, candidates in groups.items():
        if [p.to_json() for p in candidates] != lock["candidates"][group]:
            raise ValueError(f"Profile-derived {group} candidates differ from the archive.")
        for rank, policy in enumerate(candidates, 1):
            score_s, score_i = surrogate(policy, effects)
            delta_s, delta_i = score_s - base_s, score_i - base_i
            actual = lock["validation_nll"][policy.key] - base_nll
            rows.append({
                "candidate": f"{group[0].upper()}{rank}", "group": group, "rank": rank,
                "policy": policy.key,
                "sensitivity_prediction": delta_s,
                "interaction_correction": delta_i,
                "joint_prediction": math.fsum((delta_s, delta_i)),
                "validation_delta": actual,
                "validation_nll": lock["validation_nll"][policy.key],
                "independent_validation_nll": base_nll,
            })
    return rows


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.25
    for offset, key, label in (
        (-width, "sensitivity_prediction", "Sensitivity prediction (train)"),
        (0, "joint_prediction", "With interaction (train)"),
        (width, "validation_delta", "Measured change (validation)"),
    ):
        ax.bar([i + offset for i in range(len(rows))], [r[key] for r in rows],
               width, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(rows)), [r["candidate"] for r in rows])
    ax.set_ylabel("NLL change relative to independent (nats/token)")
    ax.set_xlabel("S: sensitivity shortlist; I: interaction shortlist; number: original rank")
    ax.set_title("Archived candidate predictions versus validation\nNegative change is better")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/candidate_analysis")
    parser.add_argument("--plot", action="store_true", help="Also save a PNG; requires matplotlib.")
    args = parser.parse_args()
    rows = analyze()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "candidate_predictions.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Changes relative to independent; negative = better. Units: nats/token.")
    print(f"{'Candidate':<12} {'Sensitivity':>12} {'Interaction':>12} {'Joint':>12} {'Validation':>12}")
    for row in rows:
        values = [row[k] for k in ("sensitivity_prediction", "interaction_correction",
                                  "joint_prediction", "validation_delta")]
        print(f"{row['candidate']:<12}" + "".join(f" {value:>+12.6f}" for value in values))
    print("Predictions use all-4-bit train profiles; observations use mixed-policy validation.")
    print("This comparison does not isolate background changes from dataset differences.")
    print(f"Saved: {output}")
    if args.plot:
        figure = args.output_dir / "candidate_predictions.png"
        plot(rows, figure)
        print(f"Saved: {figure}")


if __name__ == "__main__":
    main()
