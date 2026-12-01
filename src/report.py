"""Write evaluation tables and presentation figures from measured test scores."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from .records import save_csv, save_json


SUMMARY_FIELDS = ("protocol_id", "condition", "nll_nats_per_token", "validation_nll_nats_per_token",
                  "n_documents", "n_tokens", "w_bits", "kv_bits", "w_changed_layers", "kv_changed_layers")
CONTRAST_FIELDS = (
    "protocol_id", "contrast", "estimate_nats_per_token", "ci95_low_nats_per_token",
    "ci95_high_nats_per_token", "same_policy",
)
_INK = "#163243"
_BLUE = "#196986"
_GREEN = "#147568"
_GRAY = "#697985"
_GRID = "#dce5e9"


def _plot(path: Path, title: str, scores: dict, score_labels: list[tuple[str, str]],
          contrasts: dict, contrast_labels: list[tuple[str, str]]) -> None:
    # Import plotting only in the final stage. The Agg canvas also works in a headless Colab.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import ScalarFormatter

    figure = Figure(figsize=(11, 4.2), dpi=165, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    scores_axis, contrast_axis = figure.subplots(ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})
    figure.suptitle(title, color=_INK, fontweight="bold", fontsize=15)

    reference_key, reference_label = score_labels[0]
    reference_nll = scores[reference_key]["nll"]
    for position, (key, _) in enumerate(score_labels):
        difference = scores[key]["nll"] - reference_nll
        color = _GRAY if position == 0 else _BLUE
        scores_axis.hlines(position, 0, difference, color=color, alpha=0.35, linewidth=2)
        scores_axis.scatter(difference, position, color=color, s=45, zorder=3)
    scores_axis.set_yticks(range(len(score_labels)), [label for _, label in score_labels])
    scores_axis.set_title("Test NLL relative to the reference", loc="left", fontsize=11, pad=12)
    scores_axis.set_xlabel(f"NLL difference vs {reference_label} (nats/token)")
    scores_axis.set_ylim(len(score_labels) - 0.45, -0.55)

    for position, (key, _) in enumerate(contrast_labels):
        contrast = contrasts[key]
        contrast_axis.hlines(position, contrast["low"], contrast["high"], color=_GREEN, linewidth=2)
        contrast_axis.scatter(
            [contrast["low"], contrast["high"]], [position, position],
            marker="|", color=_GREEN, s=75, zorder=3,
        )
        contrast_axis.scatter(contrast["estimate"], position, color=_GREEN, s=48, zorder=4)
    contrast_axis.set_yticks(range(len(contrast_labels)), [label for _, label in contrast_labels])
    contrast_axis.set_title("Paired document contrasts", loc="left", fontsize=11, pad=12)
    contrast_axis.set_xlabel("Estimate and 95% CI (nats/token)")
    contrast_axis.set_ylim(len(contrast_labels) - 0.45, -0.55)

    for axis in (scores_axis, contrast_axis):
        axis.axvline(0, color=_GRAY, linewidth=0.9, zorder=1)
        axis.grid(axis="x", color=_GRID, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.margins(x=0.12)
        axis.tick_params(axis="both", which="both", length=0, labelsize=9, colors=_INK, pad=5)
        axis.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        axis.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        axis.xaxis.get_offset_text().set_fontsize(8)
        for spine in axis.spines.values():
            spine.set_visible(False)

    handle = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False, mode="wb")
    temporary = Path(handle.name)
    try:
        with handle:
            figure.savefig(handle, format="png", facecolor="white")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_report(root: Path, results: dict) -> None:
    """Export the final report, writing the complete JSON after tables and figures."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    protocol_id = results["protocol_id"]
    scores = results["scores"]
    contrasts = results["contrasts"]
    score_rows = [
        {
            "protocol_id": protocol_id,
            "condition": label,
            "nll_nats_per_token": entry["nll"],
            "validation_nll_nats_per_token": entry.get("validation_nll", ""),
            "n_documents": entry["n_documents"],
            "n_tokens": entry["n_tokens"],
            "w_bits": " ".join(map(str, entry["policy"]["w"])),
            "kv_bits": " ".join(map(str, entry["policy"]["kv"])),
            "w_changed_layers": " ".join(map(str, entry.get("w_changed_layers", []))),
            "kv_changed_layers": " ".join(map(str, entry.get("kv_changed_layers", []))),
        }
        for label, entry in scores.items()
    ]
    contrast_rows = [
        {
            "protocol_id": protocol_id,
            "contrast": label,
            "estimate_nats_per_token": entry["estimate"],
            "ci95_low_nats_per_token": entry["low"],
            "ci95_high_nats_per_token": entry["high"],
            "same_policy": entry["same_policy"],
        }
        for label, entry in contrasts.items()
    ]
    save_csv(root / "summary.csv", SUMMARY_FIELDS, score_rows)
    save_csv(root / "contrasts.csv", CONTRAST_FIELDS, contrast_rows)

    if results["mode"] == "uniform_A_only":
        title_a = "Experiment A    Uniform 4-bit W and KV"
        conditions_a = [
            ("fp16", "FP16"), ("w4_only", "W only"), ("kv4_only", "KV only"), ("all4", "W + KV"),
        ]
    else:
        title_a = "Experiment A    W and KV interaction"
        conditions_a = [
            ("fp16", "FP16"), ("w_only", "W only"), ("kv_only", "KV only"), ("independent", "W + KV"),
        ]
    _plot(root / "experiment_A.png", title_a, scores, conditions_a, contrasts,
          [("interaction_A", "W × KV interaction")])

    if "gain_B" in contrasts:
        _plot(
            root / "experiment_B.png", "Experiment B    Allocation under the same memory budgets",
            scores, [("independent", "Independent"), ("sensitivity", "Sensitivity"),
                     ("interaction", "Interaction-aware")],
            contrasts, [("gain_B", "Gain vs sensitivity"),
                        ("gain_B_vs_independent", "Gain vs independent"),
                        ("gain_sensitivity_vs_independent", "Sensitivity vs independent")],
        )

    if "gain_C" in contrasts:
        _plot(
            root / "experiment_C.png", "Experiment C    Formula and LLM proposals",
            scores, [("formula_c", "Formula"), ("llm_c", "LLM proposal")],
            contrasts, [("gain_C", "Gain vs formula")],
        )

    save_json(root / "results.json", results)


def restore_report(root, results):
    expected = ["summary.csv", "contrasts.csv", "experiment_A.png"]
    if "gain_B" in results["contrasts"]:
        expected.append("experiment_B.png")
    if "gain_C" in results["contrasts"]:
        expected.append("experiment_C.png")
    if any(not (root / name).exists() for name in expected):
        write_report(root, results)
