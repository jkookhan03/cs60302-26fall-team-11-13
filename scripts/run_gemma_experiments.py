"""Run the Gemma fit gate, full locked experiment, or GPU-free score audit."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gemma_experiment import GemmaExperiment, INPUT_FORMATS, MODEL_SPECS, audit
from src.records import PauseRun, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run", "audit"))
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-format", choices=INPUT_FORMATS, default="no-bos",
                        help="Prepend the loaded model's BOS while retaining the original 768 targets")
    parser.add_argument("--max-minutes", type=float, default=0,
                        help="Checkpoint and pause after this many experiment minutes; zero has no cap")
    args = parser.parse_args()
    root = args.output or Path("results") / ("gemma-bos" if args.input_format == "bos" else "gemma") / args.model
    if args.command == "audit":
        report = audit(root)
    else:
        started = monotonic()
        try:
            experiment = GemmaExperiment(root, args.model, input_format=args.input_format)
        except Exception as exc:
            report = {
                "status": "failed", "stage": "initialization", "model": MODEL_SPECS[args.model],
                "input_format": args.input_format,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": monotonic() - started,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
            save_json(root / "initialization-failure.json", report)
            print(json.dumps(report, indent=2), flush=True)
            return 2
        if args.command == "preflight":
            report = experiment.preflight()
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "passed" else 2
        try:
            report = experiment.run(args.max_minutes)
        except PauseRun as exc:
            print(str(exc), flush=True)
            return 3
    print(json.dumps({"model": report["model"], "scores": report["scores"],
                      "contrasts": report["contrasts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
