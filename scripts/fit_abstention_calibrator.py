#!/usr/bin/env python3
"""Fit the grounded-mode abstention gate on labelled questions.

Input is JSONL, one object per line: ``{"question": str, "answerable": bool}``,
optionally ``doc_id``. A row may carry a precomputed ``score`` instead, in which
case no retrieval is run. Questions must be a development set, separate from any
set used to report results.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.calibration import (  # noqa: E402
    CalibrationExample,
    HistogramCalibrator,
    optimize_abstention_threshold,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--owner-id", default="default_user")
    parser.add_argument("--incorrect-cost", type=float, default=1.0)
    parser.add_argument("--abstention-cost", type=float, default=0.2)
    parser.add_argument("--holdout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    examples = []
    for row in rows:
        if not isinstance(row.get("answerable"), bool):
            raise SystemExit("every row needs a boolean 'answerable'.")
        score = row.get("score")
        if score is None:
            from tools.adaptive_rag_tool import search_uploaded_docs_adaptive

            result = search_uploaded_docs_adaptive(
                row["question"], owner_id=args.owner_id, doc_id=row.get("doc_id")
            )
            score = result.final_signals.sufficiency
        examples.append(CalibrationExample(score, row["answerable"]))
    if len({item.correct for item in examples}) < 2:
        raise SystemExit("need both answerable and unanswerable questions.")

    random.Random(args.seed).shuffle(examples)
    held = max(1, int(len(examples) * args.holdout))
    held_out, fitted = examples[:held], examples[held:]
    calibrator = HistogramCalibrator().fit(fitted)

    def calibrated(values):
        return [CalibrationExample(calibrator.predict(v.confidence), v.correct) for v in values]

    decision = optimize_abstention_threshold(
        calibrated(fitted),
        incorrect_answer_cost=args.incorrect_cost,
        abstention_cost=args.abstention_cost,
    )
    threshold = min(decision.threshold, 1.0000001)
    accepted = [v for v in calibrated(held_out) if v.confidence >= threshold]
    report = {
        "fit_count": len(fitted),
        "holdout_count": len(held_out),
        "holdout_coverage": len(accepted) / len(held_out),
        "holdout_unanswerable_among_accepted": (
            sum(not v.correct for v in accepted) / len(accepted) if accepted else None
        ),
    }
    Path(args.output).write_text(
        json.dumps(
            {
                "schema": "rigorousrag-abstention-calibration/v1",
                "threshold": threshold,
                "calibrator": calibrator.to_dict(),
                "report": report,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
