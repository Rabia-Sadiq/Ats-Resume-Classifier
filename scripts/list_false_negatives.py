"""List true ATS resumes predicted as Non-ATS with rule status."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import parse_result_to_pred, score_ats_features, summarize_failed_checks
from app.services.feature_extractor import extract_pdf_ats_features
from scripts.eval_four_matrices import ARCHIVE_LABELS

DATASETS: dict[str, list[Path]] = {
    "SmartHR": sorted((ROOT / "SmartHR" / "ATS_50").glob("*.pdf")),
    "HuggingFace": sorted((ROOT / "HuggingFace-Resume-PDFs" / "ATS").glob("*.pdf")),
    "108 CVs": sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf")),
    "Archive": [
        ROOT / "archive" / "converted_pdf" / f"{stem}.pdf"
        for stem, label in ARCHIVE_LABELS.items()
        if label == "ATS" and (ROOT / "archive" / "converted_pdf" / f"{stem}.pdf").exists()
    ],
}


def main() -> None:
    misses: list[dict] = []
    for dataset, pdfs in DATASETS.items():
        for pdf in pdfs:
            try:
                features = extract_pdf_ats_features(pdf)
                result = score_ats_features(pdf, features=features)
                pred = parse_result_to_pred(result)
                if pred == "Non-ATS":
                    misses.append(
                        {
                            "dataset": dataset,
                            "name": pdf.name,
                            "is_ats_parseable": result.is_ats_parseable,
                            "parsing_status": result.parsing_status,
                            "failed_rules": summarize_failed_checks(result),
                            "not_evaluated_rules": result.not_evaluated_rules,
                        }
                    )
            except Exception as exc:
                misses.append({"dataset": dataset, "name": pdf.name, "error": str(exc)})

    misses.sort(key=lambda row: (row.get("dataset", ""), row.get("parsing_status", "")))
    out = ROOT / "eval_results" / "true_ats_predicted_non_ats.json"
    out.write_text(json.dumps(misses, indent=2), encoding="utf-8")

    print(f"True ATS predicted as Non-ATS: {len([m for m in misses if 'error' not in m])}\n")
    for row in misses:
        if "error" in row:
            print(f"[{row['dataset']}] {row['name']}  ERROR: {row['error']}")
            continue
        print(
            f"[{row['dataset']}] {row['name']}\n"
            f"  status={row['parsing_status']}  failed={row['failed_rules']}"
        )

    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
