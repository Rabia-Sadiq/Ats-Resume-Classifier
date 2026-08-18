"""Audit 108 CVs: dataset label vs structural parseability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import score_ats_features
from app.services.feature_extractor import extract_pdf_ats_features

from scripts.dataset_labels import (
    EXCLUDED_MISLABELS,
    structural_label_from_features,
    visual_label_from_filename,
)

VISUAL_HINTS = ("sidebar", "tabular", "picture", "split", "infographic")


def visual_label_from_name(name: str) -> str:
    return visual_label_from_filename(name)


def structural_label(features: dict) -> str:
    return structural_label_from_features(features)


def main() -> None:
    rows: list[dict] = []
    mislabeled: list[dict] = []

    for folder, dataset_label in [("ATS", "ATS"), ("Non-ATS", "Non-ATS")]:
        for pdf in sorted((ROOT / "108 CVs" / folder).glob("*.pdf")):
            if pdf.name in EXCLUDED_MISLABELS:
                continue
            features = extract_pdf_ats_features(pdf)
            result = score_ats_features(pdf, features=features)
            visual = visual_label_from_name(pdf.name)
            structural = structural_label(features)
            row = {
                "name": pdf.name,
                "dataset_label": dataset_label,
                "visual_filename_hint": visual,
                "structural_parseability": structural,
                "ats_score": result.ats_score,
                "pass_status": result.pass_status,
                "score_ceiling_applied": result.score_ceiling_applied,
                "has_layout_antipattern": features.get("has_layout_antipattern"),
                "has_implicit_table": features.get("has_implicit_table"),
                "has_bbox_multi_column": features.get("has_bbox_multi_column"),
                "column_count": features.get("column_count"),
                "has_sidebar": features.get("has_sidebar"),
                "has_table": features.get("has_table"),
                "image_count": features.get("image_count"),
            }
            rows.append(row)

            # Mislabel: dataset says Non-ATS but structure is clean single-column
            if dataset_label == "Non-ATS" and structural == "structural_ats" and result.ats_score >= 80:
                mislabeled.append(row)
            # Mislabel: dataset says ATS but structure has antipatterns
            if dataset_label == "ATS" and structural == "structural_non_ats" and visual == "visual_neutral":
                mislabeled.append({**row, "note": "ats_label_but_structural_antipattern"})

    out = ROOT / "eval_results" / "108_label_audit.json"
    out.write_text(
        json.dumps(
            {
                "summary": {
                    "total": len(rows),
                    "potential_mislabels": len(mislabeled),
                    "structural_ats_count": sum(1 for r in rows if r["structural_parseability"] == "structural_ats"),
                    "structural_non_ats_count": sum(
                        1 for r in rows if r["structural_parseability"] == "structural_non_ats"
                    ),
                },
                "potential_mislabels": mislabeled,
                "all": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Audited {len(rows)} PDFs")
    print(f"Potential mislabels: {len(mislabeled)}")
    print("Examples:")
    for r in mislabeled[:8]:
        print(
            f"  {r['name']}: dataset={r['dataset_label']} "
            f"structural={r['structural_parseability']} score={r['ats_score']}"
        )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
