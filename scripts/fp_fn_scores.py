"""List ats_score for all false positives and false negatives on 108 CVs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import parse_result_to_pred, score_ats_features
from app.services.feature_extractor import extract_pdf_ats_features

from scripts.dataset_labels import EXCLUDED_MISLABELS

pairs = [
    *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),
    *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),
]
pairs = [(p, label) for p, label in pairs if p.name not in EXCLUDED_MISLABELS]

fn: list[dict] = []
fp: list[dict] = []

for pdf, true_label in pairs:
    features = extract_pdf_ats_features(pdf)
    result = score_ats_features(pdf, features=features)
    pred = parse_result_to_pred(result)
    row = {
        "name": pdf.name,
        "true_label": true_label,
        "pred_label": pred,
        "ats_score": result.ats_score,
        "pass_status": result.pass_status,
        "category_scores": {k: v.bucket_score for k, v in result.category_scores.items()},
        "failed_rules": [t.rule for t in result.failed_rules],
    }
    if true_label == "ATS" and pred == "Non-ATS":
        fn.append(row)
    elif true_label == "Non-ATS" and pred == "ATS":
        fp.append(row)

fn.sort(key=lambda x: -x["ats_score"])
fp.sort(key=lambda x: -x["ats_score"])

out = ROOT / "eval_results" / "108_fp_fn_scores.json"
out.write_text(json.dumps({"false_negatives": fn, "false_positives": fp}, indent=2), encoding="utf-8")

print(f"FALSE NEGATIVES ({len(fn)}) — true ATS, predicted Non-ATS")
print(f"{'Score':>5}  File")
print("-" * 60)
for r in fn:
    print(f"{r['ats_score']:5d}  {r['name']}")

print()
print(f"FALSE POSITIVES ({len(fp)}) — true Non-ATS, predicted ATS")
print(f"{'Score':>5}  File")
print("-" * 60)
for r in fp:
    print(f"{r['ats_score']:5d}  {r['name']}")

if fn:
    scores = [r["ats_score"] for r in fn]
    print(f"\nFN score range: {min(scores)}–{max(scores)}  avg: {sum(scores)/len(scores):.1f}")
if fp:
    scores = [r["ats_score"] for r in fp]
    print(f"FP score range: {min(scores)}–{max(scores)}  avg: {sum(scores)/len(scores):.1f}")

print(f"\nSaved {out}")
