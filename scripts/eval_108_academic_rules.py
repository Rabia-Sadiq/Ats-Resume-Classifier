"""Evaluate 108 CVs against authenticated academic/enterprise ATS rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.academic_ats_rules import academic_result_to_pred, evaluate_academic_ats_rules


def confusion(results: list[tuple[str, str]]) -> dict:
    matrix = {"ATS": {"ATS": 0, "Non-ATS": 0}, "Non-ATS": {"ATS": 0, "Non-ATS": 0}}
    for true_label, pred_label in results:
        matrix[true_label][pred_label] += 1
    tp, fn = matrix["ATS"]["ATS"], matrix["ATS"]["Non-ATS"]
    fp, tn = matrix["Non-ATS"]["ATS"], matrix["Non-ATS"]["Non-ATS"]
    n = tp + fn + fp + tn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "matrix": matrix,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    pairs: list[tuple[Path, str]] = [
        *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),
        *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),
    ]

    binary: list[tuple[str, str]] = []
    rows: list[dict] = []
    rule_fail_counts: dict[str, int] = {}

    print(f"108 CVs parseability evaluation (n={len(pairs)})\n")
    print("Binary gates: see app/services/ats_standards.py SOURCE_REFERENCES\n")

    for pdf, true_label in pairs:
        result = evaluate_academic_ats_rules(pdf)
        pred = academic_result_to_pred(result)
        binary.append((true_label, pred))
        agrees = true_label == pred
        for rule in result.failed_rules:
            rule_fail_counts[rule] = rule_fail_counts.get(rule, 0) + 1
        rows.append(
            {
                "name": pdf.name,
                "true_label": true_label,
                "pred_label": pred,
                "agrees_with_ground_truth": agrees,
                "is_ats_compliant": result.is_ats_compliant,
                "failed_rules": result.failed_rules,
                "not_evaluated_rules": result.not_evaluated_rules,
                "rule_details": {k: v.as_dict() for k, v in result.rules.items()},
            }
        )

    cm = confusion(binary)
    agrees_n = sum(1 for r in rows if r["agrees_with_ground_truth"])
    mismatches = [r for r in rows if not r["agrees_with_ground_truth"]]

    print("=== Confusion Matrix (true \\ pred) ===")
    m = cm["matrix"]
    print(f"{'':14s} {'Pred ATS':>10s} {'Pred Non-ATS':>14s}")
    print(f"{'True ATS':14s} {m['ATS']['ATS']:10d} {m['ATS']['Non-ATS']:14d}")
    print(f"{'True Non-ATS':14s} {m['Non-ATS']['ATS']:10d} {m['Non-ATS']['Non-ATS']:14d}")
    print(
        f"\naccuracy={cm['accuracy']:.1%}  precision={cm['precision']:.1%}  "
        f"recall={cm['recall']:.1%}  f1={cm['f1']:.3f}"
    )
    print(f"Ground-truth agreement: {agrees_n}/{cm['n']} ({agrees_n / cm['n']:.1%})")
    print(f"FN={cm['fn']}  FP={cm['fp']}")
    print(f"\nTop failed rules (all CVs): {dict(sorted(rule_fail_counts.items(), key=lambda x: -x[1]))}")

    print(f"\n=== Mismatches ({len(mismatches)}) ===")
    for r in mismatches[:25]:
        print(
            f"  {r['name']}: true={r['true_label']} pred={r['pred_label']} "
            f"failed={r['failed_rules']}"
        )
    if len(mismatches) > 25:
        print(f"  ... and {len(mismatches) - 25} more")

    out = ROOT / "eval_results" / "108_cvs_academic_rules.json"
    out.write_text(
        json.dumps(
            {
                "confusion_matrix": cm,
                "ground_truth_agreement_pct": round(100 * agrees_n / cm["n"], 1),
                "rule_fail_counts": rule_fail_counts,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
