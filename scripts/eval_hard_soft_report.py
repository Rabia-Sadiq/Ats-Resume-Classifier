"""
Evaluate 108-CV benchmark: hard/soft parseability model vs legacy baselines.

Outputs eval_results/hard_soft_comparison.json and prints a summary table.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import parse_result_to_pred, score_ats_features
from app.services.feature_extractor import extract_pdf_ats_features
from app.services.parseability_scorer import evaluate_parseability
from app.services.weighted_ats_scorer import evaluate_weighted_ats
from scripts.dataset_labels import EXCLUDED_MISLABELS


def _cm(results: list[tuple[str, str]]) -> dict:
    tp = tn = fp = fn = 0
    for true, pred in results:
        if true == "ATS" and pred == "ATS":
            tp += 1
        elif true == "Non-ATS" and pred == "Non-ATS":
            tn += 1
        elif true == "Non-ATS" and pred == "ATS":
            fp += 1
        else:
            fn += 1
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    return {
        "matrix": {"ATS": {"ATS": tp, "Non-ATS": fn}, "Non-ATS": {"ATS": fp, "Non-ATS": tn}},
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


def _strict_and_pred(features: dict, spans_path: Path) -> str:
    """Simulate pre-refactor strict AND-of-all-gates using stored academic rules pattern."""
    from app.services.pdf_spans import extract_pdf_spans

    # Re-evaluate with all gates treated as hard (legacy behavior)
    from app.services import parseability_scorer as ps

    spans, _ = extract_pdf_spans(spans_path)
    gates = [
        ps._gate_file_format(features),
        ps._gate_layout(features),
        ps._gate_visuals(features),
        ps._gate_contact(features, spans),
        ps._gate_fonts(spans),
        ps._gate_margins(features),
        ps._gate_headings(features),
        ps._gate_bullets(features),
        ps._gate_anti_spam(spans),
    ]
    # Legacy: any gate with passed=False fails (including soft gates' passed flag)
    failed = [g for g in gates if not g.passed]
    return "ATS" if not failed else "Non-ATS"


def main() -> None:
    pairs = [
        *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),
        *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),
    ]
    pairs = [(p, label) for p, label in pairs if p.name not in EXCLUDED_MISLABELS]

    weighted: list[tuple[str, str]] = []
    strict: list[tuple[str, str]] = []
    hard_soft: list[tuple[str, str]] = []
    hard_fail_counts: dict[str, int] = defaultdict(int)
    soft_scores: dict[str, list[float]] = defaultdict(list)
    confidences: list[float] = []

    for pdf, label in pairs:
        features = extract_pdf_ats_features(pdf)
        w = evaluate_weighted_ats(pdf, features=features)
        weighted.append((label, "ATS" if w.ats_score >= 70 else "Non-ATS"))

        parse = evaluate_parseability(pdf, features=features)
        pred = parse_result_to_pred(score_ats_features(pdf, features=features))
        hard_soft.append((label, pred))
        confidences.append(parse.structural_confidence)
        for gid in parse.failed_hard_gate_ids:
            hard_fail_counts[gid] += 1
        for gid, sc in parse.soft_gate_scores.items():
            soft_scores[gid].append(sc)

        strict.append((label, _strict_and_pred(features, pdf)))

    cm_weighted = _cm(weighted)
    cm_strict = _cm(strict)
    cm_new = _cm(hard_soft)

    soft_distributions = {
        gid: {
            "mean": round(mean(scores), 3),
            "min": round(min(scores), 3),
            "max": round(max(scores), 3),
        }
        for gid, scores in sorted(soft_scores.items())
    }

    report = {
        "comparison": {
            "weighted_model_score_gte_70": cm_weighted,
            "strict_binary_and_legacy": cm_strict,
            "hard_soft_model": cm_new,
        },
        "hard_soft_detail": {
            "mean_structural_confidence": round(mean(confidences), 3) if confidences else 0,
            "hard_fail_counts": dict(hard_fail_counts),
            "soft_score_distributions": soft_distributions,
        },
    }

    out = ROOT / "eval_results" / "hard_soft_comparison.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== 108-CV Model Comparison ===\n")
    print(f"{'Model':<28} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}  FN  FP")
    for name, cm in [
        ("Weighted (score>=70)", cm_weighted),
        ("Strict binary-AND", cm_strict),
        ("Hard/soft (new)", cm_new),
    ]:
        print(
            f"{name:<28} {cm['accuracy']:>6.3f} {cm['precision']:>6.3f} "
            f"{cm['recall']:>6.3f} {cm['f1']:>6.3f}  {cm['fn']:>2}  {cm['fp']:>2}"
        )
    print(f"\nTrue-ATS recall (new model): {cm_new['recall']:.1%}")
    print(f"Hard gate fail counts: {dict(hard_fail_counts)}")
    print(f"Soft score means: { {k: v['mean'] for k, v in soft_distributions.items()} }")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
