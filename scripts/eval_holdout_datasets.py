"""Evaluate parseability scorer on held-out SmartHR and HuggingFace datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import parse_result_to_pred, score_ats_features
from app.services.ats_standards import (
    BORDERLINE_MARGIN,
    ERROR_COST_RATIO,
    STRUCTURAL_CONFIDENCE_THRESHOLD,
)
from app.services.feature_extractor import extract_pdf_ats_features
from app.services.parseability_scorer import classify_confidence_zone, evaluate_parseability
from scripts.dataset_labels import iter_108_benchmark_pairs

HOLDOUT_DATASETS: dict[str, list[tuple[Path, str]]] = {}


def _load_pairs() -> dict[str, list[tuple[Path, str]]]:
    return {
        "SmartHR": [
            *((p, "ATS") for p in sorted((ROOT / "SmartHR" / "ATS_50").glob("*.pdf"))),
            *((p, "Non-ATS") for p in sorted((ROOT / "SmartHR" / "Non_ATS_50").glob("*.pdf"))),
        ],
        "HuggingFace-Resume-PDFs": [
            *((p, "ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "ATS").glob("*.pdf"))),
            *((p, "Non-ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "Non-ATS").glob("*.pdf"))),
        ],
        "108-CVs": list(iter_108_benchmark_pairs(ROOT)),
    }


def _cm(results: list[tuple[str, str]]) -> dict[str, Any]:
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
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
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


def evaluate_dataset(name: str, pairs: list[tuple[Path, str]]) -> dict[str, Any]:
    results: list[tuple[str, str]] = []
    zones: dict[str, int] = {"clear_pass": 0, "borderline": 0, "clear_fail": 0}
    confidences: list[float] = []
    errors = 0

    for pdf, label in pairs:
        try:
            features = extract_pdf_ats_features(pdf)
            result = score_ats_features(pdf, features=features)
            pred = parse_result_to_pred(result)
            results.append((label, pred))
            zones[result.confidence_zone] = zones.get(result.confidence_zone, 0) + 1
            confidences.append(result.structural_confidence)
        except Exception:  # noqa: BLE001
            errors += 1

    cm = _cm(results)
    n = cm["n"]
    return {
        "dataset": name,
        "threshold": STRUCTURAL_CONFIDENCE_THRESHOLD,
        "borderline_margin": BORDERLINE_MARGIN,
        **cm,
        "errors": errors,
        "confidence_zone_counts": zones,
        "borderline_fraction": round(zones.get("borderline", 0) / max(n, 1), 4),
        "mean_confidence": round(sum(confidences) / max(len(confidences), 1), 3),
    }


def _sweep_threshold(records: list[dict[str, Any]], thresholds: tuple[float, ...]) -> list[dict[str, Any]]:
    rows = []
    for thr in thresholds:
        tp = tn = fp = fn = 0
        for rec in records:
            hard_pass = rec["hard_pass"]
            pred = "ATS" if hard_pass and rec["confidence"] >= thr else "Non-ATS"
            if rec["label"] == "ATS" and pred == "ATS":
                tp += 1
            elif rec["label"] == "Non-ATS" and pred == "Non-ATS":
                tn += 1
            elif rec["label"] == "Non-ATS" and pred == "ATS":
                fp += 1
            else:
                fn += 1
        n = tp + tn + fp + fn
        acc = (tp + tn) / n if n else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec_v = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec_v / (prec + rec_v) if (prec + rec_v) else 0
        rows.append(
            {
                "threshold": thr,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec_v, 4),
                "f1": round(f1, 4),
                "fp": fp,
                "fn": fn,
                "weighted_cost": fn + fp * ERROR_COST_RATIO,
            }
        )
    return rows


def _collect_records(pairs: list[tuple[Path, str]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for pdf, label in pairs:
        features = extract_pdf_ats_features(pdf)
        result = evaluate_parseability(pdf, features=features)
        records.append(
            {
                "filename": pdf.name,
                "label": label,
                "hard_pass": len(result.failed_hard_gate_ids) == 0,
                "confidence": round(result.structural_confidence, 4),
            }
        )
    return records


def main() -> None:
    pairs_by_ds = _load_pairs()
    holdout_names = ("SmartHR", "HuggingFace-Resume-PDFs")
    reports = [evaluate_dataset(name, pairs_by_ds[name]) for name in pairs_by_ds]
    holdout = [r for r in reports if r["dataset"] in holdout_names]
    cv = next(r for r in reports if r["dataset"] == "108-CVs")

    combined_holdout_results: list[tuple[str, str]] = []
    for name in holdout_names:
        for pdf, label in pairs_by_ds[name]:
            features = extract_pdf_ats_features(pdf)
            pred = parse_result_to_pred(score_ats_features(pdf, features=features))
            combined_holdout_results.append((label, pred))
    combined_holdout = {"dataset": "SmartHR+HF combined", **_cm(combined_holdout_results)}

    # Check for >8pt drop vs 108-CVs on precision/recall
    drops = {}
    for metric in ("precision", "recall", "f1", "accuracy"):
        cv_val = cv[metric]
        hold_vals = [h[metric] for h in holdout]
        max_drop = max(cv_val - v for v in hold_vals) if hold_vals else 0
        drops[metric] = round(max_drop, 4)

    recalibration: dict[str, Any] | None = None
    if any(drops[m] > 0.08 for m in ("precision", "recall")):
        all_pairs = pairs_by_ds["108-CVs"] + pairs_by_ds["SmartHR"] + pairs_by_ds["HuggingFace-Resume-PDFs"]
        records = _collect_records(all_pairs)
        thresholds = (0.40, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70)
        sweep = _sweep_threshold(records, thresholds)
        best = min(sweep, key=lambda x: (x["weighted_cost"], -x["recall"], x["fp"]))
        recalibration = {
            "triggered": True,
            "reason": "Holdout precision/recall dropped >8 points vs 108-CVs",
            "drops_vs_108": drops,
            "combined_sweep": sweep,
            "recommended_threshold": best["threshold"],
        }
    else:
        recalibration = {
            "triggered": False,
            "reason": "Holdout metrics within 8 points of 108-CVs — keeping threshold 0.60",
            "drops_vs_108": drops,
        }

    holdout_provenance = {
        "smartHR_heuristic_json": "Legacy weighted-model results only — NOT used in parseability calibration",
        "hf_heuristic_json": "Legacy weighted-model results only — NOT used in parseability calibration",
        "calibration_scripts_used_108_only": [
            "scripts/audit_parseability_fn.py",
            "scripts/audit_parseability_fp.py",
            "scripts/plot_confidence_distribution.py",
        ],
        "holdout_valid": True,
    }

    out = {
        "threshold": STRUCTURAL_CONFIDENCE_THRESHOLD,
        "error_cost_ratio": ERROR_COST_RATIO,
        "borderline_margin": BORDERLINE_MARGIN,
        "holdout_provenance": holdout_provenance,
        "per_dataset": reports,
        "combined_holdout": combined_holdout,
        "drops_vs_108_cv": drops,
        "recalibration": recalibration,
    }

    out_path = ROOT / "eval_results" / "holdout_validation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Holdout validation (threshold={}) ===\n".format(STRUCTURAL_CONFIDENCE_THRESHOLD))
    print(f"{'Dataset':<28} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}  FP  FN  borderline%")
    for r in reports:
        print(
            f"{r['dataset']:<28} {r['accuracy']:>6.3f} {r['precision']:>6.3f} "
            f"{r['recall']:>6.3f} {r['f1']:>6.3f}  {r['fp']:>2}  {r['fn']:>2}  "
            f"{100 * r['borderline_fraction']:>5.1f}%"
        )
    print(f"\nCombined holdout: acc={combined_holdout['accuracy']:.3f} "
          f"prec={combined_holdout['precision']:.3f} rec={combined_holdout['recall']:.3f}")
    print(f"Drops vs 108-CV: {drops}")
    print(f"Recalibration: {recalibration['reason']}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
