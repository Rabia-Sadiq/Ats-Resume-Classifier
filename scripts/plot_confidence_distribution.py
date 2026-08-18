"""
Plot structural_confidence distributions for 108-CV benchmark resumes.

Saves eval_results/confidence_distribution.png and eval_results/threshold_sweep.json
with precision/recall/F1/accuracy and weighted cost at candidate thresholds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_standards import (  # noqa: E402
    ERROR_COST_RATIO,
    STRUCTURAL_CONFIDENCE_THRESHOLD,
)
from app.services.feature_extractor import extract_pdf_ats_features  # noqa: E402
from app.services.parseability_scorer import evaluate_parseability  # noqa: E402
from scripts.dataset_labels import EXCLUDED_MISLABELS  # noqa: E402

CANDIDATE_THRESHOLDS = (0.40, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70)


def load_benchmark_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for folder, label in [("ATS", "ATS"), ("Non-ATS", "Non-ATS")]:
        for pdf in sorted((ROOT / "108 CVs" / folder).glob("*.pdf")):
            if pdf.name in EXCLUDED_MISLABELS:
                continue
            features = extract_pdf_ats_features(pdf)
            result = evaluate_parseability(pdf, features=features)
            records.append(
                {
                    "filename": pdf.name,
                    "label": label,
                    "hard_pass": len(result.failed_hard_gate_ids) == 0,
                    "confidence": round(result.structural_confidence, 4),
                    "failed_hard_gate_ids": list(result.failed_hard_gate_ids),
                }
            )
    return records


def predict_at_threshold(rec: dict[str, Any], threshold: float) -> str:
    if not rec["hard_pass"]:
        return "Non-ATS"
    return "ATS" if rec["confidence"] >= threshold else "Non-ATS"


def confusion_at_threshold(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for rec in records:
        pred = predict_at_threshold(rec, threshold)
        if rec["label"] == "ATS" and pred == "ATS":
            tp += 1
        elif rec["label"] == "Non-ATS" and pred == "Non-ATS":
            tn += 1
        elif rec["label"] == "Non-ATS" and pred == "ATS":
            fp += 1
        else:
            fn += 1
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    weighted_cost = fn + fp * ERROR_COST_RATIO
    return {
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "weighted_cost": weighted_cost,
        "error_cost_ratio": ERROR_COST_RATIO,
    }


def find_widest_gap(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Find widest confidence gap between hard-pass Non-ATS max and hard-pass ATS min."""
    hard_pass = [r for r in records if r["hard_pass"]]
    ats_conf = sorted(r["confidence"] for r in hard_pass if r["label"] == "ATS")
    non_conf = sorted(r["confidence"] for r in hard_pass if r["label"] == "Non-ATS")

    best_gap = 0.0
    best_threshold: float | None = None
    if ats_conf and non_conf:
        for i, nc in enumerate(non_conf):
            for ac in ats_conf:
                if ac > nc:
                    gap = ac - nc
                    mid = (ac + nc) / 2.0
                    if gap > best_gap:
                        best_gap = gap
                        best_threshold = mid
                    break

    overlap = False
    if ats_conf and non_conf:
        overlap = min(ats_conf) < max(non_conf)

    return {
        "widest_gap": round(best_gap, 4),
        "suggested_midpoint_threshold": round(best_threshold, 3) if best_threshold else None,
        "hard_pass_ats_min": min(ats_conf) if ats_conf else None,
        "hard_pass_ats_max": max(ats_conf) if ats_conf else None,
        "hard_pass_non_ats_min": min(non_conf) if non_conf else None,
        "hard_pass_non_ats_max": max(non_conf) if non_conf else None,
        "distributions_overlap": overlap,
        "hard_pass_count": len(hard_pass),
    }


def select_cost_minimizing_threshold(sweep: list[dict[str, Any]]) -> dict[str, Any]:
    best = min(sweep, key=lambda x: (x["weighted_cost"], -x["recall"], x["fp"]))
    return best


def _write_ascii_histogram(records: list[dict[str, Any]], out_path: Path) -> None:
    """Fallback when matplotlib cannot load (e.g. locked-down Windows environments)."""
    bins = [i / 10 for i in range(11)]
    lines = ["ASCII confidence histogram (0.0–1.0, step 0.1)", ""]
    for label, key in (("ATS", "ATS"), ("Non-ATS", "Non-ATS")):
        scores = [r["confidence"] for r in records if r["label"] == key]
        lines.append(f"{label} (n={len(scores)}):")
        for i in range(10):
            lo, hi = bins[i], bins[i + 1]
            count = sum(1 for s in scores if lo <= s < hi or (i == 9 and s == 1.0))
            bar = "#" * count
            lines.append(f"  {lo:.1f}-{hi:.1f}: {bar} ({count})")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_distribution(records: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    ats_conf = [r["confidence"] for r in records if r["label"] == "ATS"]
    non_conf = [r["confidence"] for r in records if r["label"] == "Non-ATS"]
    ats_hp = [r["confidence"] for r in records if r["label"] == "ATS" and r["hard_pass"]]
    non_hp = [r["confidence"] for r in records if r["label"] == "Non-ATS" and r["hard_pass"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    bins = [i / 20 for i in range(21)]  # 0.00 .. 1.00 step 0.05
    axes[0].hist(ats_conf, bins=bins, alpha=0.55, label=f"ATS (n={len(ats_conf)})", color="#2a7")
    axes[0].hist(non_conf, bins=bins, alpha=0.55, label=f"Non-ATS (n={len(non_conf)})", color="#c42")
    axes[0].axvline(STRUCTURAL_CONFIDENCE_THRESHOLD, color="black", linestyle="--", linewidth=1.2, label="current threshold")
    axes[0].set_xlabel("structural_confidence")
    axes[0].set_ylabel("count")
    axes[0].set_title("All benchmark resumes")
    axes[0].legend(fontsize=8)

    axes[1].hist(ats_hp, bins=bins, alpha=0.55, label=f"ATS hard-pass (n={len(ats_hp)})", color="#2a7")
    axes[1].hist(non_hp, bins=bins, alpha=0.55, label=f"Non-ATS hard-pass (n={len(non_hp)})", color="#c42")
    axes[1].axvline(STRUCTURAL_CONFIDENCE_THRESHOLD, color="black", linestyle="--", linewidth=1.2, label="current threshold")
    axes[1].set_xlabel("structural_confidence")
    axes[1].set_ylabel("count")
    axes[1].set_title("Hard gates passed only (threshold applies here)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    records = load_benchmark_records()
    sweep = [confusion_at_threshold(records, t) for t in CANDIDATE_THRESHOLDS]
    gap = find_widest_gap(records)
    best_cost = select_cost_minimizing_threshold(sweep)

    out_png = ROOT / "eval_results" / "confidence_distribution.png"
    out_json = ROOT / "eval_results" / "threshold_sweep.json"

    try:
        plot_distribution(records, out_png)
        png_written = str(out_png)
    except ImportError as exc:
        png_written = None
        print(f"matplotlib unavailable ({exc}) — skipping plot")
        _write_ascii_histogram(records, ROOT / "eval_results" / "confidence_distribution.txt")

    payload = {
        "current_threshold": STRUCTURAL_CONFIDENCE_THRESHOLD,
        "error_cost_ratio": ERROR_COST_RATIO,
        "gap_analysis": gap,
        "candidate_thresholds": sweep,
        "cost_minimizing_threshold": best_cost,
        "records": records,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Confidence distribution / threshold sweep ===\n")
    print(f"Gap analysis (hard-pass only): {json.dumps(gap, indent=2)}\n")
    print(f"{'Threshold':>10} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'FP':>4} {'FN':>4} {'Cost':>6}")
    for row in sweep:
        print(
            f"{row['threshold']:>10.2f} {row['accuracy']:>6.3f} {row['precision']:>6.3f} "
            f"{row['recall']:>6.3f} {row['f1']:>6.3f} {row['fp']:>4} {row['fn']:>4} "
            f"{row['weighted_cost']:>6}"
        )
    print(f"\nCost-minimizing (ratio={ERROR_COST_RATIO}:1 FP:FN): threshold={best_cost['threshold']}")
    if png_written:
        print(f"Wrote {png_written}")
    ascii_hist = ROOT / "eval_results" / "confidence_distribution.txt"
    if ascii_hist.exists():
        print(f"Wrote {ascii_hist}")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
