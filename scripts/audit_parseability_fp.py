"""
Audit false positives on the 108-CV benchmark against hard/soft parseability gates.

For each true_label=Non-ATS resume predicted as ATS, records structural_confidence,
per-gate soft scores, hard gate pass status, and raw features.

Outputs:
  eval_results/parseability_fp_audit.json
  eval_results/parseability_fp_audit.txt
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_standards import STRUCTURAL_CONFIDENCE_THRESHOLD  # noqa: E402
from app.services.feature_extractor import extract_pdf_ats_features  # noqa: E402
from app.services.parseability_scorer import evaluate_parseability  # noqa: E402
from app.services.pdf_spans import EMAIL_RE, PHONE_RE, extract_pdf_spans  # noqa: E402
from scripts.audit_gate_helpers import (  # noqa: E402
    gate_raw_features,
    hard_gate_summary,
    soft_score_summary,
)
from scripts.dataset_labels import EXCLUDED_MISLABELS  # noqa: E402


def _margin_label(score: float) -> str:
    if score >= 0.15:
        return "comfortable"
    if score >= 0.05:
        return "narrow"
    return "barely_above"


def collect_false_positives() -> tuple[list[dict[str, Any]], int, int]:
    fps: list[dict[str, Any]] = []
    non_ats_total = 0
    threshold = STRUCTURAL_CONFIDENCE_THRESHOLD

    for pdf in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf")):
        if pdf.name in EXCLUDED_MISLABELS:
            continue
        non_ats_total += 1
        features = extract_pdf_ats_features(pdf)
        spans, _ = extract_pdf_spans(pdf)
        result = evaluate_parseability(pdf, features=features)

        if not result.parseability_pass:
            continue

        conf = round(result.structural_confidence, 3)
        margin = round(conf - threshold, 3)
        soft = soft_score_summary(result)

        fp_record = {
            "filename": pdf.name,
            "path": str(pdf.relative_to(ROOT)),
            "true_label": "Non-ATS",
            "predicted": "ATS",
            "structural_confidence": conf,
            "threshold": threshold,
            "threshold_margin": margin,
            "margin_label": _margin_label(margin),
            "soft_gate_scores": soft,
            "soft_gates_narrow": {
                gid: sc
                for gid, sc in soft.items()
                if sc < 0.7
            },
            "soft_gates_comfortable": {
                gid: sc
                for gid, sc in soft.items()
                if sc >= 0.85
            },
            "hard_gates": hard_gate_summary(result),
            "failed_hard_gate_ids": result.failed_hard_gate_ids,
            "hard_gate_raw_features": {
                g["gate_id"]: gate_raw_features(g["gate_id"], features, spans, EMAIL_RE, PHONE_RE)
                for g in hard_gate_summary(result)
            },
            "layout_visual_features": gate_raw_features("layout", features, spans, EMAIL_RE, PHONE_RE)
            | gate_raw_features("visuals", features, spans, EMAIL_RE, PHONE_RE),
        }
        fps.append(fp_record)

    return fps, non_ats_total, len(fps)


def build_soft_gate_summary(fps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gate_margins: dict[str, list[float]] = defaultdict(list)
    gate_counts: dict[str, int] = defaultdict(int)

    for fp in fps:
        for gid, sc in fp["soft_gate_scores"].items():
            gate_margins[gid].append(sc)
            if sc >= 0.85:
                gate_counts[gid] += 1

    soft_gate_ids = sorted(gate_margins.keys())
    return [
        {
            "gate_id": gid,
            "fp_cleared_comfortably": gate_counts[gid],
            "fp_fraction_comfortable": round(gate_counts[gid] / max(len(fps), 1), 3),
            "mean_soft_score": round(sum(gate_margins[gid]) / len(gate_margins[gid]), 3),
            "min_soft_score": round(min(gate_margins[gid]), 3),
            "max_soft_score": round(max(gate_margins[gid]), 3),
        }
        for gid in soft_gate_ids
    ]


def write_text_summary(
    fps: list[dict[str, Any]],
    soft_summary: list[dict[str, Any]],
    non_ats_total: int,
    threshold: float,
) -> str:
    lines = [
        "Parseability False-Positive Audit (108-CV benchmark)",
        "=" * 55,
        f"True-Non-ATS resumes: {non_ats_total}",
        f"False positives (predicted ATS): {len(fps)}",
        f"Precision: {(non_ats_total - len(fps)) / max(non_ats_total + sum(1 for _ in []), 1):.1%} on Non-ATS alone",
        f"Threshold: {threshold}",
        "",
        "FP confidence margins (sorted by margin above threshold):",
    ]
    for fp in sorted(fps, key=lambda x: x["threshold_margin"]):
        lines.append(
            f"  {fp['filename']}: conf={fp['structural_confidence']:.3f} "
            f"(+{fp['threshold_margin']:.3f}, {fp['margin_label']})"
        )

    lines.extend(["", "Soft gates cleared comfortably in FPs (score >= 0.85):"])
    for g in sorted(soft_summary, key=lambda x: -x["fp_cleared_comfortably"]):
        lines.append(
            f"  {g['gate_id']}: {g['fp_cleared_comfortably']}/{len(fps)} FPs "
            f"(mean={g['mean_soft_score']:.3f}, min={g['min_soft_score']:.3f})"
        )

    lines.extend(["", "Hard gates — all FPs should pass; verify none are mis-detected:"])
    for fp in fps:
        failed = fp["failed_hard_gate_ids"]
        if failed:
            lines.append(f"  BUG: {fp['filename']} failed hard gates: {failed}")
        sidebar = fp["layout_visual_features"].get("has_sidebar")
        if sidebar:
            lines.append(f"  BUG: {fp['filename']} has_sidebar=True but passed layout hard gate")

    narrow_patterns: dict[str, int] = defaultdict(int)
    for fp in fps:
        narrow = "+".join(sorted(fp["soft_gates_narrow"].keys())) or "none_narrow"
        narrow_patterns[narrow] += 1
    lines.extend(["", "Narrow soft-gate patterns (score < 0.7):"])
    for pattern, count in sorted(narrow_patterns.items(), key=lambda x: -x[1])[:8]:
        lines.append(f"  {pattern}: {count}")

    return "\n".join(lines) + "\n"


def main() -> None:
    fps, non_ats_total, fp_count = collect_false_positives()
    soft_summary = build_soft_gate_summary(fps)
    threshold = STRUCTURAL_CONFIDENCE_THRESHOLD

    report = {
        "summary": {
            "non_ats_total": non_ats_total,
            "false_positive_count": fp_count,
            "threshold": threshold,
            "mean_fp_confidence": round(
                sum(fp["structural_confidence"] for fp in fps) / max(fp_count, 1), 3
            ),
            "mean_fp_threshold_margin": round(
                sum(fp["threshold_margin"] for fp in fps) / max(fp_count, 1), 3
            ),
        },
        "false_positives": fps,
        "by_soft_gate": soft_summary,
    }

    out_json = ROOT / "eval_results" / "parseability_fp_audit.json"
    out_txt = ROOT / "eval_results" / "parseability_fp_audit.txt"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_text = write_text_summary(fps, soft_summary, non_ats_total, threshold)
    out_txt.write_text(summary_text, encoding="utf-8")

    print(summary_text)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_txt}")


if __name__ == "__main__":
    main()
