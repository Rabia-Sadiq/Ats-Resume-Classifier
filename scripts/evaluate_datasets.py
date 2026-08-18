"""
Evaluate labeled resume PDF folders and emit confusion-matrix metrics.

Uses deterministic pass/fail ATS parser rules (no composite scores, no LLM grading).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import (
    ATSParseResult,
    parse_result_to_pred,
    score_ats_features,
    summarize_failed_checks,
)
from app.services.feature_extractor import extract_pdf_ats_features

TrueLabel = Literal["ATS", "Non-ATS"]
PredLabel = Literal["ATS", "Non-ATS"]
ParsingStatus = Literal["PASSED", "PARSE_ERRORS_DETECTED", "FAILED"]


@dataclass
class SampleResult:
    dataset: str
    path: str
    true_label: TrueLabel
    parsing_status: ParsingStatus
    is_ats_parseable: bool
    pred_label: PredLabel
    failed_checks: list[str]
    features: dict[str, Any]
    error: str | None = None


def parser_audit(pdf: Path, features: dict[str, Any]) -> ATSParseResult:
    return score_ats_features(pdf, features=features)


def discover_samples(dataset_name: str, root: Path) -> list[tuple[Path, TrueLabel]]:
    mapping: list[tuple[Path, TrueLabel]] = []
    if dataset_name == "SmartHR":
        pairs = [
            (root / "ATS_50", "ATS"),
            (root / "Non_ATS_50", "Non-ATS"),
        ]
    elif dataset_name == "HuggingFace-Resume-PDFs":
        pairs = [
            (root / "ATS", "ATS"),
            (root / "Non-ATS", "Non-ATS"),
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    for folder, label in pairs:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")
        for pdf in sorted(folder.glob("*.pdf")):
            mapping.append((pdf, label))  # type: ignore[arg-type]
    return mapping


def confusion_binary(results: list[SampleResult]) -> dict[str, Any]:
    labels = ["ATS", "Non-ATS"]
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for r in results:
        if r.error:
            continue
        matrix[r.true_label][r.pred_label] += 1

    tp = matrix["ATS"]["ATS"]
    fn = matrix["ATS"]["Non-ATS"]
    fp = matrix["Non-ATS"]["ATS"]
    tn = matrix["Non-ATS"]["Non-ATS"]
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "labels": labels,
        "matrix": matrix,
        "counts": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": total},
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision_ats": round(precision, 4),
            "recall_ats": round(recall, 4),
            "f1_ats": round(f1, 4),
            "specificity_non_ats": round(specificity, 4),
        },
    }


def status_breakdown(results: list[SampleResult]) -> dict[str, Any]:
    by_true: dict[str, Counter] = {"ATS": Counter(), "Non-ATS": Counter()}
    for r in results:
        if r.error:
            continue
        by_true[r.true_label][r.parsing_status] += 1
    return {k: dict(v) for k, v in by_true.items()}


async def evaluate_one(
    dataset: str,
    pdf: Path,
    true_label: TrueLabel,
    mode: str,
) -> SampleResult:
    _ = mode
    try:
        features = extract_pdf_ats_features(pdf)
        result = parser_audit(pdf, features)
        compact = dict(features)
        compact["text_extraction_sample"] = (compact.get("text_extraction_sample") or "")[:300]

        return SampleResult(
            dataset=dataset,
            path=str(pdf.relative_to(ROOT)),
            true_label=true_label,
            parsing_status=result.parsing_status,  # type: ignore[arg-type]
            is_ats_parseable=result.is_ats_parseable,
            pred_label=parse_result_to_pred(result),
            failed_checks=summarize_failed_checks(result),
            features=compact,
        )
    except Exception as exc:  # noqa: BLE001
        return SampleResult(
            dataset=dataset,
            path=str(pdf),
            true_label=true_label,
            parsing_status="FAILED",
            is_ats_parseable=False,
            pred_label="Non-ATS",
            failed_checks=[],
            features={},
            error=str(exc),
        )


async def evaluate_dataset(dataset: str, root: Path, mode: str) -> dict[str, Any]:
    samples = discover_samples(dataset, root)
    print(f"\n=== {dataset} ({len(samples)} PDFs, mode={mode}) ===", flush=True)
    results: list[SampleResult] = []
    t0 = time.time()
    for i, (pdf, label) in enumerate(samples, 1):
        r = await evaluate_one(dataset, pdf, label, mode)
        results.append(r)
        status = "ERR" if r.error else f"{r.parsing_status}/parseable={r.is_ats_parseable}"
        print(f"[{i:03d}/{len(samples)}] {label:7s} -> {status:28s} {pdf.name}", flush=True)

    elapsed = time.time() - t0
    ok = [r for r in results if not r.error]
    errors = [r for r in results if r.error]
    cm = confusion_binary(ok)
    breakdown = status_breakdown(ok)

    return {
        "dataset": dataset,
        "mode": mode,
        "n_total": len(results),
        "n_ok": len(ok),
        "n_errors": len(errors),
        "elapsed_sec": round(elapsed, 2),
        "confusion_matrix_binary": cm,
        "parsing_status_by_true_label": breakdown,
        "errors": [{"path": e.path, "error": e.error} for e in errors],
        "results": [asdict(r) for r in results],
    }


def print_cm(summary: dict[str, Any]) -> None:
    cm = summary["confusion_matrix_binary"]
    m = cm["matrix"]
    metrics = cm["metrics"]
    print(f"\nConfusion Matrix — {summary['dataset']} (true \\ pred)")
    print(f"{'':12s} {'ATS':>8s} {'Non-ATS':>8s}")
    print(f"{'ATS':12s} {m['ATS']['ATS']:8d} {m['ATS']['Non-ATS']:8d}")
    print(f"{'Non-ATS':12s} {m['Non-ATS']['ATS']:8d} {m['Non-ATS']['Non-ATS']:8d}")
    print(
        f"accuracy={metrics['accuracy']:.3f}  precision={metrics['precision_ats']:.3f}  "
        f"recall={metrics['recall_ats']:.3f}  F1={metrics['f1_ats']:.3f}"
    )
    print(f"parsing status by true label: {summary['parsing_status_by_true_label']}")
    if summary["n_errors"]:
        print(f"errors: {summary['n_errors']}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["heuristic", "llm"],
        default="heuristic",
        help="Both modes use deterministic parser rules",
    )
    parser.add_argument(
        "--dataset",
        choices=["SmartHR", "HuggingFace-Resume-PDFs", "both"],
        default="both",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "eval_results")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    datasets: list[tuple[str, Path]] = []
    if args.dataset in ("SmartHR", "both"):
        datasets.append(("SmartHR", ROOT / "SmartHR"))
    if args.dataset in ("HuggingFace-Resume-PDFs", "both"):
        datasets.append(("HuggingFace-Resume-PDFs", ROOT / "HuggingFace-Resume-PDFs"))

    all_summaries = []
    for name, path in datasets:
        summary = await evaluate_dataset(name, path, args.mode)
        print_cm(summary)
        out_file = args.out / f"{name.replace('/', '_')}_{args.mode}.json"
        out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {out_file}")
        all_summaries.append(
            {
                "dataset": summary["dataset"],
                "mode": summary["mode"],
                "n_ok": summary["n_ok"],
                "n_errors": summary["n_errors"],
                "elapsed_sec": summary["elapsed_sec"],
                "confusion_matrix_binary": summary["confusion_matrix_binary"],
                "parsing_status_by_true_label": summary["parsing_status_by_true_label"],
            }
        )

    overview = args.out / f"overview_{args.mode}.json"
    overview.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\nOverview: {overview}")


if __name__ == "__main__":
    asyncio.run(main())
