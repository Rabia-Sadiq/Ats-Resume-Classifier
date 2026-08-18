"""Evaluate all labeled datasets: confusion matrices + FP/FN with parser status."""



from __future__ import annotations



import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))



from app.services.ats_scorer import parse_result_to_pred, score_ats_features, summarize_failed_checks

from app.services.feature_extractor import extract_pdf_ats_features

from scripts.eval_four_matrices import ARCHIVE_LABELS, confusion, print_cm





def build_pairs() -> dict[str, list[tuple[Path, str]]]:

    pairs: dict[str, list[tuple[Path, str]]] = {

        "SmartHR": [

            *((p, "ATS") for p in sorted((ROOT / "SmartHR" / "ATS_50").glob("*.pdf"))),

            *((p, "Non-ATS") for p in sorted((ROOT / "SmartHR" / "Non_ATS_50").glob("*.pdf"))),

        ],

        "HuggingFace-Resume-PDFs": [

            *((p, "ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "ATS").glob("*.pdf"))),

            *((p, "Non-ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "Non-ATS").glob("*.pdf"))),

        ],

        "108-CVs": [

            *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),

            *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),

        ],

        "Archive-converted-DOCX": [

            (ROOT / "archive" / "converted_pdf" / f"{stem}.pdf", label)

            for stem, label in ARCHIVE_LABELS.items()

            if (ROOT / "archive" / "converted_pdf" / f"{stem}.pdf").exists()

        ],

    }

    pairs["Combined-SmartHR+HF"] = pairs["SmartHR"] + pairs["HuggingFace-Resume-PDFs"]

    pairs["Combined-All-Labeled"] = (

        pairs["SmartHR"] + pairs["HuggingFace-Resume-PDFs"] + pairs["108-CVs"]

    )

    return pairs





def evaluate_pairs(pairs: list[tuple[Path, str]]) -> tuple[list[tuple[str, str]], list[dict], int]:

    binary: list[tuple[str, str]] = []

    details: list[dict] = []

    errors = 0

    for pdf, true_label in pairs:

        try:

            features = extract_pdf_ats_features(pdf)

            result = score_ats_features(pdf, features=features)

            pred_label = parse_result_to_pred(result)

            binary.append((true_label, pred_label))

            details.append(

                {

                    "name": pdf.name,

                    "path": str(pdf.relative_to(ROOT)),

                    "true_label": true_label,

                    "pred_label": pred_label,

                    "is_ats_parseable": result.is_ats_parseable,

                    "parsing_status": result.parsing_status,

                    "failed_rules": summarize_failed_checks(result),

                    "not_evaluated_rules": result.not_evaluated_rules,

                }

            )

        except Exception as exc:

            errors += 1

            details.append(

                {

                    "name": pdf.name,

                    "path": str(pdf),

                    "true_label": true_label,

                    "error": str(exc),

                }

            )

    return binary, details, errors





def split_errors(details: list[dict]) -> tuple[list[dict], list[dict]]:

    false_negatives = [

        d

        for d in details

        if d.get("true_label") == "ATS" and d.get("pred_label") == "Non-ATS"

    ]

    false_positives = [

        d

        for d in details

        if d.get("true_label") == "Non-ATS" and d.get("pred_label") == "ATS"

    ]

    false_negatives.sort(key=lambda x: x.get("parsing_status", ""))

    false_positives.sort(key=lambda x: x.get("parsing_status", ""), reverse=True)

    return false_negatives, false_positives





def status_stats(rows: list[dict]) -> dict:

    if not rows:

        return {"count": 0}

    statuses = [r.get("parsing_status", "unknown") for r in rows]

    return {

        "count": len(rows),

        "status_counts": {

            "PASSED": statuses.count("PASSED"),

            "PARSE_ERRORS_DETECTED": statuses.count("PARSE_ERRORS_DETECTED"),

            "FAILED": statuses.count("FAILED"),

        },

    }





def main() -> None:

    pairs = build_pairs()

    order = [

        "SmartHR",

        "HuggingFace-Resume-PDFs",

        "108-CVs",

        "Combined-SmartHR+HF",

        "Combined-All-Labeled",

        "Archive-converted-DOCX",

    ]



    print("Dataset counts:", {k: len(pairs[k]) for k in order})

    print(

        "Unique PDFs:",

        len(pairs["SmartHR"])

        + len(pairs["HuggingFace-Resume-PDFs"])

        + len(pairs["108-CVs"])

        + len(pairs["Archive-converted-DOCX"]),

    )

    print("Scoring: pass/fail ATS parser rules (is_ats_parseable)\n")



    report: dict = {"datasets": [], "scoring_note": "international ATS university/enterprise rules"}



    for name in order:

        binary, details, errors = evaluate_pairs(pairs[name])

        cm = confusion(binary)

        fn, fp = split_errors(details)

        entry = {

            "dataset": name,

            **cm,

            "errors": errors,

            "false_negatives": fn,

            "false_positives": fp,

            "false_negative_stats": status_stats(fn),

            "false_positive_stats": status_stats(fp),

        }

        report["datasets"].append(entry)

        print_cm(name, cm, errors)

        print(f"  FN={len(fn)} (true ATS->Non-ATS)  status={entry['false_negative_stats']}")

        print(f"  FP={len(fp)} (true Non-ATS->ATS)  status={entry['false_positive_stats']}")



    out = ROOT / "eval_results" / "all_datasets_eval.json"

    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved {out}")





if __name__ == "__main__":

    main()

