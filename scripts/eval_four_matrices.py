"""Evaluate 4 CV cohorts and print confusion matrices."""



from __future__ import annotations



import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))



from app.services.ats_scorer import parse_result_to_pred, score_ats_features

from app.services.feature_extractor import extract_pdf_ats_features



ARCHIVE_LABELS: dict[str, str] = {

    "Arimo_Sample1": "ATS",

    "Black_Simple7": "ATS",

    "Green_Split_Sample1": "Non-ATS",

    "Gree_Header_Sample1": "Non-ATS",

    "Grey_Header_Sample4": "Non-ATS",

    "Grey_Sample1": "ATS",

    "Grey_Sample4": "ATS",

    "Header_Image_Sample2": "Non-ATS",

    "Infographic_Sample1": "Non-ATS",

    "Light_Sample6": "ATS",

    "Light_Sample7": "ATS",

    "Logo_Sample9": "Non-ATS",

    "Right_Sample10": "Non-ATS",

    "Simple_Sample 5": "ATS",

    "Simple_sample8": "ATS",

    "Split_Sample8": "Non-ATS",

    "White_Sample_3": "ATS",

}





def verdict_to_pred(verdict: str) -> str:

    return "ATS" if verdict == "ATS" else "Non-ATS"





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

    }





def collect(name: str, pairs: list[tuple[Path, str]]) -> tuple[str, list[tuple[str, str]], int]:

    results: list[tuple[str, str]] = []

    errors = 0

    for pdf, label in pairs:

        try:

            features = extract_pdf_ats_features(pdf)

            result = score_ats_features(pdf, features=features)

            results.append((label, parse_result_to_pred(result)))

        except Exception:

            errors += 1

    return name, results, errors





def print_cm(name: str, cm: dict, errors: int) -> None:

    m = cm["matrix"]

    print(f"\n=== {name} (n={cm['n']}, errors={errors}) ===")

    print(f"{'':12s} {'Pred ATS':>10s} {'Pred Non-ATS':>14s}")

    print(f"{'True ATS':12s} {m['ATS']['ATS']:10d} {m['ATS']['Non-ATS']:14d}")

    print(f"{'True Non-ATS':12s} {m['Non-ATS']['ATS']:10d} {m['Non-ATS']['Non-ATS']:14d}")

    print(

        f"accuracy={cm['accuracy']:.3f}  precision={cm['precision']:.3f}  "

        f"recall={cm['recall']:.3f}  f1={cm['f1']:.3f}"

    )





def main() -> None:

    pairs: dict[str, list[tuple[Path, str]]] = {}

    pairs["SmartHR"] = [

        *((p, "ATS") for p in sorted((ROOT / "SmartHR" / "ATS_50").glob("*.pdf"))),

        *((p, "Non-ATS") for p in sorted((ROOT / "SmartHR" / "Non_ATS_50").glob("*.pdf"))),

    ]

    pairs["HuggingFace-Resume-PDFs"] = [

        *((p, "ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "ATS").glob("*.pdf"))),

        *((p, "Non-ATS") for p in sorted((ROOT / "HuggingFace-Resume-PDFs" / "Non-ATS").glob("*.pdf"))),

    ]

    pairs["Archive-converted-DOCX"] = [

        (ROOT / "archive" / "converted_pdf" / f"{stem}.pdf", label)

        for stem, label in ARCHIVE_LABELS.items()

        if (ROOT / "archive" / "converted_pdf" / f"{stem}.pdf").exists()

    ]

    pairs["108-CVs"] = [

        *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),

        *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),

    ]

    pairs["Combined-SmartHR+HF"] = pairs["SmartHR"] + pairs["HuggingFace-Resume-PDFs"]



    print("Dataset counts:", {k: len(v) for k, v in pairs.items()})

    print("Grand total:", sum(len(v) for k, v in pairs.items() if k != "Combined-SmartHR+HF"))



    summaries = []

    for name in [

        "SmartHR",

        "HuggingFace-Resume-PDFs",

        "108-CVs",

        "Combined-SmartHR+HF",

        "Archive-converted-DOCX",

    ]:

        _, results, errors = collect(name, pairs[name])

        cm = confusion(results)

        print_cm(name, cm, errors)

        summaries.append({"dataset": name, **cm, "errors": errors})



    out = ROOT / "eval_results" / "confusion_matrices.json"

    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print(f"\nSaved {out}")





if __name__ == "__main__":

    main()

