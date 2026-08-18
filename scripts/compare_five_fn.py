"""Compare parser status vs user online scores for x108 CV FNs (legacy reference only)."""



from __future__ import annotations



import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))



from app.services.ats_scorer import score_ats_features, summarize_failed_checks

from app.services.feature_extractor import extract_pdf_ats_features



FILES = [

    ("Ayaz Khan_Tabular Picture Layout.pdf", 74),

    ("Sana Abbasi_Left Sidebar Layout.pdf", 82),

    ("Sanjay Kumar_Tabular Picture Layout.pdf", 84),

    ("To The Organization's Legal Initiatives_Left Sidebar Layout.pdf", 84),

    ("Dr Farukh Ahmad_Tabular Layout.pdf", 51),

]





def main() -> None:

    rows = []

    for name, online in FILES:

        pdf = ROOT / "108 CVs" / "ATS" / name

        features = extract_pdf_ats_features(pdf)

        result = score_ats_features(pdf, features=features)

        rows.append(

            {

                "name": name,

                "online_score_legacy": online,

                "is_ats_parseable": result.is_ats_parseable,

                "parsing_status": result.parsing_status,

                "failed_rules": summarize_failed_checks(result),

                "text_len": len(features.get("text_extraction_sample") or ""),

                "headers": features.get("section_headers_found"),

            }

        )

    print(json.dumps(rows, indent=2))





if __name__ == "__main__":

    main()

