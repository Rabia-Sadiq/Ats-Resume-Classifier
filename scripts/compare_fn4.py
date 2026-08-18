"""Compare first 4 x108 CV FN files vs online reference scores (legacy reference only)."""



from __future__ import annotations



import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))



from app.services.ats_scorer import score_ats_features, summarize_failed_checks

from app.services.feature_extractor import extract_pdf_ats_features



FILES = [

    ("Amjad Ali_MultiPage Classic Layout.pdf", 85),

    ("Bakhtiar Ahmad_Tabular Layout.pdf", 84),

    ("Asad Khalid_Left Sidebar Picture Layout.pdf", 64),

    ("Sami Ullah Shah_Tabular Picture Layout.pdf", 59),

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

                "headers": features.get("section_headers_found"),

                "has_table": features.get("has_table"),

                "has_sidebar": features.get("has_sidebar"),

                "image_count": features.get("image_count"),

                "reading_order": features.get("reading_order_score"),

            }

        )

    print(json.dumps(rows, indent=2))





if __name__ == "__main__":

    main()

