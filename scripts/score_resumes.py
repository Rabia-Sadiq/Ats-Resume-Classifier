"""Score one or more resume PDFs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.ats_scorer import score_ats_features

FILES = [
    ROOT / "Resume_1_SoftwareEngineer.pdf",
    ROOT / "Resume_2_AccountingFinance.pdf",
    ROOT / "Resume_3_MarketingManager.pdf",
]


def main() -> None:
    for pdf in FILES:
        if not pdf.exists():
            print(f"MISSING: {pdf.name}")
            continue
        result = score_ats_features(pdf)
        print(f"\n=== {pdf.name} ===")
        print(f"ats_score: {result.ats_score}  pass_status: {result.pass_status}")
        for name, cat in result.category_scores.items():
            print(f"  {name}: bucket={cat.bucket_score} contrib={cat.weighted_contribution:.1f}")
        if result.failed_rules:
            print("Tips:")
            for tip in result.failed_rules[:5]:
                print(f"  - [{tip.rule}] {tip.tip}")


if __name__ == "__main__":
    main()
