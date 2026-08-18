"""108 CVs eval with FP/FN rule status details."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_four_matrices import confusion, print_cm
from scripts.eval_all_datasets import evaluate_pairs, split_errors, status_stats

pairs = [
    *((p, "ATS") for p in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf"))),
    *((p, "Non-ATS") for p in sorted((ROOT / "108 CVs" / "Non-ATS").glob("*.pdf"))),
]
binary, details, errors = evaluate_pairs(pairs)
cm = confusion(binary)
fn, fp = split_errors(details)

print(f"108 CVs: {len(pairs)} PDFs | weighted ATS scoring (pass >= 70)\n")
print_cm("108-CVs", cm, errors)
print(f"\nFN stats: {status_stats(fn)}")
print(f"FP stats: {status_stats(fp)}")
print(f"\n--- FALSE NEGATIVES ({len(fn)}) ---")
for r in fn:
    print(f"  {r['name']}: status={r['parsing_status']} failed={r.get('failed_rules', [])}")
print(f"\n--- FALSE POSITIVES ({len(fp)}) ---")
for r in fp:
    print(f"  {r['name']}: status={r['parsing_status']} failed={r.get('failed_rules', [])}")

out = ROOT / "eval_results" / "108_cvs_eval.json"
out.write_text(
    json.dumps({"confusion": cm, "false_negatives": fn, "false_positives": fp, "errors": errors}, indent=2),
    encoding="utf-8",
)
print(f"\nSaved {out}")
