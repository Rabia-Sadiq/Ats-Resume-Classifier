"""Evaluate 108 CVs folder only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_labels import iter_108_benchmark_pairs
from scripts.eval_four_matrices import collect, confusion, print_cm

pairs = list(iter_108_benchmark_pairs(ROOT))
ats_n = sum(1 for _, label in pairs if label == "ATS")
print(f"108 CVs: {len(pairs)} PDFs (ATS={ats_n}, Non-ATS={len(pairs) - ats_n})")

_, results, errors = collect("108-CVs", pairs)
cm = confusion(results)
print_cm("108-CVs", cm, errors)

out = ROOT / "eval_results" / "confusion_matrices.json"
if out.exists():
    existing = json.loads(out.read_text(encoding="utf-8"))
elif (ROOT / "eval_results" / "four_confusion_matrices.json").exists():
    existing = json.loads(
        (ROOT / "eval_results" / "four_confusion_matrices.json").read_text(encoding="utf-8")
    )
else:
    existing = []

existing = [x for x in existing if x.get("dataset") != "108-CVs"]
insert_at = next((i for i, x in enumerate(existing) if x.get("dataset") == "Combined-SmartHR+HF"), len(existing))
existing.insert(insert_at, {"dataset": "108-CVs", **cm, "errors": errors})
out.write_text(json.dumps(existing, indent=2), encoding="utf-8")
print(f"\nSaved {out}")
