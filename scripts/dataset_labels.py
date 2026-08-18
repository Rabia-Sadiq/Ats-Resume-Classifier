"""Ground-truth vs structural label helpers for 108 CV benchmark."""

from __future__ import annotations

# Filename/dataset labels that human review flagged as mislabeled — excluded from eval.
EXCLUDED_MISLABELS: frozenset[str] = frozenset(
    {
        # Clean single-column text PDF labeled Non-ATS in benchmark folder.
        "Beena Naz Yousafzai_ATS non-ats.pdf",
    }
)

# Manual corrections after ground-truth audit (Jul 2026). Overrides folder placement.
# See eval_results/benchmark_label_corrections.json for full justification.
BENCHMARK_LABEL_OVERRIDES: dict[str, str] = {
    # Single-column, standard headings, no sidebar/table/images — MIT CAPD parseable structure.
    "Ali Irtiza_MultiPage Classic Layout not-ats.pdf": "ATS",
    "Shahbaz Muhammad Alvi_MultiPage Classic Layout non-ats.pdf": "ATS",
}

VISUAL_NON_ATS_HINTS: tuple[str, ...] = (
    "sidebar",
    "tabular",
    "picture",
    "split",
    "infographic",
    "shaded",
    "classic layout",
    "multipage",
)


def effective_108_label(filename: str, folder_label: str) -> str | None:
    """Resolved ground-truth label for 108-CV benchmark, or None to skip."""
    if filename in EXCLUDED_MISLABELS:
        return None
    return BENCHMARK_LABEL_OVERRIDES.get(filename, folder_label)


def iter_108_benchmark_pairs(root):
    """Yield (pdf_path, effective_label) for the 108-CV benchmark."""
    from pathlib import Path

    root = Path(root)
    for folder, default_label in (("ATS", "ATS"), ("Non-ATS", "Non-ATS")):
        for pdf in sorted((root / "108 CVs" / folder).glob("*.pdf")):
            label = effective_108_label(pdf.name, default_label)
            if label is not None:
                yield pdf, label


def visual_label_from_filename(name: str) -> str:
  """Human-oriented filename hint (design intent), not parser output."""
  n = name.lower()
  if any(h in n for h in VISUAL_NON_ATS_HINTS):
      return "visual_non_ats"
  if " ats" in n or n.endswith("_ats.pdf") or n.startswith("ats_"):
      return "visual_ats_hint"
  return "visual_neutral"


def structural_label_from_features(features: dict) -> str:
  """What the deterministic parser likely extracts."""
  if features.get("is_scanned"):
      return "structural_non_ats"
  if features.get("has_sidebar") or features.get("has_table"):
      return "structural_non_ats"
  if features.get("has_implicit_table") or features.get("has_bbox_multi_column"):
      return "structural_non_ats"
  if int(features.get("column_count", 1)) >= 2:
      return "structural_non_ats"
  return "structural_ats"
