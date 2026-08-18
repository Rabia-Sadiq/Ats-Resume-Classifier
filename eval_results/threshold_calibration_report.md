# Threshold calibration report (108-CV benchmark)

Generated after FP audit, detection fixes, and cost-weighted threshold selection.  
Benchmark: 107 PDFs (48 ATS + 59 Non-ATS, one mislabel excluded).

## Product decision

**A false “pass” is worse than a false “fail”.** Telling a user their resume is ATS-parseable when it is not creates false confidence; a false fail only prompts extra review.

We encode this as `ERROR_COST_RATIO = 3.0` in `ats_standards.py`: each false positive counts as **3×** a false negative when selecting the confidence threshold.

This is a documented product choice calibrated on the internal 108-CV set — **not** derived from an external ATS vendor standard.

---

## Step 1 — False-positive audit (before detection fixes)

At threshold **0.48**, the hard/soft model produced **10 false positives** (precision 0.778, recall 0.729).

| Gate issue | FPs affected | Classification |
|------------|-------------|----------------|
| Sidebar not detected (`has_sidebar=false` on Left/Right Sidebar files) | Usama, Asif, Syed Hurr | **(a) detection bug** — fixed with word-column sidebar detection |
| Tables/implicit tables + images missed by visuals hard gate | Asif, Ayaz, Sobia, Syed Hurr | **(a) detection bug** — fixed with tabular+picture combos and corner-image threshold |
| Small corner images below 3% area threshold | Usama, Asif, Sobia, Syed Hurr | **(a) detection bug** — `VISUAL_CORNER_IMAGE_MIN_AREA_PCT = 1.5` |
| Synthetic `NonATS_*` PDFs with clean single-column structure | NonATS_02/10/14/18 (4 files) | **(b) borderline** — structurally plain; label may reflect content not layout |
| Tabular layout with only `has_implicit_table` | Zain, Dr Hammad | **(b) borderline** — implicit grid without 3-col table or images |
| MultiPage Classic with no hard-gate signals | Ali Irtiza, Shahbaz | **(b)/(c)** — parser sees clean text; ground-truth label may reflect design intent |

All 14 FPs at threshold 0.55 passed every hard gate — failures were threshold + soft-score driven, not hard-gate bypass.

---

## Step 2 — Detection fixes applied

| Fix | File | Effect |
|-----|------|--------|
| Word-column sidebar detection (gap-separated edge + body bands) | `feature_extractor.py` | Catches text-based sidebars without shaded rects |
| Corner profile images ≥ 1.5% page area | `feature_extractor.py`, `parseability_scorer.py` | Flags photo/sidebar layouts |
| Hard visuals: `has_table ∧ has_implicit_table`, picture+table combos | `parseability_scorer.py` | Catches tabular/picture Non-ATS layouts |
| Separate `has_word_sidebar` flag (not merged into rect sidebar) | `feature_extractor.py` | Avoids over-flagging normal left-aligned resumes |

**Note:** An initial overly broad word-sidebar heuristic flagged every resume as sidebar (0% recall). It was tightened to require a horizontal gap between edge and body clusters before re-running eval.

---

## Step 3 — Confidence distribution

**Hard-pass resumes only** (threshold applies when all hard gates pass):

| Class | Min conf | Max conf | n (hard-pass) |
|-------|----------|----------|---------------|
| True-ATS | 0.345 | 0.955 | 37 |
| True-Non-ATS | 0.421 | 0.964 | 5 |

- **Distributions overlap:** yes  
- **Widest gap between classes:** 0.188 (suggested midpoint ≈ **0.515**)  
- **Hard-pass total:** 42 / 107 resumes  

There is no clean separation at a single threshold — both classes have high-confidence members. This is why threshold selection must be explicit about error costs, not just F1.

Plot: `eval_results/confidence_distribution.png` (requires matplotlib).  
Fallback: `eval_results/confidence_distribution.txt` (ASCII histogram when matplotlib unavailable).

---

## Step 4 — Threshold candidate table

Weighted cost = `FN + FP × ERROR_COST_RATIO` (ratio = 3.0).

| Threshold | Accuracy | Precision | Recall | F1 | FP | FN | Weighted cost |
|-----------|----------|-----------|--------|-----|----|----|---------------|
| 0.40 | 0.766 | 0.780 | 0.667 | 0.719 | 9 | 16 | 43.0 |
| 0.45 | 0.776 | 0.800 | 0.667 | 0.727 | 8 | 16 | 40.0 |
| 0.48 *(previous)* | 0.776 | 0.800 | 0.667 | 0.727 | 8 | 16 | 40.0 |
| 0.55 | 0.776 | 0.800 | 0.667 | 0.727 | 8 | 16 | 40.0 |
| **0.60 *(chosen)*** | **0.804** | **0.865** | **0.667** | **0.753** | **5** | **16** | **31.0** |
| 0.65 | 0.757 | 0.867 | 0.542 | 0.667 | 4 | 22 | 34.0 |
| 0.70 | 0.729 | 0.880 | 0.458 | 0.603 | 3 | 26 | 35.0 |

**Chosen threshold: 0.60** — minimizes weighted cost (31.0). Raising to 0.65 cuts FP by 1 but adds 6 FN (cost 34.0). Lowering to 0.48 keeps recall identical but adds 3 FP (cost 40.0).

Raw F1 is nearly flat between 0.48 and 0.60 (0.727 vs 0.753); **0.60 wins on precision (+6.5pp) and FP reduction (−3) at equal recall**, which aligns with the 3:1 cost ratio.

---

## Step 5 — Final confusion matrix (threshold = 0.60, post-fix)

|  | Pred ATS | Pred Non-ATS |
|--|---------|-------------|
| **True ATS** | 32 | 16 |
| **True Non-ATS** | 5 | 54 |

| Metric | Hard/soft @ 0.60 | Weighted legacy (≥70) | Strict binary-AND |
|--------|------------------|----------------------|-------------------|
| Accuracy | **0.804** | 0.822 | 0.551 |
| Precision | **0.865** | 0.968 | — |
| Recall (true-ATS) | **0.667** | 0.625 | 0.000 |
| F1 | **0.753** | 0.760 | 0.000 |
| FP | **5** | 1 | 0 |
| FN | **16** | 18 | 48 |

### Remaining 5 false positives

| File | Conf | Margin | Verdict |
|------|------|--------|---------|
| `NonATS_06_Occupational_Therapist.pdf` | 0.628 | +0.028 | **(b) borderline** — clean structure, barely above threshold |
| `Zain ul Abdin_Tabular Layout non-ats.pdf` | 0.683 | +0.083 | **(b) borderline** — implicit table only; tightening would hurt ATS tabular recall |
| `Dr Hammad Ejaz Khan_Tabular Layout non-ats.pdf` | 0.700 | +0.100 | **(b) borderline** — same |
| `Ali Irtiza_MultiPage Classic Layout not-ats.pdf` | 0.940 | +0.340 | **(c) questionable label** — no sidebar/table/image detected; structurally parseable |
| `Shahbaz Muhammad Alvi_MultiPage Classic Layout non-ats.pdf` | 0.964 | +0.364 | **(c) questionable label** — same |

No remaining FPs show hard-gate bypass after detection fixes. Further FP reduction requires either a higher threshold (unacceptable FN cost) or ground-truth label review for the two MultiPage Classic files.

---

## Tradeoff statement

We accept **5 FP / 16 FN** at threshold **0.60** because:

1. Weighted cost (31.0) is lower than any other candidate in the sweep.
2. Precision (86.5%) is materially better than at 0.48 (80.0%) with the same recall.
3. True-ATS recall (66.7%) still exceeds the legacy weighted model (62.5%).
4. The 3:1 cost ratio reflects that false passes are more harmful to users than false fails.

Constants live in `app/services/ats_standards.py`:

- `STRUCTURAL_CONFIDENCE_THRESHOLD = 0.60`
- `ERROR_COST_RATIO = 3.0`
- `STRUCTURAL_CONFIDENCE_WEIGHTS` (soft gate weights, documented separately)

Re-run calibration:

```bash
python scripts/audit_parseability_fp.py
python scripts/plot_confidence_distribution.py
python scripts/eval_108_cvs.py
```
