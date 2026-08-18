# ATS CV Classifier API

Deterministic **ATS parseability** checker for PDF resumes. Structural features are extracted with `pdfplumber` + PyMuPDF; scoring uses **cited formatting guidance** — not reverse-engineered vendor algorithms.

## Important limitation

Real ATS parsing logic inside **Workday, Greenhouse, Taleo, iCIMS, and Lever** is proprietary and not publicly documented. This tool approximates parseability using published, cross-verified resume-formatting guidance:

- [Jobscan — formatting mistakes](https://www.jobscan.co/blog/resume-formatting-mistakes/)
- [Jobscan — ATS-friendly resume](https://www.jobscan.co/blog/ats-friendly-resume-tips/)
- [Indeed — ATS resume guide](https://www.indeed.com/career-advice/resumes-cover-letters/ats-resume)
- [MIT CAPD — ATS resume](https://capd.mit.edu/resources/create-an-ats-friendly-resume/)
- [UIC Career Services — resume](https://careers.uic.edu/resources/resume/)
- [Columbia CCE — ATS optimization](https://www.careereducation.columbia.edu/resources/optimize-your-resume-applicant-tracking-systems)
- [University of Pittsburgh — resumes](https://www.career.pitt.edu/resumes)
- [Santa Clara University Career Center — resume format](https://www.scu.edu/careercenter/students/resume/)

Standards and thresholds live in `app/services/ats_standards.py`.

## Two separate outputs

| Output | Type | Meaning |
|--------|------|---------|
| **parseability_pass** | Binary | Hard gates pass **and** `structural_confidence` ≥ threshold |
| **structural_confidence** | 0–1 | Weighted average of soft gate scores (contact, fonts, margins, headings, bullets, anti-spam) |
| **optimization_score** | 0–100 heuristic | Resume *quality* (keywords, acronyms, content) — **not** ATS pass/fail |

`parseability_pass` / `pass_status` is **not** a pure AND-of-all-gates model. Hard gates catch extraction-breaking structure; soft gates contribute graded confidence.

## Parseability gates

### Hard gates (binary — must all pass)

| Gate | Fails when |
|------|------------|
| `file_format` | Scanned/image PDF with no selectable text |
| `layout` | Sidebar/text-box column, or sustained dual-column prose layout |
| `visuals` | 3+ column tables/grids, or significant embedded images |

### Soft gates (0–1 — weighted into `structural_confidence`)

| Gate | Score tiers |
|------|-------------|
| `contact_info` | 1.0 both in body · 0.6 split body/header · 0.3 header/footer only · 0.0 missing |
| `fonts` | Proportion of body spans that are web-safe **and** 10–12pt |
| `margins` | 1.0 ≥1in · 0.7 0.5–1in · 0.3 0.25–0.5in · 0.0 &lt;0.25in |
| `headings` | 1.0 / 0.66 / 0.33 / 0.0 for 3 / 2 / 1 / 0 standard sections |
| `bullets` | Proportion of bullet lines using plain glyphs (•, -) vs icons |
| `anti_spam` | 1.0 minus 0.15 per near-white hidden span in body |

**Pass rule:** `parseability_pass = all(hard gates pass) AND structural_confidence >= 0.60`

The confidence threshold (`STRUCTURAL_CONFIDENCE_THRESHOLD`) and soft-gate weights are **calibrated against the internal 108-CV benchmark** using a 3:1 false-pass-to-false-fail cost ratio — not derived from an external ATS vendor standard. See `eval_results/threshold_calibration_report.md` and `ERROR_COST_RATIO` in `ats_standards.py`.

## Features extracted

| Key | Description |
|-----|-------------|
| `column_count` | 1 or 2+ via X-axis word clustering |
| `has_sidebar` | Shaded rects (heuristic ≥35% page height) |
| `has_table` / `max_table_columns` | Grid detection via pdfplumber |
| `margin_inches` | Robust content bbox vs page edges |
| `has_non_standard_bullets` | Icon/symbol bullets vs • / - |
| `significant_image_count` | Images ≥3% page area or overlapping body text |
| `reading_order_score` | Visual vs stream order (heuristic) |
| `is_scanned` | Text layer &lt; 50 chars (heuristic proxy) |
| `section_headers_found` | Experience, Education, Skills, … |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API

### `POST /api/ats-check`

Multipart: `file` (PDF), optional `job_description` (for optimization keyword match only).

```json
{
  "parseability_pass": true,
  "structural_confidence": 0.72,
  "structural_confidence_threshold": 0.60,
  "confidence_zone": "clear_pass",
  "parseability_note": null,
  "optimization_score": 78,
  "optimization_is_heuristic": true,
  "pass_status": true,
  "ats_score": 78,
  "parseability_gates": [
    {
      "gate_id": "layout",
      "tier": "hard",
      "passed": true,
      "details": "...",
      "reference": "..."
    },
    {
      "gate_id": "fonts",
      "tier": "soft",
      "passed": true,
      "soft_score": 0.85,
      "details": "...",
      "reference": "..."
    }
  ],
  "category_scores": {"skills": {"weight": 0.33, "bucket_score": 85, "weighted_contribution": 28.05}}
}
```

`pass_status` / `parseability_pass` = hard gates + structural confidence threshold (0.60).  
`confidence_zone` = `clear_pass` | `borderline` | `clear_fail` (±0.05 margin around threshold).  
`parseability_note` = review caveat when `confidence_zone` is `borderline`.  
`structural_confidence` = graded parse-quality signal for callers who want more than a boolean.  
`ats_score` / `optimization_score` = heuristic quality only.

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## Evaluation

```bash
python scripts/audit_parseability_fn.py      # FN audit with per-gate raw features
python scripts/audit_parseability_fp.py      # FP audit with soft-score breakdown
python scripts/plot_confidence_distribution.py  # threshold sweep + distribution plot
python scripts/eval_holdout_datasets.py     # SmartHR + HuggingFace holdout validation
python scripts/eval_108_cvs.py               # 108-CV confusion matrix
python scripts/eval_hard_soft_report.py      # model comparison table
```

### 108-CV benchmark comparison (n=107, one mislabel excluded)

| Model | Accuracy | Precision | Recall | F1 | FP | FN |
|-------|----------|-----------|--------|-----|----|----|
| Weighted legacy (score ≥ 70) | 0.822 | 0.968 | 0.625 | 0.760 | 1 | 18 |
| Strict binary-AND (all gates) | 0.551 | — | 0.000 | 0.000 | 0 | 48 |
| **Hard/soft @ threshold 0.60** | **0.822** | **0.919** | **0.680** | **0.782** | **3** | **16** |

Threshold minimizes `FN + 3×FP` (false-pass weighted 3×). Validated on SmartHR + HuggingFace holdouts (see `eval_results/final_validation_report.md`).

Legacy dataset-tuned weighted scorer: `app/services/weighted_ats_scorer.py` (deprecated).
