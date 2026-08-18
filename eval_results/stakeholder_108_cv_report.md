# ATS Resume Checker — Stakeholder Report (108-CV Benchmark)

**Prepared:** July 2026  
**Audience:** Non-technical stakeholders  
**Scope:** The 108-CV labeled benchmark only (SmartHR and HuggingFace holdout results are documented separately).

---

## 1. What this tool does

This tool checks whether a resume PDF is likely to be read correctly by the automated screening systems (ATS) that companies use before a human recruiter ever sees an application. It does not judge writing quality, career fit, or interview potential. It answers a narrower question: *based on published resume-formatting guidance from career centers and ATS-scanning services, will this file’s layout and structure parse cleanly into name, contact details, experience, education, and skills?*

---

## 2. What it checks, in plain language

| Check | What we look for | Why it matters |
|-------|------------------|----------------|
| **Single-column layout** | Text flows in one main column; no sidebar columns or text boxes splitting the page | Multi-column and sidebar designs often scramble reading order when software extracts text left-to-right |
| **No tables, graphics, or photos** | No grid tables, charts, icons, or embedded images in the body | Tables and graphics are often skipped or read in the wrong order; photos add no parseable text |
| **Contact information** | Email and phone appear in the main body of the resume, not only in header/footer bands | Many parsers ignore header/footer zones, so contact details there can be lost |
| **Fonts** | Common, web-safe font families (e.g. Arial, Calibri, Times New Roman) at roughly 10–12 point body size | Unusual fonts and very small text are harder to map to standard character sets |
| **Margins** | Content is not squeezed against the page edge (minimum ~½ inch) | Extremely tight margins can clip text during extraction |
| **Section headings** | Recognizable headings for Work Experience, Education, and Skills | Parsers bucket content by section; non-standard or missing headings reduce field mapping |
| **Bullet style** | Standard bullet characters (• or -), not icon-style bullets | Icon bullets may not export as list items |
| **Hidden text** | No near-white or otherwise concealed text spans | Hidden keyword stuffing is a known anti-spam signal in modern ATS products |
| **File format** | A text-based PDF with selectable text, not a scanned image | Image-only PDFs have no reliable text layer for automated reading |

*Keyword matching and acronym expansion are evaluated separately as resume-quality hints; they do not determine pass/fail.*

---

## 3. How the tool decides pass or fail

The current model uses two layers of judgment:

**Hard stops** — Some problems almost always break automated reading: a scanned image instead of real text, a multi-column or sidebar layout, or significant tables/graphics/photos. If any hard stop fails, the resume is treated as not ATS-parseable regardless of other strengths.

**Soft warnings** — Other issues (contact details in an awkward zone, slightly unusual fonts, tight margins, weak headings, non-standard bullets) are scored as partial credit. Each contributes to a **structural confidence** score from 0 to 1. A resume must pass all hard stops *and* reach a confidence threshold of **0.60** to pass. This threshold was chosen on the 108-CV benchmark with a deliberate bias: telling someone their resume is fine when it is not is treated as **three times worse** than asking them to fix something unnecessarily.

**Borderline zone** — Resumes that pass hard stops but sit within ±0.05 of the threshold are flagged as *borderline* rather than a confident yes or no. On the current benchmark, about **9%** of resumes fall in this zone.

---

## 4. 108-CV results — current model

**Model:** Hard/soft parseability (threshold 0.60, cost ratio 3:1)  
**Benchmark:** 107 PDFs after label corrections (one mislabeled file excluded; two folder labels corrected after human review)  
**Source:** `eval_results/confusion_matrices.json`, `eval_results/holdout_validation.json` (refreshed July 2026)

### Performance summary

| Metric | Value |
|--------|------:|
| Accuracy | **82.2%** |
| Precision | **91.9%** |
| Recall | **68.0%** |
| F1 | **78.2%** |
| False positives | **3** |
| False negatives | **16** |
| Borderline share | **9.3%** |

### Confusion matrix

|  | Predicted ATS-friendly | Predicted not ATS-friendly |
|--|:----------------------:|:--------------------------:|
| **True ATS-friendly (50)** | 34 | 16 |
| **True not ATS-friendly (57)** | 3 | 54 |

### What precision and recall mean here

- **Precision (92%)** — When the tool says a resume is ATS-friendly, it is correct about **nine times out of ten**. The 3 false positives are designed resumes labeled “not ATS” in the benchmark that still pass our structural rules.
- **Recall (68%)** — Of resumes that truly are ATS-friendly in the benchmark, the tool correctly recognizes **about two thirds**. The 16 false negatives are mostly real-world “designed” resumes (sidebars, tables, photos) that human reviewers still consider acceptable in some hiring contexts but that fail our cited layout rules.

---

## 5. Comparison across four approaches tested

All rows use the same 108-CV folder of PDFs. Where noted, the row uses the **107-PDF corrected benchmark** (recommended for the current model) or the **full 108 PDFs** as stored in older eval files.

| Approach | Accuracy | Precision | Recall | F1 | FP | FN | Notes |
|----------|:--------:|:---------:|:------:|:--:|:--:|:--:|-------|
| **Strict cited-rules (every gate must pass)** | 56.1% | 60.0% | 6.3% | 11.3% | 2 | 45 | Early binary model: any single rule failure fails the resume. Source: `hard_soft_comparison.json` (n=107) |
| **Legacy weighted score (pass if score ≥ 70)** | 82.2% | 96.8% | 62.5% | 76.0% | 1 | 18 | Dataset-tuned four-bucket weights; high precision, lower recall. Deprecated. Source: `hard_soft_comparison.json` (n=107) |
| **Current hard/soft parseability (threshold 0.60)** | **82.2%** | **91.9%** | **68.0%** | **78.2%** | **3** | **16** | Fully sourced rules; hard/soft split + confidence threshold. Source: `confusion_matrices.json` (n=107) |
| **Format + content composite (30% format / 70% content, pass if overall ≥ 78)** | 81.5% | 86.5% | 77.6% | 81.8% | 7 | 13 | Earlier dual-score endpoint (replaced). Source: `all_datasets_eval.json` (n=108) |

### Confusion matrices (detail)

**Current hard/soft (n=107)** — True ATS → 34 pass / 16 fail; True Non-ATS → 3 pass / 54 fail.

**Format + content composite (n=108)** — True ATS → 45 pass / 13 fail; True Non-ATS → 7 pass / 43 fail.

### What changed and why we use the current approach

The **legacy weighted model** achieved similar overall accuracy but its bucket weights were tuned on this benchmark and are not traceable to a single published source. It also produced almost no false positives (1) by being very conservative — at the cost of missing 18 truly ATS-friendly resumes.

The **strict binary model** applied the same cited rules but required every rule to pass with no partial credit. That proved too harsh: only 6% of true ATS resumes passed, because minor font or margin issues failed otherwise-good files.

The **format + content composite** blended layout and content into one 0–100 score. It improved recall relative to strict rules but still relied on opaque weighting and produced more false positives (7) than the current model. Its implementation has been removed from the live API; results above come from the last saved eval in `all_datasets_eval.json`.

The **current hard/soft model** documents every rule and weight, separates “will not parse” (hard) from “may parse poorly” (soft), and calibrates the confidence threshold to penalize false reassurance more than false caution. It trades a small amount of raw accuracy for transparency and more balanced recall.

**Note on the 78.70% figure (41 / 7 / 16 / 44 matrix):** That exact confusion matrix does **not** appear in any current `eval_results/` JSON file. It likely reflects an intermediate calibration run of the format + content composite scorer that is no longer saved in the repository. The closest archived result for that endpoint is **81.5% accuracy** (45 / 13 / 7 / 43) in `all_datasets_eval.json`.

The `academic_ats_rules` module now delegates to the same parseability engine as the current model, so its pass/fail verdict matches the hard/soft row when evaluated on the same labels.

---

## 6. Known limitations

- **Guidance-based, not vendor-specific.** Real ATS products (Workday, Greenhouse, Taleo, etc.) do not publish their parsing logic. We calibrate against career-center and Jobscan-style best practices, not reverse-engineered vendor software. Some real systems may accept designs this tool flags.
- **Borderline uncertainty.** About **9%** of benchmark resumes sit near the confidence threshold. The tool intentionally signals uncertainty rather than forcing a false yes/no for those cases.
- **Benchmark scope.** This report covers the 108-CV set only. Broader validation on SmartHR and HuggingFace datasets exists separately and was not used to tune the 0.60 threshold.
- **Designed “ATS” resumes.** Several false negatives are resumes with sidebar photos or tabular layouts that humans labeled ATS-friendly but that fail hard layout/visual rules — a known tension between design fashion and parseability guidance.

---

## Sources

Published guidance used to design the rules (full URLs in project documentation):

- Jobscan — resume formatting mistakes and ATS-friendly tips  
- Indeed — ATS resume guide  
- Santa Clara University Career Center — resume format  
- UIC Career Services — resume parsing research (headings, visuals)  
- MIT CAPD — ATS-friendly resume formatting  
- Columbia University Career Education — ATS optimization  
- University of Pittsburgh — resume parsing considerations (fonts)  
- Workday / Greenhouse — public guidance on hidden-text and structured resumes  

---

## Appendix — eval file reference

| File | Contents |
|------|----------|
| `eval_results/confusion_matrices.json` | Current model, 108-CV slice (n=107) |
| `eval_results/holdout_validation.json` | Current model + borderline stats |
| `eval_results/hard_soft_comparison.json` | Weighted, strict, and hard/soft comparison (n=107) |
| `eval_results/all_datasets_eval.json` | Format + content composite, 108-CV slice (n=108) |
| `eval_results/108_cvs_academic_rules.json` | Per-rule academic eval (n=108, folder labels) |
| `eval_results/benchmark_label_corrections.json` | Ground-truth label corrections applied to n=107 runs |
