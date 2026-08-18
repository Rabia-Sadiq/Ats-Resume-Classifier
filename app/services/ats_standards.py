"""
Shared ATS formatting standards with citable sources.

Important limitation
--------------------
Real ATS parsing logic inside Workday, Greenhouse, Taleo, iCIMS, and Lever is
proprietary and not publicly documented. This project does **not** reverse-engineer
vendor algorithms. Instead it approximates **parseability** using published,
cross-verified resume-formatting guidance from Jobscan, Indeed, and university
career centers, plus enterprise anti-spam notes where publicly cited.

Source URLs (accessed for rule design)
--------------------------------------
- Jobscan — resume formatting mistakes:
  https://www.jobscan.co/blog/resume-formatting-mistakes/
- Jobscan — ATS-friendly resume:
  https://www.jobscan.co/blog/ats-friendly-resume-tips/
- Indeed — ATS resume guide:
  https://www.indeed.com/career-advice/resumes-cover-letters/ats-resume
- Santa Clara University Career Center — resume format:
  https://www.scu.edu/careercenter/students/resume/
- UIC Career Services — resume parsing research (headings, visuals):
  https://careers.uic.edu/resources/resume/
- MIT CAPD — ATS resume formatting:
  https://capd.mit.edu/resources/create-an-ats-friendly-resume/
- Columbia University — ATS optimization:
  https://www.careereducation.columbia.edu/resources/optimize-your-resume-applicant-tracking-systems
- University of Pittsburgh — parsing considerations (fonts):
  https://www.career.pitt.edu/resumes
- Workday / Greenhouse — hidden-text anti-spam (public recruiter guidance):
  https://www.workday.com/ (vendor); Greenhouse open hiring guides on structured resumes

Geometric heuristics in feature_extractor.py
--------------------------------------------
Some detection thresholds are **engineering proxies** (not verbatim from a single
published number). Each is labeled HEURISTIC below with rationale.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Typography — Jobscan, Indeed, Santa Clara U., UIC, Pitt (converge 10–12pt body)
# ---------------------------------------------------------------------------

# Body copy: 10–12pt. Sub-10pt treated as hard parseability fail (multiple sources
# cite sub-10pt as unreadable by parsers/OCR, not merely a style issue).
BODY_TEXT_PT_MIN: float = 10.0
BODY_TEXT_PT_MAX: float = 12.0

# Section headings: 14–16pt (Santa Clara, Jobscan heading hierarchy guidance).
SECTION_HEADING_PT_MIN: float = 14.0
SECTION_HEADING_PT_MAX: float = 16.0

# Name / top title: 18–24pt (Santa Clara, Indeed resume layout examples).
NAME_TITLE_PT_MIN: float = 18.0
NAME_TITLE_PT_MAX: float = 24.0

# Hard fail: any substantive span below this size (Jobscan/Indeed consensus).
BODY_TEXT_HARD_FAIL_BELOW_PT: float = 10.0

# Web-safe font families (Pitt, Jobscan, MIT CAPD).
WEB_SAFE_FONT_FAMILIES: frozenset[str] = frozenset(
    {
        "arial",
        "calibri",
        "times new roman",
        "timesnewroman",
        "times",
        "helvetica",
        "georgia",
        "garamond",
        "verdana",
        "cambria",
        "tahoma",
    }
)

# Majority of spans must use web-safe families (Pitt parsing guidance).
FONT_SAFE_MAJORITY_RATIO: float = 0.60

# Floating-point tolerance when comparing reported font sizes to BODY_TEXT_PT_MIN.
FONT_SIZE_COMPARE_EPSILON_PT: float = 0.05

# ---------------------------------------------------------------------------
# Page margins — US letter resume convention (Jobscan, Indeed, career centers)
# ---------------------------------------------------------------------------

MARGIN_IDEAL_INCHES: float = 1.0
MARGIN_MINIMUM_INCHES: float = 0.5  # below this → parseability fail

POINTS_PER_INCH: float = 72.0

# ---------------------------------------------------------------------------
# Section headings — UIC Career Services standard parsing categories
# ---------------------------------------------------------------------------

EXPERIENCE_HEADERS: frozenset[str] = frozenset(
    {
        "Experience",
        "Work Experience",
        "Professional Experience",
        "Employment History",
        "Employment",
    }
)
EDUCATION_HEADERS: frozenset[str] = frozenset({"Education", "Academic Background"})
SKILLS_HEADERS: frozenset[str] = frozenset(
    {"Skills", "Technical Skills", "Core Competencies", "Technologies"}
)

# ---------------------------------------------------------------------------
# Bullets — Jobscan formatting-mistakes guidance (use • or - only)
# ---------------------------------------------------------------------------

STANDARD_BULLET_CHARS: frozenset[str] = frozenset(
    {
        "\u2022",  # •
        "\u2023",  # ‣
        "\u2043",  # ⁃
        "\u00b7",  # ·
        "-",
        "–",
        "—",
        "*",
    }
)

# Unicode ranges / chars commonly used as icon bullets in designed resumes.
NON_STANDARD_BULLET_CHARS: frozenset[str] = frozenset(
    {
        "\u2713",
        "\u2714",
        "\u2717",
        "\u2605",
        "\u2606",
        "\u25a0",
        "\u25a1",
        "\u25b2",
        "\u25bc",
        "\u25c6",
        "\u25c7",
        "\u27a2",
        "\u27a4",
        "\u2794",
        "\uF0B7",  # common PDF icon-bullet (e.g. Wingdings/FontAwesome export)
        "\uF0A7",
        "\uF0D8",
    }
)

# ---------------------------------------------------------------------------
# Contact body zone — Columbia ATS optimization (not header/footer band)
# ---------------------------------------------------------------------------

CONTACT_BODY_Y_MIN: float = 0.08
CONTACT_BODY_Y_MAX: float = 0.92

# ---------------------------------------------------------------------------
# Anti-spam — near-white text (Workday/Greenhouse public recruiter guidance)
# ---------------------------------------------------------------------------

NEAR_WHITE_RGB_THRESHOLD: float = 0.97

# Ignore near-white spans in header/footer bands (decorative banner text).
ANTI_SPAM_HEADER_FOOTER_Y_MIN: float = 0.10
ANTI_SPAM_HEADER_FOOTER_Y_MAX: float = 0.90

# ---------------------------------------------------------------------------
# Scanned PDF proxy — Columbia file-format guidance (HEURISTIC char count)
# ---------------------------------------------------------------------------

# HEURISTIC: selectable text shorter than this suggests image-only/scanned export.
# Not a published vendor constant; conservative proxy for "no text layer".
SCANNED_TEXT_CHAR_THRESHOLD: int = 50

# ---------------------------------------------------------------------------
# feature_extractor geometric thresholds (audited)
# ---------------------------------------------------------------------------

# HEURISTIC: sidebar shaded rect must span this fraction of page height to count.
# Rationale: filters small decorative boxes; aligns with MIT "sidebar/text box" risk.
SIDEBAR_HEIGHT_RATIO: float = 0.35

# HEURISTIC: horizontal gap between word clusters as fraction of page width for 2-col.
COLUMN_GAP_RATIO: float = 0.15

# HEURISTIC: minimum image dimension (px) to count as embedded graphic risk.
MIN_IMAGE_PX: int = 48

# HEURISTIC: stream vs visual reading-order agreement below this suggests jumbled extraction.
READING_ORDER_MIN: float = 0.85

# HEURISTIC: fill color below this (0–1) treated as non-white sidebar shading.
NEAR_WHITE_FILL: float = 0.92

# ---------------------------------------------------------------------------
# Optimization score — HEURISTIC weights (NOT vendor-derived)
# ---------------------------------------------------------------------------
# The optimization layer is a resume *quality* index. Weights are equal splits for
# transparency when no stronger published weighting exists.

OPT_WEIGHT_KEYWORDS_WITH_JD: float = 0.50
OPT_WEIGHT_ACRONYMS_WITH_JD: float = 0.25
OPT_WEIGHT_CONTENT_WITH_JD: float = 0.25

OPT_WEIGHT_ACRONYMS_NO_JD: float = 0.34
OPT_WEIGHT_CONTENT_NO_JD: float = 0.33
OPT_WEIGHT_SKILLS_NO_JD: float = 0.33

# Acronym list — MIT CAPD keyword-mapping examples.
TRACKED_ACRONYMS: tuple[str, ...] = (
    "NLP",
    "ML",
    "AI",
    "API",
    "AWS",
    "SQL",
    "HTML",
    "CSS",
    "JS",
    "UI",
    "UX",
    "HR",
    "CRM",
    "ERP",
    "SAP",
    "SEO",
    "SEM",
    "KPI",
    "ROI",
    "MBA",
    "LLM",
    "ETL",
    "CI",
    "CD",
)

# ---------------------------------------------------------------------------
# Structural confidence (soft gates) — HEURISTIC, calibrated on internal 108-CV set
# ---------------------------------------------------------------------------
# Soft gates measure parse-quality degradation, not outright extraction failure.
# Weights reflect relative impact on downstream field extraction (engineering judgment,
# not vendor-derived).
#
# Threshold selection: minimize FN + ERROR_COST_RATIO * FP on the 108-CV benchmark.
# A false pass (user told resume is ATS-parseable when it is not) is weighted 3× a
# false fail. See eval_results/threshold_calibration_report.md.

STRUCTURAL_CONFIDENCE_WEIGHTS: dict[str, float] = {
    "contact_info": 0.20,
    "fonts": 0.20,
    "margins": 0.15,
    "headings": 0.20,
    "bullets": 0.10,
    "anti_spam": 0.15,
}

# Calibrated against internal 108-CV benchmark (Jul 2026), NOT an external ATS standard.
# Validated on SmartHR + HuggingFace holdout sets — see eval_results/final_validation_report.md.
STRUCTURAL_CONFIDENCE_THRESHOLD: float = 0.60

# Product decision: a false "pass" (user told resume is ATS-parseable when it is not) is
# treated as worse than a false "fail" (user asked to fix something unnecessary). Default
# weights FP errors at 3x FN errors when selecting the confidence threshold.
ERROR_COST_RATIO: float = 3.0

# Resumes within ±BORDERLINE_MARGIN of the threshold are flagged "borderline" in the API
# even when parseability_pass is true/false — scores cluster densely near ~0.51-0.65.
BORDERLINE_MARGIN: float = 0.05

# Hard visuals: only flag images that materially affect parsing (area or text overlap).
VISUAL_IMAGE_MIN_AREA_PCT: float = 3.0
# Profile-photo / sidebar layouts often use small corner images below the main threshold.
VISUAL_CORNER_IMAGE_MIN_AREA_PCT: float = 1.5

SOURCE_REFERENCES: dict[str, str] = {
    "layout": "MIT CAPD — https://capd.mit.edu/resources/create-an-ats-friendly-resume/",
    "visuals": "UIC Career Services — https://careers.uic.edu/resources/resume/",
    "contact_info": "Columbia CCE — https://www.careereducation.columbia.edu/resources/optimize-your-resume-applicant-tracking-systems",
    "fonts": "University of Pittsburgh — https://www.career.pitt.edu/resumes; Jobscan — https://www.jobscan.co/blog/resume-formatting-mistakes/",
    "file_format": "Columbia CCE — https://www.careereducation.columbia.edu/resources/optimize-your-resume-applicant-tracking-systems",
    "margins": "Jobscan / Indeed resume layout — https://www.jobscan.co/blog/ats-friendly-resume-tips/",
    "headings": "UIC Career Services — https://careers.uic.edu/resources/resume/",
    "bullets": "Jobscan formatting mistakes — https://www.jobscan.co/blog/resume-formatting-mistakes/",
    "anti_spam": "Workday/Greenhouse public hiring guidance (hidden-text risk)",
    "keywords": "Harvard HR / Columbia CCE semantic keyword studies",
    "acronyms": "MIT CAPD — https://capd.mit.edu/resources/create-an-ats-friendly-resume/",
}
