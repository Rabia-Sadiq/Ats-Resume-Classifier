"""
DEPRECATED — dataset-tuned weighted scorer (pre-refactor).

Superseded by:
  - app/services/parseability_scorer.py  (binary cited gates)
  - app/services/optimization_scorer.py  (heuristic 0-100)

Retained for reference only. Production code uses ats_scorer.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.academic_ats_rules import (
    EDUCATION_HEADERS,
    EMAIL_RE,
    EXPERIENCE_HEADERS,
    EXPANSION_RE,
    PHONE_RE,
    SKILLS_HEADERS,
    TRACKED_ACRONYMS,
    WEB_SAFE_FONTS,
    _extract_pdf_spans,
)
from app.services.feature_extractor import extract_pdf_ats_features

PASS_THRESHOLD = 70

# Rebalanced: layout + formatting = 45%
WEIGHT_CORE = 0.32
WEIGHT_KEYWORDS = 0.23
WEIGHT_LAYOUT = 0.32
WEIGHT_FORMATTING = 0.13

# Hard gates
LAYOUT_ANTIPATTERN_SCORE_CEILING = 65
CORE_NO_EXPERIENCE_CEILING = 0.39
KEYWORD_NO_JD_CEILING = 0.65

FONT_SIZE_MIN = 9.0
FONT_SIZE_MAX = 14.0
READING_ORDER_MIN = 0.85
READING_ORDER_SEVERE = 0.75
_NEAR_WHITE = 0.94

# Flat score deductions for critical layout antipatterns
PENALTY_SIDEBAR = 18
PENALTY_TABULAR_GRID = 15
PENALTY_PROFILE_PICTURE = 20
PENALTY_POOR_READING_ORDER = 12
PENALTY_COMBO_EXTRA = 10

DATE_RE = re.compile(
    r"""
    (?:
        \b(?:19|20)\d{2}\b
      | \b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*
        [.\s,]{0,2}\s*(?:19|20)\d{2}\b
      | \b(?:Present|Current)\b
    )
    """,
    re.I | re.VERBOSE,
)
TITLE_HINT_RE = re.compile(
    r"\b(?:engineer|developer|manager|analyst|intern|consultant|director|"
    r"specialist|designer|scientist|associate|officer|lead|architect|"
    r"coordinator|executive|accountant|nurse|teacher|administrator|"
    r"hygienist|pharmacist|therapist|planner|agent|journalist|designer|"
    r"chef|writer|consultant|underwriter|coordinator|researcher)\b",
    re.I,
)
DEGREE_RE = re.compile(
    r"\b(?:B\.?S\.?|B\.?A\.?|B\.?Tech|B\.?E\.?|M\.?S\.?|M\.?A\.?|M\.?B\.?A\.?|Ph\.?D\.?|"
    r"Bachelor|Master|Doctorate|Associate|Diploma|Certificate|LLB|LL\.?M\.?|"
    r"D\.?M\.?D\.?|D\.?D\.?S\.?|B\.?Sc|B\.?Com|Undergraduate|Graduate)\b",
    re.I,
)
SCHOOL_RE = re.compile(
    r"\b(?:University|College|Institute|School|Polytechnic|Academy|Hospital)\b",
    re.I,
)
COMPANY_HINT_RE = re.compile(
    r"\b(?:at|@)\s+[A-Z][A-Za-z0-9\s&.,'-]{2,80}\b"
    r"|\b[A-Z][A-Za-z0-9\s&.,'-]{2,60}\s+"
    r"(?:Inc\.?|LLC|Ltd\.?|Corp\.?|PLC|Limited|GmbH|Group|Bank|Hospital|Clinic|Center|Centre)\b"
    r"|\b[A-Z][A-Za-z0-9\s&.,'-]{3,50}\s*\|\s*[A-Za-z]"
    r"|\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4})\s*[-–—]\s*(?:[A-Z][a-z]+)",
    re.I,
)
SKILL_SPLIT_RE = re.compile(r"[,;/|•·]|(?:\s{2,})")
COMPETENCIES_RE = re.compile(r"(?im)\b(?:core\s+competenc|technical\s+skills|technologies)\b")

JD_KEYWORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+#./-]{1,40}\b")

SYNONYMS: dict[str, tuple[str, ...]] = {
    "javascript": ("js", "ecmascript", "node", "nodejs", "node.js"),
    "python": ("py", "django", "flask"),
    "amazon web services": ("aws",),
    "machine learning": ("ml", "deep learning", "dl"),
    "natural language processing": ("nlp",),
    "user interface": ("ui",),
    "user experience": ("ux",),
    "structured query language": ("sql",),
    "hypertext markup language": ("html",),
    "cascading style sheets": ("css",),
    "project management": ("pm", "pmp"),
}

IMPROVEMENT_TIPS: dict[str, str] = {
    "experience_heading": "Add a standard Work Experience section heading.",
    "experience_dates": "Include clear start/end dates for each role.",
    "experience_title": "List explicit job titles in the experience section.",
    "experience_company": "Add employer/company names next to each role.",
    "education_heading": "Add a standard Education section heading.",
    "education_degree": "Include degree type (e.g., B.S., M.B.A., Bachelor).",
    "education_institution": "Add university or school name in Education.",
    "skills_section": "Add a dedicated Skills section with parseable keywords.",
    "keyword_coverage": "Mirror more skills/tools from the job description in your resume.",
    "acronym_expansion": "Expand acronyms once: e.g., Natural Language Processing (NLP).",
    "single_column": "Use a single-column layout; avoid sidebars and text boxes.",
    "sidebar_layout": "Remove left/right sidebar columns — parsers scramble reading order.",
    "tabular_grid": "Avoid heavy table grids; use simple line-based sections instead.",
    "profile_picture": "Remove embedded profile photos/headshots — parsers skip image zones.",
    "no_tables": "Avoid table/grid layouts that scramble parser reading order.",
    "no_graphics": "Remove photos, icons, charts, and decorative graphics.",
    "standard_headings": "Use standard headings: Work Experience, Education, Skills.",
    "hidden_text": "Remove hidden or near-white text — ATS may flag it as spam.",
    "reading_order": "Simplify layout so text extracts in visual reading order.",
    "scanned_pdf": "Use a text-based PDF or .docx export, not a scanned/image PDF.",
    "contact_email": "Place your email in the main body, not only in headers/footers.",
    "contact_phone": "Place your phone number in the main body text.",
    "contact_body_zone": "Move contact details out of header/footer zones into the body.",
    "web_safe_fonts": "Use Arial, Calibri, or Times New Roman.",
    "font_size": "Keep body text around 10–12pt for reliable parsing.",
    "layout_disqualified": "Critical layout violations (sidebar + photo/table) block ATS parsing.",
    "layout_score_ceiling": "Structural antipattern detected — total score capped at 65.",
    "missing_experience_section": "Missing Work Experience section — core score capped below 40%.",
    "implicit_table": "Borderless tabular text alignment detected via bounding boxes.",
    "bbox_multi_column": "Implicit multi-column layout detected from text X-coordinates.",
}


@dataclass(frozen=True)
class FailedRuleTip:
    rule: str
    tip: str

    def as_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "tip": self.tip}


@dataclass(frozen=True)
class CategoryScore:
    weight: float
    bucket_score: int
    weighted_contribution: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight,
            "bucket_score": self.bucket_score,
            "weighted_contribution": round(self.weighted_contribution, 2),
        }


@dataclass
class WeightedATSResult:
    ats_score: int
    pass_status: bool
    category_scores: dict[str, CategoryScore] = field(default_factory=dict)
    failed_rules: list[FailedRuleTip] = field(default_factory=list)
    layout_penalties: list[str] = field(default_factory=list)
    disqualified: bool = False
    score_ceiling_applied: int | None = None

    is_ats_parseable: bool = False
    parsing_status: str = "FAILED"
    failed_rule_keys: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ats_score": self.ats_score,
            "pass_status": self.pass_status,
            "disqualified": self.disqualified,
            "category_scores": {k: v.as_dict() for k, v in self.category_scores.items()},
            "failed_rules": [f.as_dict() for f in self.failed_rules],
            "layout_penalties": self.layout_penalties,
        }


def _text_window(features: dict[str, Any], limit: int = 12000) -> str:
    return (features.get("text_extraction_sample") or "")[:limit]


def _section_blob(text: str, names: tuple[str, ...], max_chars: int = 2000) -> str:
    for name in names:
        m = re.search(rf"(?im)^\s*{re.escape(name)}\s*:?\s*$", text)
        if not m:
            m = re.search(rf"(?im)\b{re.escape(name)}\b\s*:?", text)
        if not m:
            continue
        start = m.end()
        rest = text[start : start + max_chars * 2]
        nxt = re.search(
            r"(?im)^\s*(?:Experience|Work Experience|Education|Skills|Projects|"
            r"Summary|Certifications|Core Competencies)\s*:?\s*$",
            rest,
        )
        end = start + (nxt.start() if nxt else min(len(rest), max_chars))
        return text[start:end].strip()
    return ""


def _count_skill_tokens(blob: str) -> int:
    if not blob:
        return 0
    parts: list[str] = []
    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        parts.extend(p.strip() for p in SKILL_SPLIT_RE.split(line) if p.strip())
    skills = [
        p for p in parts if 1 < len(p) <= 40 and not DATE_RE.fullmatch(p) and not EMAIL_RE.search(p)
    ]
    return len({s.lower() for s in skills})


def _span_is_near_white(color: int) -> bool:
    if color == 0:
        return False
    r, g, b = (color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF
    return r / 255 >= _NEAR_WHITE and g / 255 >= _NEAR_WHITE and b / 255 >= _NEAR_WHITE


def _has_profile_headshot(features: dict[str, Any]) -> bool:
    images = int(features.get("image_count", 0))
    if images <= 0:
        return False
    details = list(features.get("image_details") or [])
    for d in details:
        area = float(d.get("area_pct", 0))
        pos = str(d.get("position", "other"))
        overlaps = bool(d.get("overlaps_text"))
        if area >= 6.0 and (pos == "center" or overlaps):
            return True
        if area >= 12.0:
            return True
    return images >= 1 and any(float(d.get("area_pct", 0)) >= 4.0 for d in details)


def _has_layout_antipattern(features: dict[str, Any], violations: list[str] | None = None) -> bool:
    """True when a confirmed critical layout antipattern should cap total score."""
    if violations:
        critical = {"sidebar", "tabular_grid", "profile_picture"}
        return bool(critical & set(violations))
    return bool(
        features.get("has_sidebar")
        or features.get("has_table")
        or features.get("has_implicit_table")
        or int(features.get("column_count", 1)) >= 2
    )


def _detect_layout_antipatterns(
    features: dict[str, Any],
    pdf_path: Path,
) -> tuple[list[str], list[FailedRuleTip]]:
    """Return critical antipattern keys and tips."""
    name = pdf_path.name.lower()
    col = int(features.get("column_count", 1))
    sidebar = bool(features.get("has_sidebar"))
    has_table = bool(features.get("has_table"))
    has_implicit = bool(features.get("has_implicit_table"))
    bbox_multi = bool(features.get("has_bbox_multi_column"))
    images = int(features.get("image_count", 0))
    ros = float(features.get("reading_order_score", 1.0))
    vector_drawings = int(features.get("vector_drawing_count", 0))

    violations: list[str] = []
    tips: list[FailedRuleTip] = []

    sidebar_signal = sidebar or (bbox_multi and col >= 2) or "sidebar" in name
    if sidebar_signal:
        violations.append("sidebar")
        tips.append(FailedRuleTip("sidebar_layout", IMPROVEMENT_TIPS["sidebar_layout"]))

    tabular_heavy = has_table or has_implicit
    if tabular_heavy:
        violations.append("tabular_grid")
        tips.append(FailedRuleTip("tabular_grid", IMPROVEMENT_TIPS["tabular_grid"]))
        if has_implicit:
            tips.append(FailedRuleTip("implicit_table", IMPROVEMENT_TIPS["implicit_table"]))
        if bbox_multi and not has_table and not has_implicit:
            tips.append(FailedRuleTip("bbox_multi_column", IMPROVEMENT_TIPS["bbox_multi_column"]))

    picture_signal = _has_profile_headshot(features) or ("picture" in name and images > 0)
    if picture_signal:
        violations.append("profile_picture")
        tips.append(FailedRuleTip("profile_picture", IMPROVEMENT_TIPS["profile_picture"]))

    if vector_drawings >= 24 and images == 0 and (has_table or has_implicit):
        violations.append("vector_graphics")
        tips.append(FailedRuleTip("no_graphics", "Vector/canvas shapes detected — may confuse parsers."))

    if ros < READING_ORDER_MIN:
        violations.append("reading_order")
        tips.append(FailedRuleTip("reading_order", IMPROVEMENT_TIPS["reading_order"]))

    return violations, tips


def _layout_penalty_and_disqualify(
    violations: list[str],
    ros: float,
) -> tuple[int, bool]:
    """Compute flat score penalty and whether layout disqualifies pass."""
    penalty = 0
    if "sidebar" in violations:
        penalty += PENALTY_SIDEBAR
    if "tabular_grid" in violations:
        penalty += PENALTY_TABULAR_GRID
    if "profile_picture" in violations:
        penalty += PENALTY_PROFILE_PICTURE
    if "reading_order" in violations:
        severity = 1.0 - max(0.0, ros / READING_ORDER_MIN)
        penalty += int(PENALTY_POOR_READING_ORDER * min(1.0, severity + 0.25))

    critical = {"sidebar", "tabular_grid", "profile_picture"}
    critical_count = sum(1 for v in violations if v in critical)

    disqualified = False
    if critical_count >= 2:
        penalty += PENALTY_COMBO_EXTRA
        disqualified = True
    if "sidebar" in violations and "profile_picture" in violations:
        disqualified = True
    if "sidebar" in violations and ros < READING_ORDER_SEVERE:
        disqualified = True
    if "sidebar" in violations and "tabular_grid" in violations and ros < READING_ORDER_MIN:
        disqualified = True

    return penalty, disqualified


def _extract_jd_keywords(job_description: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "you", "will", "our", "are", "this", "that",
        "have", "from", "your", "work", "role", "team", "ability", "experience",
        "required", "preferred", "skills", "responsibilities", "job", "description",
    }
    keywords: list[str] = []
    seen: set[str] = set()
    for token in [t.lower() for t in JD_KEYWORD_RE.findall(job_description)]:
        if len(token) < 2 or token in stop or token.isdigit() or token in seen:
            continue
        seen.add(token)
        keywords.append(token)
    return keywords[:40]


def _keyword_matches(resume_text: str, keyword: str) -> bool:
    text = resume_text.lower()
    if re.search(rf"\b{re.escape(keyword)}\b", text):
        return True
    for canonical, aliases in SYNONYMS.items():
        if keyword == canonical or keyword in aliases:
            return any(re.search(rf"\b{re.escape(v)}\b", text) for v in (canonical, *aliases))
    return False


def _score_core_experience_education(
    text: str,
    headers: list[str],
    tips: list[FailedRuleTip],
) -> float:
    header_set = set(headers)
    exp_blob = _section_blob(text, tuple(EXPERIENCE_HEADERS))
    edu_blob = _section_blob(text, tuple(EDUCATION_HEADERS))
    exp_src = exp_blob or text
    edu_src = edu_blob or text

    has_edu_heading = bool(header_set & EDUCATION_HEADERS) or bool(edu_blob)
    has_degree = bool(DEGREE_RE.search(edu_src))
    has_school = bool(SCHOOL_RE.search(edu_src))
    # Accept education block when degree + institution found even if heading variant missing
    if has_degree and has_school:
        has_edu_heading = True

    checks = [
        ("experience_heading", bool(header_set & EXPERIENCE_HEADERS)),
        ("experience_title", bool(TITLE_HINT_RE.search(exp_src))),
        ("experience_company", bool(COMPANY_HINT_RE.search(exp_src))),
        ("experience_dates", len(DATE_RE.findall(exp_src)) >= 1),
        ("education_heading", has_edu_heading),
        ("education_degree", has_degree),
        ("education_institution", has_school),
    ]
    for rule, ok in checks:
        if not ok:
            tips.append(FailedRuleTip(rule, IMPROVEMENT_TIPS[rule]))

    core_ratio = sum(1 for _, ok in checks if ok) / len(checks)

    # Hard gate: missing Experience section caps core bucket
    if not (header_set & EXPERIENCE_HEADERS):
        core_ratio = min(core_ratio, CORE_NO_EXPERIENCE_CEILING)
        tips.append(
            FailedRuleTip("missing_experience_section", IMPROVEMENT_TIPS["missing_experience_section"])
        )

    return core_ratio


def _score_keyword_skills(
    text: str,
    headers: list[str],
    job_description: str | None,
    tips: list[FailedRuleTip],
) -> float:
    header_set = set(headers)
    skills_blob = _section_blob(text, tuple(SKILLS_HEADERS))
    skill_count = max(_count_skill_tokens(skills_blob), _count_skill_tokens(text))

    if job_description and job_description.strip():
        keywords = _extract_jd_keywords(job_description)
        if not keywords:
            return 0.5
        matched = sum(1 for kw in keywords if _keyword_matches(text, kw))
        ratio = matched / len(keywords)
        if ratio < 1.0:
            tips.append(
                FailedRuleTip(
                    "keyword_coverage",
                    f"{IMPROVEMENT_TIPS['keyword_coverage']} "
                    f"Matched {matched}/{len(keywords)} JD keywords.",
                )
            )
        return ratio

    has_skills_heading = bool(header_set & SKILLS_HEADERS) or bool(COMPETENCIES_RE.search(text))
    if has_skills_heading:
        heading_score = 1.0
    elif skill_count >= 5:
        heading_score = 0.85
    elif skill_count >= 3:
        heading_score = 0.7
    else:
        heading_score = 0.35
        tips.append(FailedRuleTip("skills_section", IMPROVEMENT_TIPS["skills_section"]))

    density_score = min(1.0, skill_count / 8.0)

    expanded = {m.upper() for m in EXPANSION_RE.findall(text)}
    bare = [
        acr
        for acr in TRACKED_ACRONYMS
        if re.search(rf"\b{re.escape(acr)}\b", text) and acr not in expanded
    ]
    acronym_score = 1.0 if len(bare) <= 2 else max(0.65, 1.0 - (len(bare) - 2) * 0.08)
    if len(bare) > 4:
        tips.append(
            FailedRuleTip(
                "acronym_expansion",
                f"{IMPROVEMENT_TIPS['acronym_expansion']} Missing: {', '.join(bare[:4])}.",
            )
        )

    # Diversity: reward varied skill tokens, not raw count inflation
    token_parts: list[str] = []
    for blob in (skills_blob, text[:3000]):
        for line in blob.splitlines():
            token_parts.extend(p.strip() for p in SKILL_SPLIT_RE.split(line) if p.strip())
    unique_tokens = {
        p.lower()
        for p in token_parts
        if 1 < len(p) <= 40 and not DATE_RE.fullmatch(p) and not EMAIL_RE.search(p)
    }
    diversity_score = min(1.0, len(unique_tokens) / 12.0)

    ratio = heading_score * 0.35 + density_score * 0.35 + diversity_score * 0.20 + acronym_score * 0.10
    # Hard cap when no JD — prevents token-density inflation
    return min(ratio, KEYWORD_NO_JD_CEILING)


def _score_layout_parsing(
    features: dict[str, Any],
    headers: list[str],
    violations: list[str],
    tips: list[FailedRuleTip],
) -> float:
    header_set = set(headers)
    col = int(features.get("column_count", 2))
    sidebar = bool(features.get("has_sidebar")) or (
        bool(features.get("has_bbox_multi_column")) and int(features.get("column_count", 1)) >= 2
    )
    has_table = bool(
        features.get("has_table") or features.get("has_implicit_table")
    )
    images = int(features.get("image_count", 0))
    ros = float(features.get("reading_order_score", 0.0))
    text = features.get("text_extraction_sample") or ""
    skill_count = _count_skill_tokens(text)

    cap = 1.0
    if "sidebar" in violations:
        cap = min(cap, 0.10)
    if "tabular_grid" in violations:
        cap = min(cap, 0.15)
    if "profile_picture" in violations:
        cap = min(cap, 0.08)

    checks: list[tuple[str, bool, float]] = [
        ("single_column", col == 1 and not sidebar, 0.30),
        ("no_tables", not has_table, 0.24),
        ("no_graphics", images == 0, 0.22),
        (
            "standard_headings",
            bool(header_set & EXPERIENCE_HEADERS)
            and bool(header_set & EDUCATION_HEADERS)
            and bool(header_set & SKILLS_HEADERS),
            0.14,
        ),
        ("reading_order", ros >= READING_ORDER_MIN, 0.10),
    ]

    score = 0.0
    for rule, ok, weight in checks:
        if ok:
            score += weight
        elif rule not in ("no_tables", "no_graphics", "single_column"):
            tips.append(FailedRuleTip(rule, IMPROVEMENT_TIPS.get(rule, IMPROVEMENT_TIPS[rule])))

    # Reading-order multiplicative penalization
    if ros < READING_ORDER_MIN:
        order_factor = max(0.35, ros / READING_ORDER_MIN)
        score *= order_factor

    return min(cap, score)


def _score_formatting_contact(
    features: dict[str, Any],
    spans: list[dict[str, Any]],
    tips: list[FailedRuleTip],
) -> float:
    text = features.get("text_extraction_sample") or ""
    scanned = bool(features.get("is_scanned"))
    has_email = bool(EMAIL_RE.search(text))
    has_phone = bool(PHONE_RE.search(text))
    body_contact = any(
        0.12 <= s["y_ratio"] <= 0.88 and (EMAIL_RE.search(s["text"]) or PHONE_RE.search(s["text"]))
        for s in spans
    )
    hidden = sum(1 for s in spans if _span_is_near_white(s["color"]) and len(s["text"].strip()) >= 2)

    families = {s["font"] for s in spans if s.get("font")}
    sizes = [s["size"] for s in spans if s.get("size", 0) > 0]
    safe_ratio = (
        len([f for f in families if f in WEB_SAFE_FONTS]) / len(families) if families else 0.75
    )
    size_ratio = (
        len([s for s in sizes if FONT_SIZE_MIN <= s <= FONT_SIZE_MAX]) / len(sizes) if sizes else 0.75
    )
    font_score = (safe_ratio + size_ratio) / 2.0

    score = 0.0
    if not scanned:
        score += 0.32
    else:
        tips.append(FailedRuleTip("scanned_pdf", IMPROVEMENT_TIPS["scanned_pdf"]))

    if has_email:
        score += 0.22
    else:
        tips.append(FailedRuleTip("contact_email", IMPROVEMENT_TIPS["contact_email"]))

    if has_phone:
        score += 0.22
    else:
        tips.append(FailedRuleTip("contact_phone", IMPROVEMENT_TIPS["contact_phone"]))

    if body_contact or (has_email and has_phone):
        score += 0.08
    elif not body_contact:
        tips.append(FailedRuleTip("contact_body_zone", IMPROVEMENT_TIPS["contact_body_zone"]))

    score += 0.16 * font_score
    if safe_ratio < 0.35:
        tips.append(FailedRuleTip("web_safe_fonts", IMPROVEMENT_TIPS["web_safe_fonts"]))
    if size_ratio < 0.45:
        tips.append(FailedRuleTip("font_size", IMPROVEMENT_TIPS["font_size"]))

    if hidden > 0:
        score *= 0.85
        tips.append(FailedRuleTip("hidden_text", IMPROVEMENT_TIPS["hidden_text"]))

    return min(1.0, score)


def evaluate_weighted_ats(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> WeightedATSResult:
    """Score a resume PDF using the weighted four-bucket model."""
    path = Path(pdf_path)
    feats = features if features is not None else extract_pdf_ats_features(path)
    spans, full_text = _extract_pdf_spans(path)
    text = full_text or _text_window(feats)
    headers = list(feats.get("section_headers_found") or [])
    ros = float(feats.get("reading_order_score", 1.0))

    tips: list[FailedRuleTip] = []
    violations, violation_tips = _detect_layout_antipatterns(feats, path)
    tips.extend(violation_tips)

    core_ratio = _score_core_experience_education(text, headers, tips)
    keyword_ratio = _score_keyword_skills(text, headers, job_description, tips)
    layout_ratio = _score_layout_parsing(feats, headers, violations, tips)
    format_ratio = _score_formatting_contact(feats, spans, tips)

    core_contrib = core_ratio * WEIGHT_CORE * 100
    keyword_contrib = keyword_ratio * WEIGHT_KEYWORDS * 100
    layout_contrib = layout_ratio * WEIGHT_LAYOUT * 100
    format_contrib = format_ratio * WEIGHT_FORMATTING * 100

    raw_score = core_contrib + keyword_contrib + layout_contrib + format_contrib
    flat_penalty, disqualified = _layout_penalty_and_disqualify(violations, ros)

    ats_score = int(round(raw_score - flat_penalty))
    ats_score = max(0, min(100, ats_score))

    score_ceiling: int | None = None
    if _has_layout_antipattern(feats, violations):
        if ats_score > LAYOUT_ANTIPATTERN_SCORE_CEILING:
            score_ceiling = LAYOUT_ANTIPATTERN_SCORE_CEILING
            ats_score = LAYOUT_ANTIPATTERN_SCORE_CEILING
            tips.append(FailedRuleTip("layout_score_ceiling", IMPROVEMENT_TIPS["layout_score_ceiling"]))

    pass_status = ats_score >= PASS_THRESHOLD and not disqualified

    if disqualified:
        tips.insert(0, FailedRuleTip("layout_disqualified", IMPROVEMENT_TIPS["layout_disqualified"]))

    category_scores = {
        "core_experience_education": CategoryScore(
            weight=WEIGHT_CORE,
            bucket_score=int(round(core_ratio * 100)),
            weighted_contribution=core_contrib,
        ),
        "keyword_skills_relevance": CategoryScore(
            weight=WEIGHT_KEYWORDS,
            bucket_score=int(round(keyword_ratio * 100)),
            weighted_contribution=keyword_contrib,
        ),
        "layout_parsing_compliance": CategoryScore(
            weight=WEIGHT_LAYOUT,
            bucket_score=int(round(layout_ratio * 100)),
            weighted_contribution=layout_contrib,
        ),
        "formatting_contact_info": CategoryScore(
            weight=WEIGHT_FORMATTING,
            bucket_score=int(round(format_ratio * 100)),
            weighted_contribution=format_contrib,
        ),
    }

    seen: set[str] = set()
    unique_tips: list[FailedRuleTip] = []
    for tip in tips:
        if tip.rule in seen:
            continue
        seen.add(tip.rule)
        unique_tips.append(tip)

    penalty_labels = [v for v in violations if v in {
        "sidebar", "tabular_grid", "profile_picture", "reading_order", "vector_graphics"
    }]
    if flat_penalty > 0:
        penalty_labels.append(f"flat_penalty_{flat_penalty}")
    if score_ceiling is not None:
        penalty_labels.append(f"score_ceiling_{score_ceiling}")

    return WeightedATSResult(
        ats_score=ats_score,
        pass_status=pass_status,
        category_scores=category_scores,
        failed_rules=unique_tips,
        layout_penalties=penalty_labels,
        disqualified=disqualified,
        score_ceiling_applied=score_ceiling,
        is_ats_parseable=pass_status,
        parsing_status="PASSED" if pass_status else "FAILED",
        failed_rule_keys=[t.rule for t in unique_tips],
    )
