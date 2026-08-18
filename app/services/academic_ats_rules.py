"""
Authenticated ATS rules — thin wrapper over parseability_scorer.

Per-rule citations live in app/services/ats_standards.py SOURCE_REFERENCES.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import fitz  # PyMuPDF

from app.services.ats_standards import (
    BODY_TEXT_PT_MIN,
    BODY_TEXT_PT_MAX,
    CONTACT_BODY_Y_MAX,
    CONTACT_BODY_Y_MIN,
    EDUCATION_HEADERS,
    EXPERIENCE_HEADERS,
    FONT_SAFE_MAJORITY_RATIO,
    NEAR_WHITE_RGB_THRESHOLD,
    SKILLS_HEADERS,
    TRACKED_ACRONYMS,
    WEB_SAFE_FONT_FAMILIES,
)
from app.services.feature_extractor import extract_pdf_ats_features
from app.services.parseability_scorer import evaluate_parseability

RuleId = Literal[
    "layout",
    "visuals",
    "contact_info",
    "fonts",
    "file_format",
    "keywords",
    "acronyms",
    "headings",
    "anti_spam",
    "margins",
    "bullets",
]

WEB_SAFE_FONTS = WEB_SAFE_FONT_FAMILIES
FONT_SIZE_MIN = BODY_TEXT_PT_MIN
FONT_SIZE_MAX = BODY_TEXT_PT_MAX
FONT_MAJORITY_THRESHOLD = FONT_SAFE_MAJORITY_RATIO
_NEAR_WHITE = NEAR_WHITE_RGB_THRESHOLD

EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]\d{3,4}(?:[\s.-]\d{3,4})?"
    r"|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]?\d{4}"
)

EXPANSION_RE = re.compile(
    r"[A-Za-z][A-Za-z\s&/-]{3,80}\s*\(\s*([A-Z]{2,8})\s*\)",
    re.I,
)


@dataclass(frozen=True)
class RuleCheck:
    rule_id: RuleId
    passed: bool
    details: str
    reference: str
    evaluated: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "details": self.details,
            "reference": self.reference,
            "evaluated": self.evaluated,
        }


@dataclass
class AcademicATSResult:
    is_ats_compliant: bool
    rules: dict[str, RuleCheck] = field(default_factory=dict)
    failed_rules: list[str] = field(default_factory=list)
    not_evaluated_rules: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "is_ats_compliant": self.is_ats_compliant,
            "rules": {k: v.as_dict() for k, v in self.rules.items()},
            "failed_rules": self.failed_rules,
            "not_evaluated_rules": self.not_evaluated_rules,
        }


def _normalize_font(name: str) -> str:
    n = name.strip()
    if "+" in n:
        n = n.split("+", 1)[1]
    n = re.sub(
        r"(?i)[-_]?(bold|italic|oblique|regular|medium|light|black|roman|mt|ps)$",
        "",
        n,
    )
    return re.sub(r"\s+", " ", n.strip("-_ ")).lower()


def _span_is_near_white(color: int) -> bool:
    if color == 0:
        return False
    r = (color >> 16) & 0xFF
    g = (color >> 8) & 0xFF
    b = color & 0xFF
    return r / 255.0 >= _NEAR_WHITE and g / 255.0 >= _NEAR_WHITE and b / 255.0 >= _NEAR_WHITE


def _extract_pdf_spans(path: Path) -> tuple[list[dict[str, Any]], str]:
    spans: list[dict[str, Any]] = []
    text_parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            ph = float(page.rect.height or 1)
            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", [])
            for block in blocks:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = (span.get("text") or "").strip()
                        if not txt:
                            continue
                        bbox = span.get("bbox") or [0, 0, 0, 0]
                        y_mid = (float(bbox[1]) + float(bbox[3])) / 2.0
                        spans.append(
                            {
                                "text": txt,
                                "font": _normalize_font(str(span.get("font") or "")),
                                "size": float(span.get("size") or 0),
                                "color": int(span.get("color") or 0),
                                "y_ratio": y_mid / ph,
                            }
                        )
            text_parts.append(page.get_text("text") or "")
    return spans, "\n".join(text_parts)


def _check_layout(features: dict[str, Any]) -> RuleCheck:
    col = int(features.get("column_count", 2))
    sidebar = bool(features.get("has_sidebar"))
    if col == 1 and not sidebar:
        return RuleCheck(
            "layout",
            True,
            "Single-column layout with no sidebar zones.",
            "MIT CAPD (ATS Resume Formatting Guidelines)",
        )
    if sidebar:
        return RuleCheck(
            "layout",
            False,
            "Sidebar or text-box column detected.",
            "MIT CAPD (ATS Resume Formatting Guidelines)",
        )
    return RuleCheck(
        "layout",
        False,
        f"Multi-column layout detected (column_count={col}).",
        "MIT CAPD (ATS Resume Formatting Guidelines)",
    )


def _check_visuals(features: dict[str, Any]) -> RuleCheck:
    has_table = bool(features.get("has_table") or features.get("has_implicit_table"))
    images = int(features.get("image_count", 0))
    issues = []
    if has_table:
        issues.append("tables/grids")
    if images > 0:
        issues.append(f"{images} embedded image(s)/graphics")
    if issues:
        return RuleCheck(
            "visuals",
            False,
            "Visual parsing risk: " + ", ".join(issues) + ".",
            "UIC Career Services (Resume Parsing Research)",
        )
    return RuleCheck(
        "visuals",
        True,
        "No tables, charts, graphics, icons, or photos detected.",
        "UIC Career Services (Resume Parsing Research)",
    )


def _check_contact(features: dict[str, Any], spans: list[dict[str, Any]]) -> RuleCheck:
    text = features.get("text_extraction_sample") or ""
    has_email = bool(EMAIL_RE.search(text))
    has_phone = bool(PHONE_RE.search(text))
    if not has_email or not has_phone:
        missing = []
        if not has_email:
            missing.append("email")
        if not has_phone:
            missing.append("phone")
        return RuleCheck(
            "contact_info",
            False,
            f"Missing {', '.join(missing)} in extractable body text.",
            "Columbia University (ATS Optimization Guide)",
        )

    body_hits = any(
        0.12 <= s["y_ratio"] <= 0.88 and (EMAIL_RE.search(s["text"]) or PHONE_RE.search(s["text"]))
        for s in spans
    )
    header_footer_only = not body_hits
    if header_footer_only:
        return RuleCheck(
            "contact_info",
            False,
            "Contact details appear only in header/footer zones, not the main body.",
            "Columbia University (ATS Optimization Guide)",
        )
    return RuleCheck(
        "contact_info",
        True,
        "Email and phone found in primary body text.",
        "Columbia University (ATS Optimization Guide)",
    )


def _check_fonts(spans: list[dict[str, Any]]) -> RuleCheck:
    """Pass when a majority of spans use web-safe families and ~10-12pt sizes."""
    if not spans:
        return RuleCheck(
            "fonts",
            False,
            "No font spans extracted.",
            "University of Pittsburgh (Parsing Considerations)",
        )
    span_families = [s["font"] for s in spans if s.get("font")]
    sizes = [s["size"] for s in spans if s.get("size", 0) > 0]
    if not span_families or not sizes:
        return RuleCheck(
            "fonts",
            False,
            "No font spans extracted.",
            "University of Pittsburgh (Parsing Considerations)",
        )

    safe_ratio = sum(1 for f in span_families if f in WEB_SAFE_FONTS) / len(span_families)
    size_ratio = sum(1 for s in sizes if FONT_SIZE_MIN <= s <= FONT_SIZE_MAX) / len(sizes)
    families = {f for f in span_families if f}
    unsafe = sorted(f for f in families if f not in WEB_SAFE_FONTS)
    bad_sizes = sorted({round(s, 1) for s in sizes if s < FONT_SIZE_MIN or s > FONT_SIZE_MAX})

    if safe_ratio >= FONT_MAJORITY_THRESHOLD and size_ratio >= FONT_MAJORITY_THRESHOLD:
        return RuleCheck(
            "fonts",
            True,
            f"Majority web-safe fonts ({safe_ratio:.0%}) and ~10-12pt sizes ({size_ratio:.0%}).",
            "University of Pittsburgh (Parsing Considerations)",
        )

    issues: list[str] = []
    if safe_ratio < FONT_MAJORITY_THRESHOLD:
        issues.append(f"web-safe {safe_ratio:.0%} (need {FONT_MAJORITY_THRESHOLD:.0%}+)")
        if unsafe:
            issues.append(f"non-safe families: {unsafe[:4]}")
    if size_ratio < FONT_MAJORITY_THRESHOLD:
        issues.append(f"10-12pt coverage {size_ratio:.0%} (need {FONT_MAJORITY_THRESHOLD:.0%}+)")
        if bad_sizes:
            issues.append(f"out-of-range sizes: {bad_sizes[:6]}")
    return RuleCheck(
        "fonts",
        False,
        "; ".join(issues) + ".",
        "University of Pittsburgh (Parsing Considerations)",
    )


def _check_file_format(features: dict[str, Any]) -> RuleCheck:
    if features.get("is_scanned"):
        return RuleCheck(
            "file_format",
            False,
            "Image-based/scanned PDF with insufficient selectable text.",
            "Columbia University (ATS Optimization Guide)",
        )
    return RuleCheck(
        "file_format",
        True,
        "Standard text-based PDF with selectable text layer.",
        "Columbia University (ATS Optimization Guide)",
    )


JD_KEYWORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+#./-]{1,40}\b")

KEYWORD_SYNONYMS: dict[str, tuple[str, ...]] = {
    "javascript": ("js", "ecmascript", "node", "nodejs", "node.js"),
    "python": ("py", "django", "flask"),
    "amazon web services": ("aws",),
    "machine learning": ("ml", "deep learning", "dl"),
    "natural language processing": ("nlp",),
    "structured query language": ("sql",),
    "hypertext markup language": ("html",),
    "cascading style sheets": ("css",),
}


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


def _keyword_in_resume(resume_text: str, keyword: str) -> bool:
    text = resume_text.lower()
    if re.search(rf"\b{re.escape(keyword)}\b", text):
        return True
    for canonical, aliases in KEYWORD_SYNONYMS.items():
        if keyword == canonical or keyword in aliases:
            return any(re.search(rf"\b{re.escape(v)}\b", text) for v in (canonical, *aliases))
    return False


def _check_keywords(text: str, job_description: str | None) -> RuleCheck:
    if not job_description or not job_description.strip():
        return RuleCheck(
            "keywords",
            True,
            "Skipped: no job description supplied.",
            "Harvard HR / Columbia CCE (Semantic Keyword Studies)",
            evaluated=False,
        )
    keywords = _extract_jd_keywords(job_description)
    if not keywords:
        return RuleCheck(
            "keywords",
            False,
            "Job description supplied but no matchable keywords were extracted.",
            "Harvard HR / Columbia CCE (Semantic Keyword Studies)",
        )
    matched = sum(1 for kw in keywords if _keyword_in_resume(text, kw))
    ratio = matched / len(keywords)
    passed = ratio >= 0.50
    return RuleCheck(
        "keywords",
        passed,
        f"Matched {matched}/{len(keywords)} JD keywords ({ratio:.0%}).",
        "Harvard HR / Columbia CCE (Semantic Keyword Studies)",
    )


def _check_acronyms(text: str) -> RuleCheck:
    expanded = {m.upper() for m in EXPANSION_RE.findall(text)}
    bare: list[str] = []
    for acr in TRACKED_ACRONYMS:
        if re.search(rf"\b{re.escape(acr)}\b", text) and acr not in expanded:
            bare.append(acr)
    if bare:
        return RuleCheck(
            "acronyms",
            False,
            f"Acronym(s) without full-name expansion: {bare[:6]}.",
            "MIT CAPD (Keyword Mapping Rules)",
        )
    return RuleCheck(
        "acronyms",
        True,
        "No unexpanded tracked acronyms detected.",
        "MIT CAPD (Keyword Mapping Rules)",
    )


def _check_headings(features: dict[str, Any]) -> RuleCheck:
    headers = set(features.get("section_headers_found") or [])
    has_exp = bool(headers & EXPERIENCE_HEADERS)
    has_edu = bool(headers & EDUCATION_HEADERS)
    has_skills = bool(headers & SKILLS_HEADERS)
    if has_exp and has_edu and has_skills:
        return RuleCheck(
            "headings",
            True,
            f"Standard Work Experience, Education, and Skills headings found: {sorted(headers)}.",
            "UIC Career Services (Standard Parsing Categories)",
        )
    missing = []
    if not has_exp:
        missing.append("Work Experience")
    if not has_edu:
        missing.append("Education")
    if not has_skills:
        missing.append("Skills")
    return RuleCheck(
        "headings",
        False,
        f"Missing standard heading(s): {', '.join(missing)}.",
        "UIC Career Services (Standard Parsing Categories)",
    )


def _check_anti_spam(spans: list[dict[str, Any]]) -> RuleCheck:
    hidden = [
        s["text"][:40]
        for s in spans
        if _span_is_near_white(s["color"]) and len(s["text"].strip()) >= 2
    ]
    if hidden:
        return RuleCheck(
            "anti_spam",
            False,
            f"Near-white/hidden text span(s) detected ({len(hidden)}); modern ATS may flag as spam.",
            "Workday / Greenhouse (Anti-Spam Parsing Standards)",
        )
    return RuleCheck(
        "anti_spam",
        True,
        "No hidden/near-white text spans detected.",
        "Workday / Greenhouse (Anti-Spam Parsing Standards)",
    )


def evaluate_academic_ats_rules(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> AcademicATSResult:
    """Evaluate parseability gates (+ keyword rule status when JD supplied)."""
    _ = job_description
    path = Path(pdf_path)
    feats = features if features is not None else extract_pdf_ats_features(path)
    parse = evaluate_parseability(path, features=feats)

    rules: dict[str, RuleCheck] = {
        g.gate_id: RuleCheck(
            g.gate_id,  # type: ignore[arg-type]
            g.passed,
            g.details,
            g.reference,
        )
        for g in parse.gates
    }
    rules["keywords"] = RuleCheck(
        "keywords",
        True,
        "Keywords evaluated in optimization layer; omitted from binary parseability.",
        "Harvard HR / Columbia CCE (Semantic Keyword Studies)",
        evaluated=False,
    )
    rules["acronyms"] = RuleCheck(
        "acronyms",
        True,
        "Acronyms evaluated in optimization layer; omitted from binary parseability.",
        "MIT CAPD (Keyword Mapping Rules)",
        evaluated=False,
    )

    failed = list(parse.failed_gate_ids)
    return AcademicATSResult(
        is_ats_compliant=parse.parseability_pass,
        rules=rules,
        failed_rules=failed,
        not_evaluated_rules=["keywords", "acronyms"],
    )


def academic_result_to_pred(result: AcademicATSResult) -> Literal["ATS", "Non-ATS"]:
    return "ATS" if result.is_ats_compliant else "Non-ATS"
