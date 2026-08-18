"""
Resume optimization score (0–100) — HEURISTIC quality index.

This is **not** ATS pass/fail. It measures keyword match, acronym expansion, and
content completeness using equal-split heuristic weights documented in
ats_standards.py (OPT_WEIGHT_*). No vendor publishes an optimization formula.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.academic_ats_rules import EXPANSION_RE, _extract_jd_keywords, _keyword_in_resume
from app.services.pdf_spans import extract_pdf_spans
from app.services.ats_standards import (
    EDUCATION_HEADERS,
    EXPERIENCE_HEADERS,
    OPT_WEIGHT_ACRONYMS_NO_JD,
    OPT_WEIGHT_ACRONYMS_WITH_JD,
    OPT_WEIGHT_CONTENT_NO_JD,
    OPT_WEIGHT_CONTENT_WITH_JD,
    OPT_WEIGHT_KEYWORDS_WITH_JD,
    OPT_WEIGHT_SKILLS_NO_JD,
    SKILLS_HEADERS,
    TRACKED_ACRONYMS,
)
from app.services.feature_extractor import extract_pdf_ats_features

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
    r"coordinator|executive|accountant|nurse|teacher|administrator)\b",
    re.I,
)
COMPANY_HINT_RE = re.compile(
    r"\b(?:Inc\.?|LLC|Ltd\.?|Corp\.?|PLC|Limited|GmbH|Group|Bank|Hospital)\b",
    re.I,
)
DEGREE_RE = re.compile(
    r"\b(?:B\.?S\.?|B\.?A\.?|M\.?S\.?|M\.?B\.?A\.?|Ph\.?D\.?|Bachelor|Master|Doctorate)\b",
    re.I,
)
SKILL_SPLIT_RE = re.compile(r"[,;/|•·]|(?:\s{2,})")


@dataclass(frozen=True)
class OptimizationComponent:
    component_id: str
    score: int
    weight: float
    weighted_contribution: float
    details: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "component_id": self.component_id,
            "score": self.score,
            "weight": self.weight,
            "weighted_contribution": round(self.weighted_contribution, 2),
            "details": self.details,
        }


@dataclass
class OptimizationResult:
    optimization_score: int
    components: list[OptimizationComponent] = field(default_factory=list)
    is_heuristic: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "optimization_score": self.optimization_score,
            "is_heuristic": self.is_heuristic,
            "components": [c.as_dict() for c in self.components],
        }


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
            r"(?im)^\s*(?:Experience|Work Experience|Education|Skills|Projects|Summary)\s*:?\s*$",
            rest,
        )
        end = start + (nxt.start() if nxt else min(len(rest), max_chars))
        return text[start:end].strip()
    return ""


def _count_skills(text: str) -> int:
    parts: list[str] = []
    for line in text.splitlines():
        parts.extend(p.strip() for p in SKILL_SPLIT_RE.split(line) if p.strip())
    return len({p.lower() for p in parts if 1 < len(p) <= 40})


def _score_keywords(text: str, job_description: str | None) -> tuple[int, float, str]:
    if job_description and job_description.strip():
        keywords = _extract_jd_keywords(job_description)
        if not keywords:
            return 50, OPT_WEIGHT_KEYWORDS_WITH_JD, "No extractable JD keywords."
        matched = sum(1 for kw in keywords if _keyword_in_resume(text, kw))
        ratio = matched / len(keywords)
        return int(round(ratio * 100)), OPT_WEIGHT_KEYWORDS_WITH_JD, f"JD match {matched}/{len(keywords)}."

    headers_blob = _section_blob(text, tuple(SKILLS_HEADERS))
    count = max(_count_skills(headers_blob), _count_skills(text[:4000]))
    score = min(100, int(round(100 * count / 12)))
    return score, OPT_WEIGHT_SKILLS_NO_JD, f"Skill token diversity ({count} unique tokens)."


def _score_acronyms(text: str) -> tuple[int, float, str]:
    expanded = {m.upper() for m in EXPANSION_RE.findall(text)}
    bare = [
        acr
        for acr in TRACKED_ACRONYMS
        if re.search(rf"\b{re.escape(acr)}\b", text) and acr not in expanded
    ]
    score = max(0, 100 - len(bare) * 12)
    weight = OPT_WEIGHT_ACRONYMS_WITH_JD  # same ratio either branch
    return score, weight, f"{len(bare)} unexpanded acronym(s)."


def _score_content(text: str, headers: list[str]) -> tuple[int, float, str]:
    header_set = set(headers)
    exp = _section_blob(text, tuple(EXPERIENCE_HEADERS)) or text
    edu = _section_blob(text, tuple(EDUCATION_HEADERS)) or text
    checks = [
        bool(header_set & EXPERIENCE_HEADERS),
        bool(TITLE_HINT_RE.search(exp)),
        bool(COMPANY_HINT_RE.search(exp)),
        len(DATE_RE.findall(exp)) >= 1,
        bool(header_set & EDUCATION_HEADERS),
        bool(DEGREE_RE.search(edu)),
    ]
    ratio = sum(checks) / len(checks)
    return int(round(ratio * 100)), OPT_WEIGHT_CONTENT_WITH_JD, f"Content completeness {sum(checks)}/{len(checks)}."


def evaluate_optimization(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> OptimizationResult:
    """Compute heuristic optimization score (not ATS pass/fail)."""
    path = Path(pdf_path)
    feats = features if features is not None else extract_pdf_ats_features(path)
    _spans, full_text = extract_pdf_spans(path)
    text = full_text or feats.get("text_extraction_sample") or ""
    headers = list(feats.get("section_headers_found") or [])

    has_jd = bool(job_description and job_description.strip())
    kw_score, kw_w, kw_det = _score_keywords(text, job_description)
    acr_score, acr_w, acr_det = _score_acronyms(text)
    cnt_score, cnt_w, cnt_det = _score_content(text, headers)

    if has_jd:
        components = [
            OptimizationComponent("keywords", kw_score, kw_w, kw_score * kw_w, kw_det),
            OptimizationComponent("acronyms", acr_score, acr_w, acr_score * acr_w, acr_det),
            OptimizationComponent("content", cnt_score, cnt_w, cnt_score * cnt_w, cnt_det),
        ]
    else:
        acr_w = OPT_WEIGHT_ACRONYMS_NO_JD
        cnt_w = OPT_WEIGHT_CONTENT_NO_JD
        components = [
            OptimizationComponent("skills", kw_score, kw_w, kw_score * kw_w, kw_det),
            OptimizationComponent(
                "acronyms", acr_score, acr_w, acr_score * acr_w, acr_det
            ),
            OptimizationComponent(
                "content", cnt_score, cnt_w, cnt_score * cnt_w, cnt_det
            ),
        ]

    total = sum(c.weighted_contribution for c in components)
    return OptimizationResult(
        optimization_score=int(round(min(100.0, total))),
        components=components,
        is_heuristic=True,
    )
