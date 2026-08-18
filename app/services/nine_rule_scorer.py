"""
Nine authenticated ATS rule scorecard.

Maps 1:1 to university / enterprise parsing research categories:
  layout, visuals, contact_info, fonts, file_format, keywords,
  acronyms, headings, anti_spam

Pass logic:
  - Critical rules (layout, visuals, file_format, headings) must all pass.
  - Keywords skipped when no job description is supplied.
  - ats_score = % of evaluated rules passed (0-100).
  - pass_status when critical rules pass and ats_score >= PASS_THRESHOLD.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.academic_ats_rules import (
    RuleCheck,
    evaluate_academic_ats_rules,
)
from app.services.feature_extractor import extract_pdf_ats_features
from app.services.weighted_ats_scorer import CategoryScore, FailedRuleTip

PASS_THRESHOLD = 75

CRITICAL_RULES = frozenset({"layout", "visuals", "file_format", "headings"})

RULE_TIPS: dict[str, str] = {
    "layout": "Use a single-column layout. Avoid sidebars and text boxes.",
    "visuals": "Remove tables, charts, graphics, icons, and photos.",
    "contact_info": "Place email and phone in the main body, not header/footer zones.",
    "fonts": "Use Arial, Calibri, or Times New Roman at 10-12pt for most text.",
    "file_format": "Upload a text-based PDF with selectable text, not a scanned image export.",
    "keywords": "Mirror skills and tools from the job description in your resume.",
    "acronyms": "Expand acronyms once: Natural Language Processing (NLP).",
    "headings": "Use standard headings: Work Experience, Education, Skills.",
    "anti_spam": "Remove hidden or near-white text — ATS may flag it as spam.",
}


@dataclass
class NineRuleResult:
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
    rules: dict[str, RuleCheck] = field(default_factory=dict)


def _tip_for_rule(rule_id: str, check: RuleCheck) -> FailedRuleTip:
    base = RULE_TIPS.get(rule_id, check.details)
    if check.passed:
        return FailedRuleTip(rule_id, base)
    return FailedRuleTip(rule_id, f"{base} {check.details}")


def evaluate_nine_rule_ats(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> NineRuleResult:
    """Score a resume using the nine authenticated ATS rules only."""
    path = Path(pdf_path)
    feats = features if features is not None else extract_pdf_ats_features(path)
    academic = evaluate_academic_ats_rules(path, features=feats, job_description=job_description)
    rules = academic.rules

    evaluated = [rid for rid, chk in rules.items() if chk.evaluated]
    passed = [rid for rid in evaluated if rules[rid].passed]
    failed = [rid for rid in evaluated if not rules[rid].passed]
    weight = 1.0 / len(evaluated) if evaluated else 0.0

    category_scores: dict[str, CategoryScore] = {}
    for rule_id in evaluated:
        chk = rules[rule_id]
        bucket = 100 if chk.passed else 0
        category_scores[rule_id] = CategoryScore(
            weight=round(weight, 4),
            bucket_score=bucket,
            weighted_contribution=bucket * weight,
        )

    ats_score = int(round(100 * len(passed) / len(evaluated))) if evaluated else 0

    critical_failed = [r for r in CRITICAL_RULES if r in failed]
    pass_status = not critical_failed and ats_score >= PASS_THRESHOLD

    tips = [_tip_for_rule(rid, rules[rid]) for rid in failed]

    return NineRuleResult(
        ats_score=ats_score,
        pass_status=pass_status,
        category_scores=category_scores,
        failed_rules=tips,
        layout_penalties=critical_failed,
        disqualified=bool(critical_failed),
        score_ceiling_applied=None,
        is_ats_parseable=pass_status,
        parsing_status="PASSED" if pass_status else "FAILED",
        failed_rule_keys=failed,
        rules=rules,
    )
