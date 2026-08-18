"""
ATS parseability evaluation — hard gates + soft structural confidence.

Hard gates (binary): file_format, layout, visuals — break extraction outright.
Soft gates (0–1): contact, fonts, margins, headings, bullets, anti_spam — degrade
parse quality but do not single-handedly fail a resume.

pass_status = all(hard gates pass) AND structural_confidence >= THRESHOLD
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.services.pdf_spans import EMAIL_RE, PHONE_RE, extract_pdf_spans
from app.services.ats_standards import (
    ANTI_SPAM_HEADER_FOOTER_Y_MAX,
    ANTI_SPAM_HEADER_FOOTER_Y_MIN,
    BODY_TEXT_HARD_FAIL_BELOW_PT,
    BODY_TEXT_PT_MAX,
    BODY_TEXT_PT_MIN,
    BORDERLINE_MARGIN,
    CONTACT_BODY_Y_MAX,
    CONTACT_BODY_Y_MIN,
    EDUCATION_HEADERS,
    EXPERIENCE_HEADERS,
    FONT_SIZE_COMPARE_EPSILON_PT,
    MARGIN_MINIMUM_INCHES,
    NEAR_WHITE_RGB_THRESHOLD,
    SECTION_HEADING_PT_MIN,
    SKILLS_HEADERS,
    SOURCE_REFERENCES,
    STRUCTURAL_CONFIDENCE_THRESHOLD,
    STRUCTURAL_CONFIDENCE_WEIGHTS,
    VISUAL_CORNER_IMAGE_MIN_AREA_PCT,
    VISUAL_IMAGE_MIN_AREA_PCT,
    WEB_SAFE_FONT_FAMILIES,
)
from app.services.feature_extractor import extract_pdf_ats_features

GateTier = Literal["hard", "soft"]
ConfidenceZone = Literal["clear_pass", "borderline", "clear_fail"]


def classify_confidence_zone(
    hard_pass: bool,
    confidence: float,
    threshold: float | None = None,
    margin: float | None = None,
) -> tuple[ConfidenceZone, str | None]:
    """Map structural confidence to a pass/fail certainty band."""
    thr = threshold if threshold is not None else STRUCTURAL_CONFIDENCE_THRESHOLD
    m = margin if margin is not None else BORDERLINE_MARGIN
    if not hard_pass:
        return "clear_fail", None
    if confidence >= thr + m:
        return "clear_pass", None
    if confidence < thr - m:
        return "clear_fail", None
    note = (
        "This resume is close to the pass/fail boundary — review the soft-gate details "
        "before relying on this result."
    )
    return "borderline", note


@dataclass(frozen=True)
class ParseabilityGate:
    gate_id: str
    passed: bool
    details: str
    reference: str
    tier: GateTier = "hard"
    soft_score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gate_id": self.gate_id,
            "passed": self.passed,
            "details": self.details,
            "reference": self.reference,
            "tier": self.tier,
        }
        if self.soft_score is not None:
            out["soft_score"] = round(self.soft_score, 3)
        return out


@dataclass
class ParseabilityResult:
    parseability_pass: bool
    structural_confidence: float
    structural_confidence_threshold: float
    confidence_zone: ConfidenceZone = "clear_fail"
    parseability_note: str | None = None
    gates: list[ParseabilityGate] = field(default_factory=list)
    failed_gate_ids: list[str] = field(default_factory=list)
    failed_hard_gate_ids: list[str] = field(default_factory=list)
    soft_gate_scores: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "parseability_pass": self.parseability_pass,
            "structural_confidence": round(self.structural_confidence, 3),
            "structural_confidence_threshold": self.structural_confidence_threshold,
            "confidence_zone": self.confidence_zone,
            "parseability_note": self.parseability_note,
            "gates": [g.as_dict() for g in self.gates],
            "failed_gate_ids": self.failed_gate_ids,
            "failed_hard_gate_ids": self.failed_hard_gate_ids,
            "soft_gate_scores": {k: round(v, 3) for k, v in self.soft_gate_scores.items()},
        }


def _ref(gate_id: str) -> str:
    return SOURCE_REFERENCES.get(gate_id, "See ats_standards.py")


def _span_is_near_white(color: int) -> bool:
    if color == 0:
        return False
    r, g, b = (color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF
    return (
        r / 255.0 >= NEAR_WHITE_RGB_THRESHOLD
        and g / 255.0 >= NEAR_WHITE_RGB_THRESHOLD
        and b / 255.0 >= NEAR_WHITE_RGB_THRESHOLD
    )


def _body_zone_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from app.services.ats_standards import SECTION_HEADING_PT_MIN

    body: list[dict[str, Any]] = []
    for s in spans:
        size = float(s.get("size", 0) or 0)
        if size <= 0 or size >= SECTION_HEADING_PT_MIN:
            continue
        y = float(s.get("y_ratio", 0.5))
        if y < 0.08 or y > 0.94:
            continue
        text = (s.get("text") or "").strip()
        if len(text) < 3:
            continue
        body.append(s)
    return body


def _font_size_ok(size: float) -> bool:
    """PDF engines often report 9.5pt for nominally 10pt body copy — round before range check."""
    rounded = round(float(size), 1)
    return BODY_TEXT_PT_MIN <= rounded <= BODY_TEXT_PT_MAX


def _gate_file_format(features: dict[str, Any]) -> ParseabilityGate:
    if features.get("is_scanned"):
        return ParseabilityGate(
            "file_format",
            False,
            "Image-based or scanned PDF — insufficient selectable text layer.",
            _ref("file_format"),
            tier="hard",
        )
    return ParseabilityGate(
        "file_format",
        True,
        "Text-based PDF with selectable text.",
        _ref("file_format"),
        tier="hard",
    )


def _gate_layout(features: dict[str, Any]) -> ParseabilityGate:
    col = int(features.get("column_count", 1))
    sidebar = bool(features.get("has_sidebar") or features.get("has_word_sidebar"))
    bbox_multi = bool(features.get("has_bbox_multi_column"))
    if sidebar:
        detail = "Sidebar or text-box column detected."
        if features.get("has_word_sidebar") and not features.get("has_sidebar"):
            detail = "Side-by-side text column layout detected (sidebar-style bands)."
        return ParseabilityGate(
            "layout",
            False,
            detail,
            _ref("layout"),
            tier="hard",
        )
    if col >= 2 and bbox_multi:
        return ParseabilityGate(
            "layout",
            False,
            f"Multi-column layout detected (column_count={col}, sustained dual columns).",
            _ref("layout"),
            tier="hard",
        )
    return ParseabilityGate(
        "layout",
        True,
        "Single-column layout with no sidebar zones.",
        _ref("layout"),
        tier="hard",
    )


def _has_significant_images(features: dict[str, Any]) -> bool:
    sig = int(features.get("significant_image_count", 0))
    if sig > 0:
        return True
    for img in features.get("image_details") or []:
        area = float(img.get("area_pct", 0))
        position = img.get("position")
        if area >= VISUAL_IMAGE_MIN_AREA_PCT:
            return True
        if position == "corner" and area >= VISUAL_CORNER_IMAGE_MIN_AREA_PCT:
            return True
        if img.get("overlaps_text") and position in {"center", "other"}:
            return True
    return False


def _gate_visuals(features: dict[str, Any]) -> ParseabilityGate:
    max_cols = int(features.get("max_table_columns", 0))
    has_table = bool(features.get("has_table"))
    has_implicit = bool(features.get("has_implicit_table"))
    has_grid_table = has_table and max_cols >= 3
    has_structured_grid = has_implicit and int(features.get("column_count", 1)) >= 2
    has_tabular_combo = has_table and has_implicit
    has_picture_table = has_table and int(features.get("image_count", 0)) > 0
    has_picture_implicit = has_implicit and int(features.get("image_count", 0)) > 0
    significant = _has_significant_images(features)
    images = int(features.get("image_count", 0))
    issues: list[str] = []
    if has_grid_table or has_structured_grid or has_tabular_combo:
        issues.append("tables/grids")
    if has_picture_table or has_picture_implicit:
        issues.append("tabular/picture layout")
    if significant:
        issues.append(f"{images} embedded image(s)/graphics")
    if issues:
        return ParseabilityGate(
            "visuals",
            False,
            "Visual parsing risk: " + ", ".join(issues) + ".",
            _ref("visuals"),
            tier="hard",
        )
    return ParseabilityGate(
        "visuals",
        True,
        "No tables, charts, graphics, icons, or photos detected.",
        _ref("visuals"),
        tier="hard",
    )


def _contact_zones(spans: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    email_zone: str | None = None
    phone_zone: str | None = None
    for s in spans:
        txt = s.get("text") or ""
        y = float(s.get("y_ratio", 0.5))
        if CONTACT_BODY_Y_MIN <= y <= CONTACT_BODY_Y_MAX:
            zone = "body"
        elif y < CONTACT_BODY_Y_MIN:
            zone = "header"
        else:
            zone = "footer"
        if EMAIL_RE.search(txt):
            email_zone = zone
        if PHONE_RE.search(txt):
            phone_zone = zone
    return email_zone, phone_zone


def _score_contact(features: dict[str, Any], spans: list[dict[str, Any]]) -> float:
    text = features.get("text_extraction_sample") or ""
    has_email = bool(EMAIL_RE.search(text))
    has_phone = bool(PHONE_RE.search(text))
    if not has_email or not has_phone:
        return 0.0
    email_zone, phone_zone = _contact_zones(spans)
    if email_zone == "body" and phone_zone == "body":
        return 1.0
    zones = {email_zone, phone_zone}
    if "body" in zones:
        return 0.6
    if email_zone and phone_zone:
        return 0.3
    return 0.0


def _gate_contact(features: dict[str, Any], spans: list[dict[str, Any]]) -> ParseabilityGate:
    score = _score_contact(features, spans)
    email_zone, phone_zone = _contact_zones(spans)
    text = features.get("text_extraction_sample") or ""
    has_email = bool(EMAIL_RE.search(text))
    has_phone = bool(PHONE_RE.search(text))

    if score == 0.0:
        if not has_email or not has_phone:
            missing = [x for x, ok in (("email", has_email), ("phone", has_phone)) if not ok]
            details = f"Missing {', '.join(missing)} in extractable text."
        else:
            details = "Contact details appear only in header/footer zones, not the main body."
    elif score == 1.0:
        details = "Email and phone found in primary body text."
    elif score == 0.6:
        details = (
            f"Contact partially in body (email={email_zone or 'missing'}, "
            f"phone={phone_zone or 'missing'})."
        )
    else:
        details = (
            f"Contact present in header/footer only (email={email_zone or 'missing'}, "
            f"phone={phone_zone or 'missing'})."
        )

    return ParseabilityGate(
        "contact_info",
        score >= 0.6,
        details,
        _ref("contact_info"),
        tier="soft",
        soft_score=score,
    )


def _score_fonts(spans: list[dict[str, Any]]) -> float:
    body = _body_zone_spans(spans)
    if not body:
        return 0.0
    good = sum(
        1
        for s in body
        if s.get("font") in WEB_SAFE_FONT_FAMILIES and _font_size_ok(float(s.get("size", 0) or 0))
    )
    return good / len(body)


def _gate_fonts(spans: list[dict[str, Any]]) -> ParseabilityGate:
    score = _score_fonts(spans)
    if not spans:
        return ParseabilityGate("fonts", False, "No font spans extracted.", _ref("fonts"), tier="soft", soft_score=0.0)

    body = _body_zone_spans(spans)
    sub_10 = sorted(
        {
            round(float(s.get("size", 0) or 0), 1)
            for s in body
            if round(float(s.get("size", 0) or 0), 1)
            < BODY_TEXT_HARD_FAIL_BELOW_PT - FONT_SIZE_COMPARE_EPSILON_PT
        }
    )[:8]
    unsafe = sorted({s.get("font") for s in body if s.get("font") not in WEB_SAFE_FONT_FAMILIES})[:5]

    if score >= 0.6:
        details = f"Body-zone fonts {score:.0%} web-safe and 10–12pt."
    elif sub_10:
        details = f"Sub-10pt body-zone text ({sub_10}pt); web-safe+size ratio {score:.0%}."
    elif unsafe:
        details = f"Non web-safe body fonts {unsafe}; web-safe+size ratio {score:.0%}."
    else:
        details = f"Body-zone web-safe+size ratio {score:.0%}."

    return ParseabilityGate(
        "fonts",
        score >= 0.6,
        details,
        _ref("fonts"),
        tier="soft",
        soft_score=score,
    )


def _score_margins(features: dict[str, Any]) -> float:
    margins = features.get("margin_inches") or {}
    min_side = float(margins.get("min_side_inches", 0.0))
    if min_side >= 1.0:
        return 1.0
    if min_side >= 0.5:
        return 0.7
    if min_side >= 0.25:
        return 0.3
    return 0.0


def _gate_margins(features: dict[str, Any]) -> ParseabilityGate:
    margins = features.get("margin_inches") or {}
    score = _score_margins(features)
    min_side = margins.get("min_side_inches", 0.0)
    sides = margins.get("sides") or {}
    if score < 0.7:
        details = (
            f"Content margin below {MARGIN_MINIMUM_INCHES}\" minimum "
            f"(tightest side ≈ {min_side:.2f}\", score={score:.2f})."
        )
    else:
        details = (
            f"Margins OK (min ≈ {min_side:.2f}\", score={score:.2f}). "
            f"L={sides.get('left', 0):.2f}\" R={sides.get('right', 0):.2f}\"."
        )
    return ParseabilityGate(
        "margins",
        score >= 0.7,
        details,
        _ref("margins"),
        tier="soft",
        soft_score=score,
    )


def _score_headings(features: dict[str, Any]) -> float:
    headers = set(features.get("section_headers_found") or [])
    found = sum(
        1
        for headers_set in (EXPERIENCE_HEADERS, EDUCATION_HEADERS, SKILLS_HEADERS)
        if headers & headers_set
    )
    return found / 3.0


def _gate_headings(features: dict[str, Any]) -> ParseabilityGate:
    headers = set(features.get("section_headers_found") or [])
    score = _score_headings(features)
    missing: list[str] = []
    if not (headers & EXPERIENCE_HEADERS):
        missing.append("Work Experience")
    if not (headers & EDUCATION_HEADERS):
        missing.append("Education")
    if not (headers & SKILLS_HEADERS):
        missing.append("Skills")
    if missing:
        details = f"Missing standard heading(s): {', '.join(missing)} (score={score:.2f})."
    else:
        details = f"Standard headings found: {sorted(headers)} (score={score:.2f})."
    return ParseabilityGate(
        "headings",
        score >= 0.66,
        details,
        _ref("headings"),
        tier="soft",
        soft_score=score,
    )


def _score_bullets(features: dict[str, Any]) -> float:
    total = int(features.get("total_bullet_lines", 0))
    bad = int(features.get("non_standard_bullet_lines", 0))
    if total == 0:
        return 1.0
    return max(0.0, 1.0 - (bad / total))


def _gate_bullets(features: dict[str, Any]) -> ParseabilityGate:
    score = _score_bullets(features)
    if features.get("has_non_standard_bullets"):
        examples = features.get("non_standard_bullet_examples") or []
        hint = f" Examples: {examples[:3]}." if examples else ""
        details = f"Non-standard bullet glyphs detected (score={score:.2f})." + hint
    else:
        details = f"Bullet characters are standard (score={score:.2f})."
    return ParseabilityGate(
        "bullets",
        score >= 0.8,
        details,
        _ref("bullets"),
        tier="soft",
        soft_score=score,
    )


def _hidden_spans(spans: list[dict[str, Any]]) -> list[str]:
    hidden: list[str] = []
    for s in spans:
        y = float(s.get("y_ratio", 0.5))
        size = float(s.get("size", 0) or 0)
        if y < ANTI_SPAM_HEADER_FOOTER_Y_MIN or y > ANTI_SPAM_HEADER_FOOTER_Y_MAX:
            continue
        if size >= SECTION_HEADING_PT_MIN:
            continue
        if _span_is_near_white(s["color"]) and len(s["text"].strip()) >= 2:
            hidden.append(s["text"][:40])
    return hidden


def _score_anti_spam(spans: list[dict[str, Any]]) -> float:
    hidden = _hidden_spans(spans)
    if not hidden:
        return 1.0
    return max(0.0, 1.0 - 0.15 * len(hidden))


def _gate_anti_spam(spans: list[dict[str, Any]]) -> ParseabilityGate:
    hidden = _hidden_spans(spans)
    score = _score_anti_spam(spans)
    if hidden:
        details = f"Near-white/hidden text spans in body ({len(hidden)}, score={score:.2f})."
    else:
        details = f"No hidden/near-white text spans detected (score={score:.2f})."
    return ParseabilityGate(
        "anti_spam",
        score >= 0.85,
        details,
        _ref("anti_spam"),
        tier="soft",
        soft_score=score,
    )


def _structural_confidence(soft_scores: dict[str, float]) -> float:
    total_weight = sum(STRUCTURAL_CONFIDENCE_WEIGHTS.values())
    if total_weight <= 0:
        return 0.0
    return sum(soft_scores[gid] * STRUCTURAL_CONFIDENCE_WEIGHTS[gid] for gid in soft_scores) / total_weight


def evaluate_parseability(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    confidence_threshold: float | None = None,
) -> ParseabilityResult:
    """Evaluate hard + soft parseability gates for a resume PDF."""
    path = Path(pdf_path)
    feats = features if features is not None else extract_pdf_ats_features(path)
    spans, _full_text = extract_pdf_spans(path)

    gates = [
        _gate_file_format(feats),
        _gate_layout(feats),
        _gate_visuals(feats),
        _gate_contact(feats, spans),
        _gate_fonts(spans),
        _gate_margins(feats),
        _gate_headings(feats),
        _gate_bullets(feats),
        _gate_anti_spam(spans),
    ]

    hard_failed = [g.gate_id for g in gates if g.tier == "hard" and not g.passed]
    soft_scores = {g.gate_id: float(g.soft_score or 0.0) for g in gates if g.tier == "soft"}
    confidence = _structural_confidence(soft_scores)
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else STRUCTURAL_CONFIDENCE_THRESHOLD
    )

    passed = len(hard_failed) == 0 and confidence >= threshold
    hard_pass = len(hard_failed) == 0
    zone, note = classify_confidence_zone(hard_pass, confidence, threshold)
    failed_ids = list(hard_failed)
    if confidence < threshold:
        failed_ids.extend(
            gid for gid, sc in soft_scores.items() if sc < threshold and gid not in failed_ids
        )

    return ParseabilityResult(
        parseability_pass=passed,
        structural_confidence=confidence,
        structural_confidence_threshold=threshold,
        confidence_zone=zone,
        parseability_note=note,
        gates=gates,
        failed_gate_ids=failed_ids,
        failed_hard_gate_ids=hard_failed,
        soft_gate_scores=soft_scores,
    )
