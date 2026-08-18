"""Shared helpers for parseability FN/FP audit scripts."""

from __future__ import annotations

import re
from typing import Any

from app.services.ats_standards import (
    CONTACT_BODY_Y_MAX,
    CONTACT_BODY_Y_MIN,
    EDUCATION_HEADERS,
    EXPERIENCE_HEADERS,
    SKILLS_HEADERS,
    WEB_SAFE_FONT_FAMILIES,
)

_SUBSET_ARTIFACT_RE = re.compile(r"^[A-Z]{6}\+", re.I)
_FOOTER_SUFFIX_RE = re.compile(r"(?i)[-_](footer|header|footnote|endnote)$")


def contact_raw(features: dict[str, Any], spans: list[dict[str, Any]], email_re, phone_re) -> dict[str, Any]:
    text = features.get("text_extraction_sample") or ""
    email_in_text = bool(email_re.search(text))
    phone_in_text = bool(phone_re.search(text))

    email_spans: list[dict[str, Any]] = []
    phone_spans: list[dict[str, Any]] = []
    for s in spans:
        txt = s.get("text") or ""
        y = float(s.get("y_ratio", 0.5))
        zone = (
            "body"
            if CONTACT_BODY_Y_MIN <= y <= CONTACT_BODY_Y_MAX
            else ("header" if y < CONTACT_BODY_Y_MIN else "footer")
        )
        if email_re.search(txt):
            email_spans.append({"text": txt[:60], "y_ratio": round(y, 3), "zone": zone})
        if phone_re.search(txt):
            phone_spans.append({"text": txt[:60], "y_ratio": round(y, 3), "zone": zone})

    return {
        "email_in_text_sample": email_in_text,
        "phone_in_text_sample": phone_in_text,
        "email_spans": email_spans[:5],
        "phone_spans": phone_spans[:5],
        "body_zone_contact": any(
            CONTACT_BODY_Y_MIN <= s["y_ratio"] <= CONTACT_BODY_Y_MAX
            and (email_re.search(s["text"]) or phone_re.search(s["text"]))
            for s in spans
        ),
    }


def fonts_raw(spans: list[dict[str, Any]]) -> dict[str, Any]:
    from app.services.ats_standards import BODY_TEXT_HARD_FAIL_BELOW_PT, SECTION_HEADING_PT_MIN

    body_spans: list[dict[str, Any]] = []
    sub_10: list[float] = []
    families: list[str] = []
    unsafe_families: set[str] = set()
    artifact_families: set[str] = set()
    legit_unsafe: set[str] = set()

    for s in spans:
        font = s.get("font") or ""
        size = float(s.get("size", 0) or 0)
        y = float(s.get("y_ratio", 0.5))
        text = (s.get("text") or "").strip()
        if font:
            families.append(font)
            if font not in WEB_SAFE_FONT_FAMILIES:
                unsafe_families.add(font)
                raw_font = str(s.get("raw_font", font))
                if _SUBSET_ARTIFACT_RE.search(raw_font) or _FOOTER_SUFFIX_RE.search(raw_font):
                    artifact_families.add(font)
                else:
                    legit_unsafe.add(font)
        if size <= 0 or size >= SECTION_HEADING_PT_MIN:
            continue
        if y < 0.08 or y > 0.94 or len(text) < 3:
            continue
        body_spans.append({"font": font, "size": round(size, 1), "y_ratio": round(y, 3), "text": text[:40]})
        if size < BODY_TEXT_HARD_FAIL_BELOW_PT:
            sub_10.append(round(size, 1))

    safe_ratio = sum(1 for f in families if f in WEB_SAFE_FONT_FAMILIES) / max(len(families), 1)
    return {
        "total_spans": len(spans),
        "body_zone_spans": len(body_spans),
        "sub_10pt_sizes": sorted(set(sub_10))[:10],
        "web_safe_ratio": round(safe_ratio, 3),
        "unsafe_families": sorted(unsafe_families)[:10],
        "artifact_unsafe_families": sorted(artifact_families)[:10],
        "legitimate_unsafe_families": sorted(legit_unsafe)[:10],
    }


def headings_raw(features: dict[str, Any]) -> dict[str, Any]:
    found = set(features.get("section_headers_found") or [])
    return {
        "section_headers_found": sorted(found),
        "has_experience": bool(found & EXPERIENCE_HEADERS),
        "has_education": bool(found & EDUCATION_HEADERS),
        "has_skills": bool(found & SKILLS_HEADERS),
        "missing": [
            name
            for name, headers in (
                ("Work Experience", EXPERIENCE_HEADERS),
                ("Education", EDUCATION_HEADERS),
                ("Skills", SKILLS_HEADERS),
            )
            if not (found & headers)
        ],
    }


def gate_raw_features(
    gate_id: str,
    features: dict[str, Any],
    spans: list[dict[str, Any]],
    email_re,
    phone_re,
) -> dict[str, Any]:
    if gate_id == "file_format":
        return {
            "is_scanned": features.get("is_scanned"),
            "text_sample_len": len((features.get("text_extraction_sample") or "").strip()),
        }
    if gate_id == "layout":
        return {
            "column_count": features.get("column_count"),
            "has_sidebar": features.get("has_sidebar"),
            "has_word_sidebar": features.get("has_word_sidebar"),
            "has_bbox_multi_column": features.get("has_bbox_multi_column"),
        }
    if gate_id == "visuals":
        return {
            "has_table": features.get("has_table"),
            "max_table_columns": features.get("max_table_columns"),
            "has_implicit_table": features.get("has_implicit_table"),
            "image_count": features.get("image_count"),
            "significant_image_count": features.get("significant_image_count"),
            "image_details": (features.get("image_details") or [])[:3],
        }
    if gate_id == "contact_info":
        return contact_raw(features, spans, email_re, phone_re)
    if gate_id == "fonts":
        return fonts_raw(spans)
    if gate_id == "margins":
        return features.get("margin_inches") or {}
    if gate_id == "headings":
        return headings_raw(features)
    if gate_id == "bullets":
        return {
            "has_non_standard_bullets": features.get("has_non_standard_bullets"),
            "total_bullet_lines": features.get("total_bullet_lines"),
            "non_standard_bullet_lines": features.get("non_standard_bullet_lines"),
            "examples": features.get("non_standard_bullet_examples"),
        }
    if gate_id == "anti_spam":
        hidden = [
            {"text": s["text"][:40], "color": s.get("color"), "y_ratio": round(float(s.get("y_ratio", 0)), 3)}
            for s in spans
            if s.get("color", 0) != 0
        ]
        return {"near_white_span_count": len(hidden), "samples": hidden[:5]}
    return {}


def soft_score_summary(result) -> dict[str, float]:
    return {gid: round(sc, 3) for gid, sc in result.soft_gate_scores.items()}


def hard_gate_summary(result) -> list[dict[str, Any]]:
    return [
        {
            "gate_id": g.gate_id,
            "passed": g.passed,
            "details": g.details,
        }
        for g in result.gates
        if g.tier == "hard"
    ]
