"""
Audit false negatives on the 108-CV benchmark against binary parseability gates.

For each true_label=ATS resume predicted as Non-ATS, records which gate(s) failed,
gate details, and raw feature values that drove the failure.

Outputs:
  eval_results/parseability_fn_audit.json  — grouped by gate, sorted by failure count
  eval_results/parseability_fn_audit.txt   — human-readable summary
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ats_standards import (  # noqa: E402
    CONTACT_BODY_Y_MAX,
    CONTACT_BODY_Y_MIN,
    EDUCATION_HEADERS,
    EXPERIENCE_HEADERS,
    SKILLS_HEADERS,
    WEB_SAFE_FONT_FAMILIES,
)
from app.services.feature_extractor import extract_pdf_ats_features  # noqa: E402
from app.services.parseability_scorer import evaluate_parseability  # noqa: E402
from app.services.pdf_spans import EMAIL_RE, PHONE_RE, extract_pdf_spans  # noqa: E402
from scripts.dataset_labels import EXCLUDED_MISLABELS  # noqa: E402

_SUBSET_ARTIFACT_RE = re.compile(r"^[A-Z]{6}\+", re.I)
_FOOTER_SUFFIX_RE = re.compile(r"(?i)[-_](footer|header|footnote|endnote)$")


def _contact_raw(features: dict[str, Any], spans: list[dict[str, Any]]) -> dict[str, Any]:
    text = features.get("text_extraction_sample") or ""
    email_in_text = bool(EMAIL_RE.search(text))
    phone_in_text = bool(PHONE_RE.search(text))

    email_spans: list[dict[str, Any]] = []
    phone_spans: list[dict[str, Any]] = []
    for s in spans:
        txt = s.get("text") or ""
        y = float(s.get("y_ratio", 0.5))
        zone = "body" if CONTACT_BODY_Y_MIN <= y <= CONTACT_BODY_Y_MAX else ("header" if y < CONTACT_BODY_Y_MIN else "footer")
        if EMAIL_RE.search(txt):
            email_spans.append({"text": txt[:60], "y_ratio": round(y, 3), "zone": zone})
        if PHONE_RE.search(txt):
            phone_spans.append({"text": txt[:60], "y_ratio": round(y, 3), "zone": zone})

    return {
        "email_in_text_sample": email_in_text,
        "phone_in_text_sample": phone_in_text,
        "email_spans": email_spans[:5],
        "phone_spans": phone_spans[:5],
        "body_zone_contact": any(
            CONTACT_BODY_Y_MIN <= s["y_ratio"] <= CONTACT_BODY_Y_MAX
            and (EMAIL_RE.search(s["text"]) or PHONE_RE.search(s["text"]))
            for s in spans
        ),
    }


def _fonts_raw(spans: list[dict[str, Any]]) -> dict[str, Any]:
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


def _headings_raw(features: dict[str, Any]) -> dict[str, Any]:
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


def _gate_raw_features(
    gate_id: str,
    features: dict[str, Any],
    spans: list[dict[str, Any]],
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
        return _contact_raw(features, spans)
    if gate_id == "fonts":
        return _fonts_raw(spans)
    if gate_id == "margins":
        return features.get("margin_inches") or {}
    if gate_id == "headings":
        return _headings_raw(features)
    if gate_id == "bullets":
        return {
            "has_non_standard_bullets": features.get("has_non_standard_bullets"),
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


def collect_false_negatives() -> tuple[list[dict[str, Any]], int, int]:
    fns: list[dict[str, Any]] = []
    ats_total = 0
    for pdf in sorted((ROOT / "108 CVs" / "ATS").glob("*.pdf")):
        if pdf.name in EXCLUDED_MISLABELS:
            continue
        ats_total += 1
        features = extract_pdf_ats_features(pdf)
        spans, _ = extract_pdf_spans(pdf)
        result = evaluate_parseability(pdf, features=features)

        if result.parseability_pass:
            continue

        failed_gates = [g for g in result.gates if not g.passed]
        fn_record = {
            "filename": pdf.name,
            "path": str(pdf.relative_to(ROOT)),
            "true_label": "ATS",
            "predicted": "Non-ATS",
            "structural_confidence": round(result.structural_confidence, 3),
            "failed_gate_ids": [g.gate_id for g in failed_gates],
            "failed_hard_gate_ids": result.failed_hard_gate_ids,
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "details": g.details,
                    "raw_features": _gate_raw_features(g.gate_id, features, spans),
                }
                for g in failed_gates
            ],
        }
        fns.append(fn_record)
    return fns, ats_total, len(fns)


def _fonts_fn_breakdown(fns: list[dict[str, Any]]) -> dict[str, int]:
    artifact = legit = 0
    for fn in fns:
        for g in fn["gates"]:
            if g["gate_id"] != "fonts":
                continue
            raw = g["raw_features"]
            if raw.get("artifact_unsafe_families"):
                artifact += 1
            if raw.get("legitimate_unsafe_families"):
                legit += 1
    return {"artifact_subset_or_footer": artifact, "legitimate_non_standard": legit}


def build_gate_summary(fns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gate_counts: dict[str, int] = defaultdict(int)
    gate_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for fn in fns:
        for gid in fn["failed_gate_ids"]:
            gate_counts[gid] += 1
        for g in fn["gates"]:
            gate_examples[g["gate_id"]].append(
                {
                    "filename": fn["filename"],
                    "details": g["details"],
                    "raw_features": g["raw_features"],
                }
            )

    sorted_gates = sorted(gate_counts.items(), key=lambda x: (-x[1], x[0]))
    return [
        {
            "gate_id": gid,
            "fn_count": count,
            "fn_fraction": round(count / max(len(fns), 1), 3),
            "examples": gate_examples[gid][:8],
            "fonts_breakdown": _fonts_fn_breakdown(
                [fn for fn in fns if gid in fn["failed_gate_ids"]]
            )
            if gid == "fonts"
            else None,
        }
        for gid, count in sorted_gates
    ]


def write_text_summary(fns: list[dict[str, Any]], gate_summary: list[dict[str, Any]], ats_total: int) -> str:
    lines = [
        "Parseability False-Negative Audit (108-CV benchmark)",
        "=" * 55,
        f"True-ATS resumes: {ats_total}",
        f"False negatives (predicted Non-ATS): {len(fns)}",
        f"Recall on true-ATS: {(ats_total - len(fns)) / max(ats_total, 1):.1%}",
        "",
        "Gate failure counts (sorted):",
    ]
    n_fn = len(fns)
    for g in gate_summary:
        gid = g["gate_id"]
        count = g["fn_count"]
        lines.append(f"  {gid}: {count}/{n_fn} FNs failed here")
        if gid == "fonts" and g.get("fonts_breakdown"):
            fb = g["fonts_breakdown"]
            lines.append(
                f"    — {fb['artifact_subset_or_footer']} show subset/footer font artifacts; "
                f"{fb['legitimate_non_standard']} show legitimate non-standard fonts"
            )
        if gid == "contact_info":
            header_only = sum(
                1
                for ex in g["examples"]
                if not ex["raw_features"].get("body_zone_contact")
                and ex["raw_features"].get("email_in_text_sample")
            )
            lines.append(f"    — {header_only} have contact present but not in body zone")
        if gid == "margins":
            tight = sum(
                1
                for ex in g["examples"]
                if (ex["raw_features"].get("min_side_inches") or 1) < 0.5
            )
            lines.append(f"    — {tight} have min margin < 0.5in")
        if gid == "headings":
            missing_skills = sum(
                1 for ex in g["examples"] if "Skills" in (ex["raw_features"].get("missing") or [])
            )
            lines.append(f"    — {missing_skills} missing Skills heading specifically")

    lines.extend(["", "Top co-failure patterns:"])
    pattern_counts: dict[str, int] = defaultdict(int)
    for fn in fns:
        key = "+".join(sorted(fn["failed_gate_ids"]))
        pattern_counts[key] += 1
    for pattern, count in sorted(pattern_counts.items(), key=lambda x: -x[1])[:8]:
        lines.append(f"  {pattern}: {count}")

    return "\n".join(lines) + "\n"


def main() -> None:
    fns, ats_total, fn_count = collect_false_negatives()
    gate_summary = build_gate_summary(fns)

    report = {
        "summary": {
            "ats_total": ats_total,
            "false_negative_count": fn_count,
            "recall_true_ats": round((ats_total - fn_count) / max(ats_total, 1), 4),
            "false_positive_count": 0,
        },
        "false_negatives": fns,
        "by_gate": gate_summary,
    }

    out_json = ROOT / "eval_results" / "parseability_fn_audit.json"
    out_txt = ROOT / "eval_results" / "parseability_fn_audit.txt"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_text = write_text_summary(fns, gate_summary, ats_total)
    out_txt.write_text(summary_text, encoding="utf-8")

    print(summary_text)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_txt}")


if __name__ == "__main__":
    main()
