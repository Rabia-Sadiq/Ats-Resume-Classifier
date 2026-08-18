"""PDF text span extraction shared by parseability and optimization scorers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from app.services.ats_standards import WEB_SAFE_FONT_FAMILIES

EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]\d{3,4}(?:[\s.-]\d{3,4})?"
    r"|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]?\d{4}"
)

WEB_SAFE_FONTS = WEB_SAFE_FONT_FAMILIES


def normalize_font_family(font_name: str) -> str:
    name = font_name.strip()
    if "+" in name:
        name = name.split("+", 1)[1]
    name = re.sub(r"(?i)[-_]?(footer|header|footnote|endnote|caption)$", "", name)
    name = re.sub(
        r"(?i)[-_]?(bold|italic|oblique|regular|medium|light|black|roman|mt|ps|std|pro)$",
        "",
        name,
    )
    name = re.sub(r"(?i)(bold|italic|oblique)", "", name)
    name = re.sub(r"\s+", " ", name.strip("-_ ")).lower()
    if not name:
        return font_name.lower()
    for hint in WEB_SAFE_FONT_FAMILIES:
        if hint in name or name in hint:
            return hint
    return name


def extract_pdf_spans(path: Path) -> tuple[list[dict[str, Any]], str]:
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
                                "font": normalize_font_family(str(span.get("font") or "")),
                                "raw_font": str(span.get("font") or ""),
                                "size": float(span.get("size") or 0),
                                "color": int(span.get("color") or 0),
                                "y_ratio": y_mid / ph,
                            }
                        )
            text_parts.append(page.get_text("text") or "")
    return spans, "\n".join(text_parts)
