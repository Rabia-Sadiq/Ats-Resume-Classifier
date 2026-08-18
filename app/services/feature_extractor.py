"""
Deterministic ATS structural feature extraction from PDF resumes.

Uses pdfplumber for geometry/tables/rects and PyMuPDF (fitz) for images,
fonts, and stream-order text. Features are LLM-agnostic and reproducible.

Threshold audit (see app/services/ats_standards.py):
  - SIDEBAR_HEIGHT_RATIO, COLUMN_GAP_RATIO, READING_ORDER_MIN, MIN_IMAGE_PX,
    SCANNED_TEXT_CHAR_THRESHOLD — HEURISTIC engineering proxies (documented in standards).
  - MARGIN_MINIMUM_INCHES — cited resume margin guidance (0.5" floor).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pdfplumber

from app.services.ats_standards import (
    COLUMN_GAP_RATIO,
    MARGIN_MINIMUM_INCHES,
    MIN_IMAGE_PX,
    NEAR_WHITE_FILL,
    NON_STANDARD_BULLET_CHARS,
    POINTS_PER_INCH,
    SCANNED_TEXT_CHAR_THRESHOLD,
    SIDEBAR_HEIGHT_RATIO,
    STANDARD_BULLET_CHARS,
)

logger = logging.getLogger(__name__)

STANDARD_SECTION_HEADERS: tuple[str, ...] = (
    "Experience",
    "Work Experience",
    "Professional Experience",
    "Employment History",
    "Employment",
    "Education",
    "Academic Background",
    "Educational Background",
    "Academic Qualifications",
    "Educational Qualifications",
    "Qualifications",
    "Skills",
    "Technical Skills",
    "Core Competencies",
    "Key Skills",
    "Areas of Expertise",
    "Technical Proficiencies",
    "Projects",
    "Summary",
    "Professional Summary",
    "Profile",
    "Objective",
    "Certifications",
    "Certificates",
    "Licenses",
    "Awards",
    "Publications",
    "Languages",
    "Interests",
)

_NEAR_WHITE = NEAR_WHITE_FILL
_SIDEBAR_HEIGHT_RATIO = SIDEBAR_HEIGHT_RATIO
_SCANNED_TEXT_THRESHOLD = SCANNED_TEXT_CHAR_THRESHOLD
_COLUMN_GAP_RATIO = COLUMN_GAP_RATIO
_MIN_IMAGE_PX = MIN_IMAGE_PX
_TEXT_SAMPLE_CHARS = 4000

_EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
_PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]\d{3,4}"
    r"|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
    r"|\(\d{3}\)\s*\d{3}[-.\s]?\d{4}"
)


def extract_pdf_ats_features(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract structural/geometric ATS features from a PDF resume.

    Returns a dict with exactly these keys:
        column_count, has_sidebar, has_table, image_count,
        reading_order_score, font_count, is_scanned,
        section_headers_found, text_extraction_sample
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    raw_text = ""
    column_count = 1
    has_sidebar = False
    has_word_sidebar = False
    has_table = False
    reading_order_score = 1.0
    page_widths: list[float] = []
    all_word_xs: list[float] = []
    page_margins: list[dict[str, float]] = []

    with pdfplumber.open(path) as pdf:
        if not pdf.pages:
            raise ValueError("PDF has no pages")

        for page in pdf.pages:
            page_widths.append(float(page.width or 0))
            page_text = page.extract_text() or ""
            raw_text += page_text + "\n"

            words = page.extract_words() or []
            page_margins.append(_page_content_margins(page, words))
            for w in words:
                all_word_xs.append(float(w.get("x0", 0)))

            pw = float(page.width or 612.0)
            ph = float(page.height or 792.0)
            if _page_has_sidebar(page):
                has_sidebar = True
            if _page_has_word_column_sidebar(words, pw, ph):
                has_word_sidebar = True

            try:
                if _page_has_real_table(page):
                    has_table = True
            except Exception:  # noqa: BLE001
                logger.debug("Table extraction failed on a page; continuing", exc_info=True)

        avg_width = sum(page_widths) / len(page_widths) if page_widths else 612.0
        column_count = _estimate_column_count(all_word_xs, avg_width)
        reading_order_score = _compute_reading_order_score(pdf.pages[0])

    has_implicit_table = False
    has_bbox_multi_column = column_count >= 2
    max_table_columns = 0
    for page in pdf.pages:
        words = page.extract_words() or []
        pw = float(page.width or avg_width)
        ph = float(page.height or 792.0)
        if _page_has_implicit_table(words, pw):
            has_implicit_table = True
        if _page_has_bbox_multi_column(words, pw, ph):
            has_bbox_multi_column = True
        try:
            for table in page.extract_tables() or []:
                if not table:
                    continue
                cols = max((len(row) for row in table if row), default=0)
                max_table_columns = max(max_table_columns, cols)
        except Exception:  # noqa: BLE001
            logger.debug("Table column count failed on a page", exc_info=True)

    image_count, font_count, fitz_text, image_details, vector_drawing_count, non_standard_font_ratio = (
        _pymupdf_images_fonts_text(path)
    )
    if len(fitz_text.strip()) > len(raw_text.strip()):
        raw_text = fitz_text

    cleaned = raw_text.strip()
    is_scanned = len(cleaned) < _SCANNED_TEXT_THRESHOLD
    section_headers_found = _detect_section_headers(cleaned)
    text_sample = _build_text_sample(cleaned)
    margin_inches = _aggregate_margins(page_margins)
    bullet_hits = _detect_non_standard_bullets(cleaned)
    significant_images = sum(
        1
        for img in image_details
        if float(img.get("area_pct", 0)) >= 3.0
        or (img.get("overlaps_text") and img.get("position") in {"center", "other"})
        or (
            img.get("position") == "corner"
            and float(img.get("area_pct", 0)) >= 1.5
        )
    )

    has_layout_antipattern = bool(
        has_sidebar
        or has_table
        or (has_bbox_multi_column and column_count >= 2)
        or column_count >= 2
    )

    return {
        "column_count": int(column_count),
        "has_sidebar": bool(has_sidebar),
        "has_word_sidebar": bool(has_word_sidebar),
        "has_table": bool(has_table),
        "max_table_columns": int(max_table_columns),
        "has_implicit_table": bool(has_implicit_table),
        "has_bbox_multi_column": bool(has_bbox_multi_column),
        "has_layout_antipattern": has_layout_antipattern,
        "image_count": int(image_count),
        "significant_image_count": int(significant_images),
        "image_details": image_details,
        "vector_drawing_count": int(vector_drawing_count),
        "non_standard_font_ratio": round(float(non_standard_font_ratio), 4),
        "reading_order_score": round(float(reading_order_score), 4),
        "font_count": int(font_count),
        "is_scanned": bool(is_scanned),
        "section_headers_found": section_headers_found,
        "text_extraction_sample": text_sample,
        "margin_inches": margin_inches,
        "has_non_standard_bullets": bullet_hits["has_non_standard_bullets"],
        "non_standard_bullet_examples": bullet_hits["examples"],
        "total_bullet_lines": bullet_hits["total_bullet_lines"],
        "non_standard_bullet_lines": bullet_hits["non_standard_bullet_lines"],
    }


def _page_content_margins(page: Any, words: list[dict[str, Any]]) -> dict[str, float]:
    """Content bounding box vs page edges, in inches (Jobscan/Indeed margin guidance)."""
    pw = float(page.width or 612.0)
    ph = float(page.height or 792.0)
    content_words = _words_for_margin_estimate(words, pw, ph)
    if not content_words:
        return {"left": 1.0, "right": 1.0, "top": 1.0, "bottom": 1.0}

    x0_vals = sorted(float(w.get("x0", 0)) for w in content_words)
    x1_vals = sorted(float(w.get("x1", w.get("x0", 0))) for w in content_words)
    top_vals = sorted(float(w.get("top", 0)) for w in content_words)
    bottom_vals = sorted(float(w.get("bottom", w.get("top", 0))) for w in content_words)

    def _percentile(vals: list[float], pct: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, max(0, int(len(vals) * pct)))
        return vals[idx]

    x0_min = _percentile(x0_vals, 0.05)
    x1_max = _percentile(x1_vals, 0.95)
    top_min = _percentile(top_vals, 0.05)
    bottom_max = _percentile(bottom_vals, 0.95)
    return {
        "left": x0_min / POINTS_PER_INCH,
        "right": (pw - x1_max) / POINTS_PER_INCH,
        "top": top_min / POINTS_PER_INCH,
        "bottom": (ph - bottom_max) / POINTS_PER_INCH,
    }


def _words_for_margin_estimate(
    words: list[dict[str, Any]],
    page_width: float,
    page_height: float,
) -> list[dict[str, Any]]:
    """Drop page numbers and corner ornaments that shrink apparent margins."""
    if not words:
        return words
    filtered: list[dict[str, Any]] = []
    for w in words:
        text = (w.get("text") or "").strip()
        top = float(w.get("top", 0))
        x0 = float(w.get("x0", 0))
        if not text:
            continue
        if top > page_height * 0.93 and len(text) <= 4 and (text.isdigit() or text in {"Page", "of"}):
            continue
        if top < page_height * 0.04 and len(text) <= 3:
            continue
        if x0 < page_width * 0.02 and len(text) <= 2:
            continue
        filtered.append(w)
    return filtered or words


def _aggregate_margins(page_margins: list[dict[str, float]]) -> dict[str, Any]:
    if not page_margins:
        return {
            "sides": {"left": 1.0, "right": 1.0, "top": 1.0, "bottom": 1.0},
            "min_side_inches": 1.0,
            "below_minimum": False,
        }
    left = min(m["left"] for m in page_margins)
    right = min(m["right"] for m in page_margins)
    top = min(m["top"] for m in page_margins)
    bottom = min(m["bottom"] for m in page_margins)
    min_side = min(left, right, top, bottom)
    return {
        "sides": {"left": left, "right": right, "top": top, "bottom": bottom},
        "min_side_inches": round(min_side, 3),
        "below_minimum": min_side < MARGIN_MINIMUM_INCHES,
    }


def _detect_non_standard_bullets(text: str) -> dict[str, Any]:
    """
    Flag icon/symbol bullets vs plain • or - (Jobscan formatting-mistakes guidance).
    """
    examples: list[str] = []
    total_bullet_lines = 0
    non_standard_lines = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        if len(stripped) < 2:
            continue
        first = stripped[0]
        if first in STANDARD_BULLET_CHARS:
            total_bullet_lines += 1
            continue
        if first.isalnum():
            continue
        is_bullet_line = stripped[1:2] in (" ", "\t") or (len(stripped) > 1 and stripped[1] != first)
        if not is_bullet_line and first not in NON_STANDARD_BULLET_CHARS:
            continue
        total_bullet_lines += 1
        if first in NON_STANDARD_BULLET_CHARS or ord(first) >= 0x2600 or first in "✓✔★☆►▪▫◆◇●○":
            examples.append(repr(first))
            non_standard_lines += 1
            continue
        if ord(first) >= 0xF000 and ord(first) <= 0xF8FF:
            examples.append("icon-bullet (PUA)")
            non_standard_lines += 1
    unique = list(dict.fromkeys(examples))
    return {
        "has_non_standard_bullets": len(unique) > 0,
        "examples": unique[:6],
        "total_bullet_lines": total_bullet_lines,
        "non_standard_bullet_lines": non_standard_lines,
    }


def _build_text_sample(text: str) -> str:
    """
    Build a ~1500 char sample, preferring lines that carry contact info so
    ATS checks for email/phone are not starved when contact sits outside the
    first visual block of extracted stream text.
    """
    if not text:
        return ""
    lines = text.splitlines()
    contact_lines = [
        ln.strip()
        for ln in lines
        if ln.strip() and (_EMAIL_RE.search(ln) or _PHONE_RE.search(ln))
    ][:6]
    # Deduplicate while preserving order
    seen: set[str] = set()
    prioritized: list[str] = []
    for ln in contact_lines + lines:
        key = ln.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        prioritized.append(ln if ln.endswith("\n") else ln)
    joined = "\n".join(prioritized)
    return joined[:_TEXT_SAMPLE_CHARS]


def _is_non_white_fill(fill: Any) -> bool:
    if fill is None:
        return False
    if isinstance(fill, (int, float)):
        return float(fill) < _NEAR_WHITE
    if isinstance(fill, (list, tuple)) and len(fill) >= 3:
        r, g, b = float(fill[0]), float(fill[1]), float(fill[2])
        if max(r, g, b) > 1.0:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        return r < _NEAR_WHITE or g < _NEAR_WHITE or b < _NEAR_WHITE
    if isinstance(fill, str):
        return fill.lower() not in {"1", "white", "#ffffff", "#fff"}
    return False


def _page_has_sidebar(page: Any) -> bool:
    page_height = float(page.height or 1)
    page_width = float(page.width or 1)
    rects = getattr(page, "rects", None) or []

    for rect in rects:
        fill = rect.get("non_stroking_color") if isinstance(rect, dict) else None
        if fill is None and isinstance(rect, dict):
            fill = rect.get("fill")
        if not _is_non_white_fill(fill):
            continue

        x0 = float(rect.get("x0", 0))
        x1 = float(rect.get("x1", 0))
        y0 = float(rect.get("y0", 0))
        y1 = float(rect.get("y1", 0))
        height = abs(y1 - y0)
        width = abs(x1 - x0)

        if height / page_height < _SIDEBAR_HEIGHT_RATIO:
            continue
        if width / page_width > 0.55:
            continue
        left_anchored = x0 < page_width * 0.08
        right_anchored = x1 > page_width * 0.92
        if left_anchored or right_anchored:
            return True

    return False


def _page_has_word_column_sidebar(
    words: list[dict[str, Any]],
    page_width: float,
    page_height: float,
) -> bool:
    """
    Detect sustained side-by-side columns: narrow edge band + separated main column.

    Requires a clear horizontal gap between edge and body clusters so normal
    left-aligned single-column resumes are not flagged.
    """
    if not words or page_width <= 0 or page_height <= 0 or len(words) < 50:
        return False

    def _vert_span(ws: list[dict[str, Any]]) -> float:
        tops = [float(w.get("top", 0)) for w in ws]
        return (max(tops) - min(tops)) / page_height

    def _check_side(edge_words: list[dict[str, Any]], body_words: list[dict[str, Any]], *, left: bool) -> bool:
        if len(edge_words) < 15 or len(body_words) < 20:
            return False
        if _vert_span(edge_words) < 0.38 or _vert_span(body_words) < 0.35:
            return False
        edge_x1 = max(float(w.get("x1", w.get("x0", 0))) for w in edge_words)
        edge_x0 = min(float(w.get("x0", 0)) for w in edge_words)
        body_x0 = min(float(w.get("x0", 0)) for w in body_words)
        body_x1 = max(float(w.get("x1", w.get("x0", 0))) for w in body_words)
        if left:
            if edge_x1 > page_width * 0.30:
                return False
            gap = body_x0 - edge_x1
        else:
            if edge_x0 < page_width * 0.70:
                return False
            gap = edge_x0 - body_x1
        return gap >= page_width * 0.06

    left_edge = [w for w in words if float(w.get("x0", 0)) < page_width * 0.22]
    left_body = [w for w in words if page_width * 0.34 <= float(w.get("x0", 0)) <= page_width * 0.68]
    right_edge = [w for w in words if float(w.get("x0", 0)) > page_width * 0.78]
    right_body = [w for w in words if page_width * 0.32 <= float(w.get("x0", 0)) <= page_width * 0.66]

    return _check_side(left_edge, left_body, left=True) or _check_side(right_edge, right_body, left=False)


def _page_has_real_table(page: Any) -> bool:
    """
    Detect layout/content tables more conservatively than raw extract_tables().

    Many ATS-friendly resumes use a 2-column date|description flow that
    pdfplumber reports as a long 2-col table — that is usually parseable and
    should NOT be treated as an ATS-hostile layout table. Flag tables when:
      - >=3 columns (skill matrices / grid layouts), or
      - compact multi-row grids with short cells, or
      - clear ruled horizontal+vertical line structure.
    """
    tables = page.extract_tables() or []
    for table in tables:
        if not table or len(table) < 2:
            continue
        col_counts = [len(row) for row in table if row]
        if not col_counts:
            continue
        max_cols = max(col_counts)
        if max_cols < 2:
            continue

        non_empty_cells: list[str] = []
        for row in table:
            for cell in row or []:
                if cell is not None and str(cell).strip():
                    non_empty_cells.append(str(cell).strip())
        non_empty = len(non_empty_cells)
        capacity = len(table) * max_cols
        if non_empty < 4 or non_empty / max(capacity, 1) < 0.35:
            continue

        # 3+ columns → classic layout/content table risk
        if max_cols >= 3:
            return True

        # 2-column: only flag if cells look like a dense matrix (short tokens),
        # not long prose experience bullets / date columns.
        avg_len = sum(len(c) for c in non_empty_cells) / max(non_empty, 1)
        short_ratio = sum(1 for c in non_empty_cells if len(c) <= 24) / max(non_empty, 1)
        if len(table) >= 4 and avg_len <= 18 and short_ratio >= 0.7:
            return True

        if max_cols == 2:
            left_col = [str(row[0]).strip() for row in table if row and row[0]]
            if _looks_like_date_column(left_col):
                continue

    # Ruled tables: intersecting lines plus column-like row structure
    try:
        edges = getattr(page, "edges", None) or []
        h = sum(1 for e in edges if abs(float(e.get("y0", 0)) - float(e.get("y1", 0))) < 1.0)
        v = sum(1 for e in edges if abs(float(e.get("x0", 0)) - float(e.get("x1", 0))) < 1.0)
        words = page.extract_words() or []
        pw = float(page.width or 1)
        _structured, _total, structured_ratio = _structured_column_stats(words, pw)
        if h >= 6 and v >= 6 and structured_ratio >= 0.08:
            return True
    except Exception:  # noqa: BLE001
        logger.debug("Edge-based table check failed", exc_info=True)

    return False


def _structured_column_stats(words: list[dict[str, Any]], page_width: float) -> tuple[int, int, float]:
    """Count lines with 2–4 separated X-clusters (borderless table/column rows)."""
    if not words or page_width <= 0:
        return 0, 0, 0.0

    lines: dict[float, list[float]] = defaultdict(list)
    for w in words:
        text = (w.get("text") or "").strip()
        if not text:
            continue
        top = round(float(w.get("top", 0)), 0)
        lines[top].append(float(w.get("x0", 0)))

    structured = 0
    total = 0
    min_gap = page_width * 0.14
    for xs in lines.values():
        if len(xs) < 4:
            continue
        total += 1
        xs_sorted = sorted(xs)
        clusters: list[list[float]] = [[xs_sorted[0]]]
        for x in xs_sorted[1:]:
            if x - clusters[-1][-1] >= min_gap:
                clusters.append([x])
            else:
                clusters[-1].append(x)
        if 2 <= len(clusters) <= 4 and max(len(c) for c in clusters) >= 2:
            structured += 1

    ratio = structured / max(total, 1)
    return structured, total, ratio


def _page_has_structured_columns(words: list[dict[str, Any]], page_width: float) -> bool:
    structured, _total, ratio = _structured_column_stats(words, page_width)
    return structured >= 4 and ratio >= 0.12


def _page_has_implicit_table(words: list[dict[str, Any]], page_width: float) -> bool:
    """
    Detect borderless tabular layouts via text bounding-box alignment.

    Uses sustained multi-column line structure (common in tabular resumes) or
    dense 3+ column cluster rows (skill matrices).
    """
    if _page_has_structured_columns(words, page_width):
        return True

    if not words or page_width <= 0 or len(words) < 40:
        return False

    lines: dict[float, list[tuple[float, str]]] = defaultdict(list)
    for w in words:
        text = (w.get("text") or "").strip()
        if not text:
            continue
        top = round(float(w.get("top", 0)), 0)
        lines[top].append((float(w.get("x0", 0)), text))

    tabular_rows = 0
    min_gap = page_width * 0.16
    for entries in lines.values():
        if len(entries) < 5:
            continue
        xs_sorted = sorted(entries, key=lambda e: e[0])
        clusters: list[list[tuple[float, str]]] = [[xs_sorted[0]]]
        for entry in xs_sorted[1:]:
            if entry[0] - clusters[-1][-1][0] >= min_gap:
                clusters.append([entry])
            else:
                clusters[-1].append(entry)
        if len(clusters) < 3:
            continue
        masses = [len(c) for c in clusters]
        if max(masses) >= 2 and sum(masses) >= 6:
            tabular_rows += 1

    return tabular_rows >= 6


def _looks_like_date_column(left_texts: list[str]) -> bool:
    """True when a left column is mostly dates/years (ATS-friendly experience layout)."""
    if not left_texts:
        return False
    date_like = 0
    for t in left_texts:
        s = t.strip()
        if not s:
            continue
        if re.search(r"\b(?:19|20)\d{2}\b", s):
            date_like += 1
        elif re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", s, re.I):
            date_like += 1
        elif re.search(r"\b(?:Present|Current)\b", s, re.I):
            date_like += 1
        elif len(s) <= 12 and re.search(r"\d", s):
            date_like += 1
    return date_like / max(len(left_texts), 1) >= 0.45


def _page_has_bbox_multi_column(words: list[dict[str, Any]], page_width: float, page_height: float) -> bool:
    """
    Detect sustained side-by-side columns from bounding boxes.

    Requires dual-column bands across multiple vertical slices — not header
    contact splits or date|description experience rows.
    """
    if not words or page_width <= 0 or page_height <= 0 or len(words) < 50:
        return False

    band_height = page_height / 8.0
    dual_bands = 0
    prose_dual_bands = 0
    for band_idx in range(8):
        y0 = band_idx * band_height
        y1 = y0 + band_height
        band_words = [
            w
            for w in words
            if y0 <= float(w.get("top", 0)) < y1 and (w.get("text") or "").strip()
        ]
        if len(band_words) < 8:
            continue

        left: list[tuple[float, str]] = []
        right: list[tuple[float, str]] = []
        for w in band_words:
            x = float(w.get("x0", 0))
            text = (w.get("text") or "").strip()
            if x < page_width * 0.42:
                left.append((x, text))
            elif x > page_width * 0.58:
                right.append((x, text))

        if len(left) < 4 or len(right) < 4:
            continue

        left_med = sorted(x for x, _ in left)[len(left) // 2]
        right_med = sorted(x for x, _ in right)[len(right) // 2]
        if (right_med - left_med) < page_width * 0.28:
            continue

        dual_bands += 1
        left_texts = [t for _, t in left]
        right_texts = [t for _, t in right]
        avg_left_len = sum(len(t) for t in left_texts) / max(len(left_texts), 1)
        avg_right_len = sum(len(t) for t in right_texts) / max(len(right_texts), 1)
        if _looks_like_date_column(left_texts) and avg_right_len >= 18:
            continue
        if avg_left_len >= 14 and avg_right_len >= 14:
            prose_dual_bands += 1

    return prose_dual_bands >= 3


def _estimate_column_count(word_x0s: list[float], page_width: float) -> int:
    if not word_x0s or page_width <= 0 or len(word_x0s) < 40:
        return 1

    xs = [x for x in word_x0s if 0.05 * page_width <= x <= 0.95 * page_width]
    if len(xs) < 40:
        return 1

    n_bins = 40
    bins: dict[int, int] = defaultdict(int)
    for x in xs:
        idx = min(n_bins - 1, max(0, int((x / page_width) * n_bins)))
        bins[idx] += 1

    if not bins:
        return 1

    threshold = max(5, int(0.04 * len(xs)))
    dense = sorted(i for i, c in bins.items() if c >= threshold)
    if len(dense) < 2:
        return 1

    max_gap = 0
    gap_at = -1
    for a, b in zip(dense, dense[1:]):
        gap = b - a
        if gap > max_gap:
            max_gap = gap
            gap_at = a

    gap_width = (max_gap / n_bins) * page_width
    gap_center_bin = gap_at + max_gap / 2.0
    if not (0.25 * n_bins <= gap_center_bin <= 0.75 * n_bins):
        return 1

    if gap_width >= page_width * _COLUMN_GAP_RATIO and gap_at >= 0:
        left_mass = sum(bins[i] for i in dense if i <= gap_at)
        right_mass = sum(bins[i] for i in dense if i > gap_at)
        min_mass = 0.20 * len(xs)
        if left_mass >= min_mass and right_mass >= min_mass:
            return 2

    return 1


def _compute_reading_order_score(page: Any) -> float:
    words = page.extract_words(keep_blank_chars=False) or []
    if len(words) < 2:
        return 1.0

    sample = words[:400]
    n = len(sample)
    stream_order = list(range(n))
    visual_sorted = sorted(
        range(n),
        key=lambda i: (round(float(sample[i].get("top", 0)), 1), float(sample[i].get("x0", 0))),
    )
    visual_rank = {idx: rank for rank, idx in enumerate(visual_sorted)}

    agreements = 0
    comparisons = 0
    for i in range(n - 1):
        a, b = stream_order[i], stream_order[i + 1]
        comparisons += 1
        if visual_rank[a] < visual_rank[b]:
            agreements += 1

    if comparisons == 0:
        return 1.0
    return agreements / comparisons


def _normalize_font_family(font_name: str) -> str:
    """Collapse Bold/Italic/subset variants into a base family name."""
    from app.services.pdf_spans import normalize_font_family

    return normalize_font_family(font_name)


_CORNER_MARGIN = 0.22  # fraction of page width/height considered "corner" band
_OVERLAP_AREA_FRACTION = 0.15  # min fraction of image area covered by text to count as "overlaps_text"


def _rect_intersection_area(a: "fitz.Rect", b: "fitz.Rect") -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _classify_image_position(rect: "fitz.Rect", page_rect: "fitz.Rect") -> str:
    pw, ph = page_rect.width, page_rect.height
    if pw <= 0 or ph <= 0:
        return "other"
    cx, cy = (rect.x0 + rect.x1) / 2.0, (rect.y0 + rect.y1) / 2.0
    near_left = cx < pw * _CORNER_MARGIN
    near_right = cx > pw * (1 - _CORNER_MARGIN)
    near_top = cy < ph * _CORNER_MARGIN
    near_bottom = cy > ph * (1 - _CORNER_MARGIN)
    if (near_left or near_right) and (near_top or near_bottom):
        return "corner"
    center_x = 0.35 * pw <= cx <= 0.65 * pw
    center_y = 0.35 * ph <= cy <= 0.65 * ph
    if center_x and center_y:
        return "center"
    return "other"


def _pymupdf_images_fonts_text(
    path: Path,
) -> tuple[int, int, str, list[dict[str, Any]], int, float]:
    """
    Count images, fonts, vector drawings; return text and font quality signals.

    Returns:
        image_count, font_count, text, image_details, vector_drawing_count,
        non_standard_font_ratio (share of spans not in standard Latin families)
    """
    image_xrefs: set[int] = set()
    fonts: set[str] = set()
    text_parts: list[str] = []
    image_details: list[dict[str, Any]] = []
    vector_drawings = 0
    standard_spans = 0
    total_spans = 0
    _STANDARD_FONT_HINTS = ("arial", "calibri", "times", "helvetica", "cambria", "courier", "verdana")

    with fitz.open(path) as doc:
        for page in doc:
            page_rect = page.rect
            page_area = max(page_rect.width * page_rect.height, 1.0)

            try:
                vector_drawings += len(page.get_drawings() or [])
            except Exception:  # noqa: BLE001
                logger.debug("Vector drawing extraction failed on a page", exc_info=True)

            word_rects: list["fitz.Rect"] = []
            try:
                for w in page.get_text("words") or []:
                    word_rects.append(fitz.Rect(w[0], w[1], w[2], w[3]))
            except Exception:  # noqa: BLE001
                logger.debug("Word rect extraction failed on a page", exc_info=True)

            for img in page.get_images(full=True) or []:
                xref = int(img[0])
                try:
                    w = int(img[2]) if len(img) > 2 else 0
                    h = int(img[3]) if len(img) > 3 else 0
                except Exception:  # noqa: BLE001
                    w, h = 0, 0
                if w > 0 and h > 0 and (w < _MIN_IMAGE_PX or h < _MIN_IMAGE_PX):
                    continue
                if xref in image_xrefs:
                    continue
                image_xrefs.add(xref)

                try:
                    rects = page.get_image_rects(xref)
                except Exception:  # noqa: BLE001
                    rects = []
                if not rects:
                    # Can't place it geometrically; assume worst case (center, overlapping)
                    image_details.append({"area_pct": 100.0, "position": "other", "overlaps_text": True})
                    continue

                rect = rects[0]
                area_pct = round(100.0 * (rect.width * rect.height) / page_area, 2)
                position = _classify_image_position(rect, page_rect)
                img_area = max(rect.width * rect.height, 1.0)
                overlap_area = sum(_rect_intersection_area(rect, wr) for wr in word_rects)
                overlaps_text = (overlap_area / img_area) >= _OVERLAP_AREA_FRACTION
                image_details.append(
                    {"area_pct": area_pct, "position": position, "overlaps_text": bool(overlaps_text)}
                )

            try:
                blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", [])
                for block in blocks:
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            font_name = (span.get("font") or "").strip()
                            if font_name:
                                norm = _normalize_font_family(font_name)
                                fonts.add(norm)
                                total_spans += 1
                                if any(h in norm for h in _STANDARD_FONT_HINTS):
                                    standard_spans += 1
            except Exception:  # noqa: BLE001
                logger.debug("Font span extraction failed on a page", exc_info=True)

            text_parts.append(page.get_text("text") or "")

    non_standard_ratio = 0.0
    if total_spans > 0:
        non_standard_ratio = 1.0 - (standard_spans / total_spans)

    return (
        len(image_xrefs),
        len(fonts),
        "\n".join(text_parts),
        image_details,
        vector_drawings,
        non_standard_ratio,
    )


def _detect_section_headers(text: str) -> list[str]:
    if not text:
        return []

    found: list[str] = []
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lowered = text.lower()

    mapping = {
        "Experience": "Experience",
        "Employment": "Experience",
        "History": "Experience",
        "Education": "Education",
        "Background": "Education",
        "Qualifications": "Education",
        "Skills": "Skills",
        "Competencies": "Skills",
        "Expertise": "Skills",
        "Proficiencies": "Skills",
        "Projects": "Projects",
        "Summary": "Summary",
        "Profile": "Summary",
        "Objective": "Summary",
        "Certifications": "Certifications",
        "Certificates": "Certifications",
        "Licenses": "Certifications",
    }

    for header in STANDARD_SECTION_HEADERS:
        pattern = re.compile(rf"^\s*{re.escape(header)}\s*:?\s*$", re.IGNORECASE)
        line_hit = any(pattern.match(ln) for ln in lines if ln)
        loose_hit = bool(re.search(rf"(?m)^\s*{re.escape(header)}\b", text, re.IGNORECASE))
        substring_hit = header.lower() in lowered

        if line_hit or loose_hit or (substring_hit and len(header) > 4):
            canonical = header.split()[-1]
            label = mapping.get(canonical, mapping.get(header, header))
            if label in {
                "Experience",
                "Education",
                "Skills",
                "Projects",
                "Summary",
                "Certifications",
            } and label not in found:
                found.append(label)

    return found
