"""Pydantic request/response schemas for the ATS classifier API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CategoryScoreResult(BaseModel):
    """Score breakdown for one optimization component (heuristic)."""

    weight: float = Field(..., ge=0.0, le=1.0)
    bucket_score: int = Field(..., ge=0, le=100)
    weighted_contribution: float = Field(..., ge=0.0, le=100.0)


class FailedRuleTipResult(BaseModel):
    """Failed parseability gate with improvement guidance."""

    rule: str
    tip: str


class ParseabilityGateResult(BaseModel):
    """Single parseability gate (hard binary or soft graded)."""

    gate_id: str
    passed: bool
    details: str
    reference: str
    tier: Literal["hard", "soft"] = "hard"
    soft_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Graded score for soft gates (0–1); null for hard gates",
    )


class ImageDetail(BaseModel):
    """Geometry of a single embedded image."""

    area_pct: float = Field(..., ge=0.0, description="Image area as % of page area")
    position: Literal["corner", "center", "other"] = Field(
        ..., description="Approximate placement on the page"
    )
    overlaps_text: bool = Field(..., description="Whether the image bounding box overlaps body text")


class ATSFeatures(BaseModel):
    """Deterministic structural features extracted from a PDF resume."""

    column_count: int = Field(..., ge=1, description="Estimated reading column count (1 or 2+)")
    has_sidebar: bool = Field(..., description="Shaded/drawn sidebar rectangles detected")
    has_table: bool = Field(..., description="Table grids detected via pdfplumber")
    has_implicit_table: bool = Field(
        default=False,
        description="Borderless tabular layout inferred from text bounding boxes",
    )
    has_bbox_multi_column: bool = Field(
        default=False,
        description="Implicit multi-column layout from X-coordinate clustering",
    )
    has_layout_antipattern: bool = Field(
        default=False,
        description="Composite flag: sidebar, table, implicit table, or multi-column",
    )
    image_count: int = Field(..., ge=0, description="Embedded image count via PyMuPDF")
    image_details: list[ImageDetail] = Field(default_factory=list)
    vector_drawing_count: int = Field(default=0, ge=0, description="Vector/canvas drawing count")
    non_standard_font_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Share of text spans using non-standard font families",
    )
    reading_order_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Agreement between visual order and PDF stream order",
    )
    font_count: int = Field(..., ge=0, description="Unique font span count across pages")
    is_scanned: bool = Field(..., description="True when extracted text is too short to be selectable")
    section_headers_found: list[str] = Field(default_factory=list)
    text_extraction_sample: str = Field(
        ...,
        description="Sample of extracted raw text used for field-extraction checks",
    )
    has_non_standard_bullets: bool = Field(
        default=False,
        description="Non-standard bullet glyphs (icons/symbols) detected",
    )
    margin_inches: dict | None = Field(
        default=None,
        description="Content margins vs page edges (inches)",
    )


class ATSEvaluation(BaseModel):
    """
    ATS evaluation with two clearly separated outputs:

    - parseability_pass: binary, cited gates (real extraction risk)
    - optimization_score: 0-100 heuristic quality index (NOT pass/fail)
    """

    parseability_pass: bool = Field(
        ...,
        description=(
            "True when all hard parseability gates pass AND structural_confidence "
            "meets the calibrated threshold"
        ),
    )
    structural_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Weighted average of soft gate scores (contact, fonts, margins, headings, "
            "bullets, anti_spam). Calibrated against internal benchmark — not vendor-derived."
        ),
    )
    structural_confidence_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Minimum structural_confidence required for parseability_pass",
    )
    confidence_zone: Literal["clear_pass", "borderline", "clear_fail"] = Field(
        ...,
        description=(
            "Certainty band: clear_pass (well above threshold), borderline (within "
            "BORDERLINE_MARGIN of threshold), clear_fail (hard gate fail or well below)"
        ),
    )
    parseability_note: str | None = Field(
        default=None,
        description="Human-readable caveat when confidence_zone is borderline",
    )
    parseability_gates: list[ParseabilityGateResult] = Field(
        default_factory=list,
        description="Per-gate pass/fail with source references",
    )
    optimization_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Heuristic resume quality score — NOT ATS pass/fail",
    )
    optimization_is_heuristic: bool = Field(
        default=True,
        description="Always true; optimization weights are not vendor-derived",
    )

    # Backward-compatible fields
    ats_score: int = Field(..., ge=0, le=100, description="Alias for optimization_score")
    pass_status: bool = Field(..., description="Alias for parseability_pass")
    category_scores: dict[str, CategoryScoreResult] = Field(
        default_factory=dict,
        description="Optimization component breakdown (heuristic)",
    )
    failed_rules: list[FailedRuleTipResult] = Field(
        default_factory=list,
        description="Failed parseability gates",
    )
    layout_penalties: list[str] = Field(
        default_factory=list,
        description="Failed parseability gate IDs",
    )
    score_ceiling_applied: int | None = Field(default=None)
    features: ATSFeatures | None = None


ATSParseEvaluation = ATSEvaluation
RuleCheckResult = FailedRuleTipResult
ParseCheckResult = FailedRuleTipResult


class HealthResponse(BaseModel):
    """Liveness payload."""

    status: str = "ok"
    version: str


class ErrorResponse(BaseModel):
    """Structured error body."""

    detail: str
    error_code: str | None = None
