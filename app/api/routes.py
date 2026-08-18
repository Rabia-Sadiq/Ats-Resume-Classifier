"""API route handlers."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.models.schemas import (
    ATSEvaluation,
    ATSFeatures,
    CategoryScoreResult,
    ErrorResponse,
    FailedRuleTipResult,
    HealthResponse,
    ParseabilityGateResult,
)
from app.services.ats_scorer import evaluate_ats_parseability
from app.services.feature_extractor import extract_pdf_ats_features

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Liveness check",
)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", version=settings.app_version)


@router.post(
    "/api/ats-check",
    response_model=ATSEvaluation,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["ats"],
    summary="Evaluate resume PDF parseability and optimization score",
)
async def ats_check(
    file: UploadFile = File(..., description="Resume PDF to evaluate"),
    job_description: str | None = Form(
        default=None,
        description="Optional job description for keyword/skills matching",
    ),
    settings: Settings = Depends(get_settings),
) -> ATSEvaluation:
    """
    Evaluate resume parseability (hard gates + structural confidence) and
    optimization score (heuristic 0–100).

    pass_status is True when hard gates pass and structural_confidence meets threshold.
    """
    filename = (file.filename or "upload.pdf").strip()
    content_type = (file.content_type or "").lower()

    if not filename.lower().endswith(".pdf") and content_type not in {
        "application/pdf",
        "application/x-pdf",
    }:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported. Upload a .pdf resume.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    try:
        data = await file.read()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to read upload")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {exc}",
        ) from exc
    finally:
        await file.close()

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum size of {settings.max_upload_size_mb} MB.",
        )
    if not data.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File does not appear to be a valid PDF (missing %PDF header).",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        logger.info("Scoring ATS resume %s (%d bytes)", filename, len(data))
        try:
            features = extract_pdf_ats_features(tmp_path)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Feature extraction failed")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to parse PDF structure: {exc}",
            ) from exc

        result = evaluate_ats_parseability(
            tmp_path,
            features=features,
            job_description=job_description,
        )
        return ATSEvaluation(
            parseability_pass=result.parseability_pass,
            structural_confidence=result.structural_confidence,
            structural_confidence_threshold=result.structural_confidence_threshold,
            confidence_zone=result.confidence_zone,
            parseability_note=result.parseability_note,
            parseability_gates=[
                ParseabilityGateResult(
                    gate_id=g.gate_id,
                    passed=g.passed,
                    details=g.details,
                    reference=g.reference,
                    tier=g.tier,
                    soft_score=g.soft_score,
                )
                for g in result.parseability_gates
            ],
            optimization_score=result.optimization_score,
            optimization_is_heuristic=result.optimization_is_heuristic,
            ats_score=result.optimization_score,
            pass_status=result.parseability_pass,
            category_scores={
                k: CategoryScoreResult(
                    weight=v.weight,
                    bucket_score=v.bucket_score,
                    weighted_contribution=v.weighted_contribution,
                )
                for k, v in result.category_scores.items()
            },
            failed_rules=[
                FailedRuleTipResult(rule=t.rule, tip=t.tip) for t in result.failed_rules
            ],
            layout_penalties=result.layout_penalties,
            score_ceiling_applied=result.score_ceiling_applied,
            features=ATSFeatures.model_validate(features),
        )

    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete temp file %s", tmp_path, exc_info=True)
