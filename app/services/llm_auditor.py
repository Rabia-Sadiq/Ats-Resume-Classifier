"""
Deterministic ATS weighted scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import Settings
from app.models.schemas import ATSEvaluation, ATSFeatures, CategoryScoreResult, FailedRuleTipResult, ParseabilityGateResult
from app.services.ats_scorer import evaluate_ats_parseability


async def audit_resume_features(
    features: dict[str, Any],
    settings: Settings,
    pdf_path: str | Path | None = None,
    job_description: str | None = None,
) -> ATSEvaluation:
    _ = settings
    if pdf_path is None:
        raise ValueError("pdf_path is required for ATS scoring")
    result = evaluate_ats_parseability(
        pdf_path,
        features=features,
        job_description=job_description,
    )
    return ATSEvaluation(
        parseability_pass=result.parseability_pass,
        parseability_gates=[
            ParseabilityGateResult(
                gate_id=g.gate_id,
                passed=g.passed,
                details=g.details,
                reference=g.reference,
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
        failed_rules=[FailedRuleTipResult(rule=t.rule, tip=t.tip) for t in result.failed_rules],
        layout_penalties=result.layout_penalties,
        score_ceiling_applied=result.score_ceiling_applied,
        features=ATSFeatures.model_validate(features),
    )
