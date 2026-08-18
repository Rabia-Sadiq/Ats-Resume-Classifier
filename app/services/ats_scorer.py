"""
ATS evaluation — parseability (binary) + optimization (heuristic 0–100).

Parseability uses cited gates in parseability_scorer.py.
Optimization uses heuristic weights documented in ats_standards.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.services.optimization_scorer import OptimizationComponent, OptimizationResult, evaluate_optimization
from app.services.parseability_scorer import ParseabilityGate, ParseabilityResult, evaluate_parseability
from app.services.weighted_ats_scorer import CategoryScore, FailedRuleTip


@dataclass
class ATSEvaluationResult:
    """Combined parseability + optimization outputs."""

    parseability_pass: bool
    structural_confidence: float = 0.0
    structural_confidence_threshold: float = 0.60
    confidence_zone: str = "clear_fail"
    parseability_note: str | None = None
    parseability_gates: list[ParseabilityGate] = field(default_factory=list)
    parseability_failed_gate_ids: list[str] = field(default_factory=list)

    optimization_score: int = 0
    optimization_components: list[OptimizationComponent] = field(default_factory=list)
    optimization_is_heuristic: bool = True

    # Backward-compatible aliases for eval scripts / API
    ats_score: int = 0
    pass_status: bool = False
    category_scores: dict[str, CategoryScore] = field(default_factory=dict)
    failed_rules: list[FailedRuleTip] = field(default_factory=list)
    layout_penalties: list[str] = field(default_factory=list)
    score_ceiling_applied: int | None = None
    is_ats_parseable: bool = False
    parsing_status: str = "FAILED"
    failed_rule_keys: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "parseability_pass": self.parseability_pass,
            "structural_confidence": self.structural_confidence,
            "structural_confidence_threshold": self.structural_confidence_threshold,
            "optimization_score": self.optimization_score,
            "optimization_is_heuristic": self.optimization_is_heuristic,
            "pass_status": self.pass_status,
            "ats_score": self.ats_score,
        }


def _gates_to_failed_tips(gates: list[ParseabilityGate]) -> list[FailedRuleTip]:
    return [
        FailedRuleTip(g.gate_id, f"{g.details} [{g.reference}]")
        for g in gates
        if not g.passed
    ]


def _components_to_category_scores(
    components: list[OptimizationComponent],
) -> dict[str, CategoryScore]:
    return {
        c.component_id: CategoryScore(
            weight=c.weight,
            bucket_score=c.score,
            weighted_contribution=c.weighted_contribution,
        )
        for c in components
    }


def evaluate_ats_parseability(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> ATSEvaluationResult:
    """Run parseability gates and optimization heuristic score."""
    parse = evaluate_parseability(pdf_path, features=features)
    optim = evaluate_optimization(pdf_path, features=features, job_description=job_description)

    return ATSEvaluationResult(
        parseability_pass=parse.parseability_pass,
        structural_confidence=parse.structural_confidence,
        structural_confidence_threshold=parse.structural_confidence_threshold,
        confidence_zone=parse.confidence_zone,
        parseability_note=parse.parseability_note,
        parseability_gates=parse.gates,
        parseability_failed_gate_ids=parse.failed_gate_ids,
        optimization_score=optim.optimization_score,
        optimization_components=optim.components,
        optimization_is_heuristic=optim.is_heuristic,
        ats_score=optim.optimization_score,
        pass_status=parse.parseability_pass,
        category_scores=_components_to_category_scores(optim.components),
        failed_rules=_gates_to_failed_tips(parse.gates),
        layout_penalties=list(parse.failed_gate_ids),
        score_ceiling_applied=None,
        is_ats_parseable=parse.parseability_pass,
        parsing_status="PASSED" if parse.parseability_pass else "FAILED",
        failed_rule_keys=list(parse.failed_gate_ids),
    )


def score_ats_features(
    pdf_path: str | Path,
    features: dict[str, Any] | None = None,
    job_description: str | None = None,
) -> ATSEvaluationResult:
    return evaluate_ats_parseability(pdf_path, features=features, job_description=job_description)


ATSParseResult = ATSEvaluationResult
ATSScoreResult = ATSEvaluationResult
WeightedATSResult = ATSEvaluationResult


def parse_result_to_pred(result: ATSEvaluationResult) -> Literal["ATS", "Non-ATS"]:
    return "ATS" if result.parseability_pass else "Non-ATS"


def summarize_failed_checks(result: ATSEvaluationResult) -> list[str]:
    return list(result.parseability_failed_gate_ids)
