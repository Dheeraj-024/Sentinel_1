"""Deterministic, scope-aware assessment status evaluation for Sentinel V1.

Assessment status resolution (aligned with Review Focus #2 & v1.2 §7.1):
- Any requested category not successfully evaluated (missing config/zones or
  listed in failed_components) is recorded in ``not_assessed``.
- ``NO_ALERT_TRIGGERED`` is emitted ONLY when ``requested_scope`` is non-empty,
  every requested category was evaluated without failure, and no rule triggered.
- If ``requested_scope`` is non-empty and any requested category is un-evaluated
  (e.g., ``INTRUSION`` or ``LOITERING`` requested without configured camera zones,
  or a scoped component failed), return ``NOT_ASSESSED`` regardless of whether
  detections/observations exist.
- ``OBSERVATION`` is emitted only when ``requested_scope`` is empty, no component
  failed, and ``has_observations=True``.
- ``BENIGN`` is never returned by V1.
"""

from __future__ import annotations

from .enums import AssessmentStatus


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        norm = raw.strip().upper()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def evaluate_assessment(
    requested_scope: list[str],
    evaluated_scope: list[str],
    triggered_rules: list[str],
    failed_components: list[str],
    has_observations: bool,
) -> tuple[AssessmentStatus, list[str], list[str], list[str]]:
    """Return ``(status, assessment_scope, not_assessed, reasons)``."""
    req = _dedupe(requested_scope)
    failed = set(_dedupe(failed_components))
    evaluated_ok = [item for item in _dedupe(evaluated_scope) if item not in failed]
    evaluated_ok_set = set(evaluated_ok)

    not_assessed: list[str] = []
    reasons: list[str] = []

    for item in req:
        if item in failed:
            not_assessed.append(item)
            reasons.append(f"Component '{item}' failed during evaluation.")
        elif item not in evaluated_ok_set:
            not_assessed.append(item)
            reasons.append(f"Requested category '{item}' was not configured or evaluated.")

    # Any failed item outside requested scope is still noted explicitly.
    for item in sorted(failed):
        if item not in not_assessed:
            not_assessed.append(item)
            reasons.append(f"Component '{item}' failed during evaluation.")

    triggers = _dedupe(triggered_rules)
    if triggers:
        is_high = any(t.startswith("HIGH_PRIORITY") for t in triggers)
        status = (
            AssessmentStatus.HIGH_PRIORITY_REVIEW
            if is_high
            else AssessmentStatus.REVIEW_REQUIRED
        )
        reasons.append(f"Triggered rules: {', '.join(triggers)}.")
        return status, evaluated_ok, not_assessed, reasons

    all_requested_evaluated = bool(req) and all(item in evaluated_ok_set for item in req)
    if all_requested_evaluated and not failed:
        reasons.append(
            f"All requested categories ({', '.join(evaluated_ok)}) evaluated with no alert triggered."
        )
        return AssessmentStatus.NO_ALERT_TRIGGERED, evaluated_ok, not_assessed, reasons

    if req and not_assessed:
        return AssessmentStatus.NOT_ASSESSED, evaluated_ok, not_assessed, reasons

    if failed:
        return AssessmentStatus.NOT_ASSESSED, evaluated_ok, not_assessed, reasons

    if has_observations:
        reasons.append(
            "Supported objects were observed with no alert-triggering scope configured."
        )
        return AssessmentStatus.OBSERVATION, evaluated_ok, not_assessed, reasons

    if not reasons:
        reasons.append("No assessment categories were configured or evaluated.")
    return AssessmentStatus.NOT_ASSESSED, evaluated_ok, not_assessed, reasons
