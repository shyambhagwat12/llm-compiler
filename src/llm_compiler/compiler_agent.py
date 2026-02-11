"""Execution-aware compiler agent that monitors, diagnoses, and fixes issues.

Wraps each compilation step with quality checks. When a check fails, the
agent diagnoses the problem and applies fixes before retrying (up to max_retries).

Real problems this handles (from actual debugging sessions):
- Gemini wraps JSON in ```json fences → DSPy can't parse → add fence stripping
- 13/16 training examples from one document → skewed dataset → regenerate with quotas
- GEPA evolved prompt hardcodes domain facts → overfitting → add anti-overfit constraint
- Parse failure rate >30% → switch to direct API call or reduce output size
- Incorrect API parameters → catch, inspect source, fix and re-run
"""

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import dspy

log = logging.getLogger(__name__)


@dataclass
class QualityIssue:
    """A detected quality problem from a check."""
    check_name: str
    severity: str  # "warning" or "error"
    description: str
    details: dict = field(default_factory=dict)


@dataclass
class StepResult:
    """Result of a monitored step."""
    step_name: str
    result: Any
    score: float = 0.0
    issues: list[QualityIssue] = field(default_factory=list)
    attempts: int = 1
    fixes_applied: list[str] = field(default_factory=list)


class CompilerAgent:
    """Execution-aware compiler that monitors, diagnoses, and fixes issues."""

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self.step_results: list[StepResult] = []

    def run_with_monitoring(
        self,
        step_name: str,
        fn: Callable,
        fn_args: dict,
        checks: list[Callable] | None = None,
        work_dir: str | None = None,
    ) -> StepResult:
        """Run a step, inspect output, diagnose issues, fix and retry.

        Args:
            step_name: Human-readable step name (e.g., "synthesize", "optimize_classify")
            fn: The function to run. Must return a result object.
            fn_args: Keyword arguments to pass to fn.
            checks: List of check functions. Each takes (result) -> QualityIssue | None.
            work_dir: Workspace directory for ripgrep-based quality checks.

        Returns:
            StepResult with the final result and any issues/fixes.
        """
        checks = checks or []
        fixes_applied = []

        for attempt in range(1, self.max_retries + 1):
            log.info(f"[CompilerAgent] {step_name} — attempt {attempt}/{self.max_retries}")

            try:
                result = fn(**fn_args)
            except Exception as e:
                log.error(f"[CompilerAgent] {step_name} raised: {e}")
                issue = self._diagnose_exception(step_name, e)
                fix = self._apply_exception_fix(step_name, e, fn_args)
                if fix:
                    fixes_applied.append(fix)
                    log.info(f"[CompilerAgent] Applied fix: {fix}")
                    continue
                else:
                    # Can't fix — return error result
                    step_result = StepResult(
                        step_name=step_name,
                        result=None,
                        issues=[issue],
                        attempts=attempt,
                        fixes_applied=fixes_applied,
                    )
                    self.step_results.append(step_result)
                    raise

            # Run quality checks
            issues = []
            for check in checks:
                issue = check(result)
                if issue:
                    issues.append(issue)

            if not issues:
                log.info(f"[CompilerAgent] {step_name} passed all checks (attempt {attempt})")
                step_result = StepResult(
                    step_name=step_name,
                    result=result,
                    attempts=attempt,
                    fixes_applied=fixes_applied,
                )
                self.step_results.append(step_result)
                return step_result

            # Log issues
            error_count = sum(1 for i in issues if i.severity == "error")
            warn_count = len(issues) - error_count
            log.warning(
                f"[CompilerAgent] {step_name} has {error_count} errors, "
                f"{warn_count} warnings (attempt {attempt})"
            )
            for issue in issues:
                log.warning(f"  [{issue.severity}] {issue.check_name}: {issue.description}")

            # If only warnings, accept the result
            if error_count == 0:
                log.info(f"[CompilerAgent] {step_name} accepted with {warn_count} warnings")
                step_result = StepResult(
                    step_name=step_name,
                    result=result,
                    issues=issues,
                    attempts=attempt,
                    fixes_applied=fixes_applied,
                )
                self.step_results.append(step_result)
                return step_result

            # Try to fix errors
            if attempt < self.max_retries:
                for issue in issues:
                    if issue.severity == "error":
                        fix = self._apply_quality_fix(step_name, issue, fn_args)
                        if fix:
                            fixes_applied.append(fix)

        # Exhausted retries — return last result with issues
        log.error(f"[CompilerAgent] {step_name} failed after {self.max_retries} attempts")
        step_result = StepResult(
            step_name=step_name,
            result=result,
            issues=issues,
            attempts=self.max_retries,
            fixes_applied=fixes_applied,
        )
        self.step_results.append(step_result)
        return step_result

    def _diagnose_exception(self, step_name: str, error: Exception) -> QualityIssue:
        """Diagnose an exception from a step."""
        err_str = str(error)

        if "NoImprovementStopper" in err_str or "early_stop_patience" in err_str:
            return QualityIssue(
                check_name="api_compatibility",
                severity="error",
                description=f"GEPA API parameter error: {err_str[:200]}",
                details={"error_type": "api_parameter", "original": err_str},
            )

        if "failed to parse" in err_str.lower() or "output fields" in err_str.lower():
            return QualityIssue(
                check_name="parse_error",
                severity="error",
                description="DSPy adapter failed to parse LM output (likely markdown fences)",
                details={"error_type": "parse_failure", "original": err_str[:500]},
            )

        return QualityIssue(
            check_name="exception",
            severity="error",
            description=f"Unhandled: {err_str[:300]}",
            details={"error_type": "unknown", "original": err_str},
        )

    def _apply_exception_fix(self, step_name: str, error: Exception, fn_args: dict) -> str | None:
        """Try to fix a step that raised an exception. Returns fix description or None."""
        err_str = str(error)

        # Fix: early_stop_patience → NoImprovementStopper
        if "early_stop_patience" in err_str:
            if "config" in fn_args:
                fn_args["config"].pop("early_stop_patience", None)
                return "Removed invalid early_stop_patience parameter"

        return None

    def _apply_quality_fix(self, step_name: str, issue: QualityIssue, fn_args: dict) -> str | None:
        """Try to fix a quality issue. Returns fix description or None."""
        if issue.check_name == "distribution_balance":
            # Re-synthesize with explicit per-document quotas
            if "synthesis_config" in fn_args:
                fn_args["synthesis_config"]["enforce_distribution"] = True
                return "Enabled enforce_distribution for balanced dataset"

        if issue.check_name == "parse_success_rate":
            # Flag for the optimizer to add fence-stripping middleware
            if "config" in fn_args:
                fn_args["config"]["strip_markdown_fences"] = True
                return "Enabled markdown fence stripping"

        if issue.check_name == "overfitting":
            # Add anti-overfit clause to seed prompt
            if "seed_prompt" in fn_args:
                fn_args["seed_prompt"] += (
                    "\n\nCRITICAL: Do NOT hardcode domain-specific facts. "
                    "ALL knowledge must come from the provided materials."
                )
                return "Added anti-overfitting clause to seed prompt"

        return None

    def generate_report(self) -> str:
        """Generate a summary of all steps, issues, and fixes."""
        lines = ["## Compiler Agent Report\n"]
        for sr in self.step_results:
            status = "PASS" if not any(i.severity == "error" for i in sr.issues) else "ISSUES"
            lines.append(f"### {sr.step_name} — {status} (attempts: {sr.attempts})")
            if sr.fixes_applied:
                lines.append("Fixes applied:")
                for fix in sr.fixes_applied:
                    lines.append(f"  - {fix}")
            if sr.issues:
                lines.append("Issues:")
                for issue in sr.issues:
                    lines.append(f"  - [{issue.severity}] {issue.check_name}: {issue.description}")
            lines.append("")
        return "\n".join(lines)


# ── Quality check functions ──


def check_distribution_balance(result) -> QualityIssue | None:
    """Check that synthetic dataset has even document distribution."""
    if not hasattr(result, "train") or not result.train:
        return None

    doc_counts = Counter()
    for ex in result.train:
        # Try to identify the source document from the example
        doc = getattr(ex, "source_document", "")
        if isinstance(doc, str) and doc:
            # Extract doc identifier from first line or filename reference
            first_line = doc.split("\n")[0][:100] if doc else "unknown"
            doc_counts[first_line] += 1

    if not doc_counts:
        return None

    max_count = max(doc_counts.values())
    total = sum(doc_counts.values())
    if max_count > total * 0.4:
        return QualityIssue(
            check_name="distribution_balance",
            severity="error",
            description=f"Dataset skewed: one document has {max_count}/{total} examples (>{40}%)",
            details={"distribution": dict(doc_counts)},
        )
    return None


def check_schema_validity(result) -> QualityIssue | None:
    """Check that dataset examples have valid ground truth fields."""
    if not hasattr(result, "train") or not result.train:
        return None

    invalid = 0
    for ex in result.train:
        for field_name in ["classification_json", "diagnostic_json", "filtered_json"]:
            val = getattr(ex, field_name, None)
            if val:
                try:
                    json.loads(val) if isinstance(val, str) else None
                except json.JSONDecodeError:
                    invalid += 1

    if invalid > len(result.train) * 0.3:
        return QualityIssue(
            check_name="schema_validity",
            severity="error",
            description=f"{invalid} examples have invalid JSON in ground truth fields",
        )
    return None


def check_example_quality(
    result, work_dir: str | None = None,
) -> QualityIssue | None:
    """Check for empty or trivial examples, plus workspace coverage."""
    if not hasattr(result, "train") or not result.train:
        return None

    empty = 0
    for ex in result.train:
        student_doc = getattr(ex, "student_document", "")
        if not student_doc or len(str(student_doc)) < 20:
            empty += 1

    if empty > len(result.train) * 0.2:
        return QualityIssue(
            check_name="example_quality",
            severity="warning",
            description=f"{empty}/{len(result.train)} examples have empty/trivial student_document",
        )

    # Workspace coverage check
    if work_dir:
        from llm_compiler.workspace_search import check_example_coverage

        coverage = check_example_coverage(work_dir, result.train)
        if coverage.overall_coverage < 0.5:
            return QualityIssue(
                check_name="example_quality",
                severity="warning",
                description=(
                    f"Synthetic examples have low workspace coverage "
                    f"({coverage.overall_coverage:.0%}): "
                    f"{len(coverage.ungrounded_examples)} examples ungrounded"
                ),
                details={
                    "overall_coverage": coverage.overall_coverage,
                    "ungrounded_indices": coverage.ungrounded_examples[:10],
                },
            )

    return None


def check_score_threshold(result, threshold: float = 0.6) -> QualityIssue | None:
    """Check that optimization score meets threshold."""
    if isinstance(result, tuple) and len(result) == 2:
        _, score = result
        if score < threshold:
            return QualityIssue(
                check_name="score_threshold",
                severity="warning" if score > 0.3 else "error",
                description=f"Eval score {score:.3f} below threshold {threshold}",
                details={"score": score, "threshold": threshold},
            )
    return None


def check_parse_success_rate(result) -> QualityIssue | None:
    """Check that >70% of outputs parsed successfully (not score=0 from parse failure)."""
    if not isinstance(result, tuple) or len(result) < 2:
        return None
    module, score = result[:2]
    # Can't check individual parse rates without trajectories — rely on score
    if score == 0.0:
        return QualityIssue(
            check_name="parse_success_rate",
            severity="error",
            description="Score is 0.0 — likely all outputs failed to parse",
        )
    return None


def check_no_overfitting(
    result, seed_prompt: str = "", work_dir: str | None = None,
) -> QualityIssue | None:
    """Check that evolved prompt doesn't hardcode domain-specific facts.

    Uses ripgrep to search workspace files and distinguish workspace-sourced
    terms from hallucinated ones. Falls back to a no-op if work_dir is None.
    """
    if not isinstance(result, tuple) or len(result) < 2:
        return None
    module = result[0]

    evolved_prompt = ""
    if hasattr(module, "_gepa_best_instruction"):
        evolved_prompt = module._gepa_best_instruction
    elif hasattr(module, "signature"):
        evolved_prompt = str(module.signature.instructions)

    if not evolved_prompt or not seed_prompt:
        return None

    if not work_dir:
        return None

    from llm_compiler.workspace_search import classify_prompt_terms

    classification = classify_prompt_terms(work_dir, evolved_prompt, seed_prompt)

    log.info(
        f"Overfitting check: {len(classification.workspace_grounded)} grounded, "
        f"{len(classification.potentially_hallucinated)} hallucinated, "
        f"ratio={classification.coverage_ratio:.2f}"
    )

    if classification.coverage_ratio < 0.7 and classification.potentially_hallucinated:
        return QualityIssue(
            check_name="overfitting",
            severity="warning",
            description=(
                f"Evolved prompt has {len(classification.potentially_hallucinated)} terms "
                f"not found in workspace (coverage {classification.coverage_ratio:.0%})"
            ),
            details={
                "hallucinated_terms": classification.potentially_hallucinated,
                "grounded_terms": classification.workspace_grounded,
                "coverage_ratio": classification.coverage_ratio,
            },
        )
    return None


def check_end_to_end_quality(result) -> QualityIssue | None:
    """Check that end-to-end pipeline produces acceptable results."""
    if isinstance(result, dict):
        overall = result.get("overall_score", 0.0)
        if overall < 0.4:
            return QualityIssue(
                check_name="end_to_end_quality",
                severity="error",
                description=f"End-to-end score {overall:.3f} is too low",
                details=result,
            )
    return None
