"""End-to-end pipeline evaluator — runs CLASSIFY → DIAGNOSE → FILTER on eval set.

Reports per-stage scores and overall pipeline quality.
"""

import json
import logging
import time
from typing import Callable

import dspy

from llm_compiler.parse import Dataset

log = logging.getLogger(__name__)


def evaluate_pipeline(
    stages: dict[str, dspy.Module],
    dataset: Dataset,
    stage_metrics: dict[str, Callable],
    overall_metric: Callable,
) -> dict:
    """Run the full pipeline on the eval set and report scores.

    Args:
        stages: Dict of stage_name -> optimized module
            (e.g., {"classify": module, "diagnose": module, "filter": module})
        dataset: Evaluation dataset
        stage_metrics: Dict of stage_name -> metric function
        overall_metric: Metric for the final pipeline output

    Returns:
        Dict with per-stage scores, overall score, latency stats.
    """
    results = {
        "per_stage": {},
        "overall_score": 0.0,
        "total_examples": len(dataset.eval),
        "per_example": [],
    }

    if not dataset.eval:
        log.warning("No eval examples — skipping pipeline evaluation")
        return results

    overall_scores = []

    for i, example in enumerate(dataset.eval):
        start = time.time()
        ex_result = {"example_idx": i, "stages": {}, "overall_score": 0.0}

        # Extract input args
        input_args = {}
        for k in example.inputs():
            input_args[k] = getattr(example, k, "")

        # Stage 1: CLASSIFY (if present)
        classify_output = None
        if "classify" in stages:
            try:
                pred = stages["classify"](**input_args)
                classify_output = getattr(pred, "classification_json", None)
                if classify_output and "classify" in stage_metrics:
                    score_result = stage_metrics["classify"](example, pred)
                    score = _extract_score(score_result)
                    ex_result["stages"]["classify"] = {"score": score, "output_len": len(str(classify_output))}
                else:
                    ex_result["stages"]["classify"] = {"score": 0.0, "note": "no output or no metric"}
            except Exception as e:
                log.warning(f"[eval {i}] CLASSIFY failed: {e}")
                ex_result["stages"]["classify"] = {"score": 0.0, "error": str(e)[:200]}

        # Stage 2: DIAGNOSE
        diagnose_output = None
        if "diagnose" in stages:
            try:
                pred = stages["diagnose"](**input_args)
                diagnose_output = getattr(pred, "diagnostic_json", None)
                if diagnose_output and "diagnose" in stage_metrics:
                    score_result = stage_metrics["diagnose"](example, pred)
                    score = _extract_score(score_result)
                    ex_result["stages"]["diagnose"] = {"score": score, "output_len": len(str(diagnose_output))}
                else:
                    ex_result["stages"]["diagnose"] = {"score": 0.0, "note": "no output or no metric"}
            except Exception as e:
                log.warning(f"[eval {i}] DIAGNOSE failed: {e}")
                ex_result["stages"]["diagnose"] = {"score": 0.0, "error": str(e)[:200]}

        # Stage 3: FILTER (takes diagnostic_json as additional input)
        filter_output = None
        if "filter" in stages:
            try:
                filter_args = dict(input_args)
                filter_args["diagnostic_json"] = diagnose_output or "{}"
                pred = stages["filter"](**filter_args)
                filter_output = getattr(pred, "filtered_json", None)
                if filter_output and "filter" in stage_metrics:
                    score_result = stage_metrics["filter"](example, pred)
                    score = _extract_score(score_result)
                    ex_result["stages"]["filter"] = {"score": score, "output_len": len(str(filter_output))}
                else:
                    ex_result["stages"]["filter"] = {"score": 0.0, "note": "no output or no metric"}
            except Exception as e:
                log.warning(f"[eval {i}] FILTER failed: {e}")
                ex_result["stages"]["filter"] = {"score": 0.0, "error": str(e)[:200]}

        # Overall score: use the final pipeline output
        final_output = filter_output or diagnose_output or classify_output or "(no output)"
        try:
            # Determine the overall output field name from the dataset
            output_fields = [k for k in example.keys() if k not in example.inputs()]
            if output_fields:
                overall_pred = dspy.Prediction(**{output_fields[0]: final_output})
            else:
                overall_pred = dspy.Prediction(filtered_json=final_output)

            score_result = overall_metric(example, overall_pred)
            overall_score = _extract_score(score_result)
        except Exception as e:
            log.warning(f"[eval {i}] Overall metric failed: {e}")
            overall_score = 0.0

        ex_result["overall_score"] = overall_score
        ex_result["elapsed_s"] = round(time.time() - start, 1)
        overall_scores.append(overall_score)
        results["per_example"].append(ex_result)

        log.info(
            f"[eval {i+1}/{len(dataset.eval)}] "
            f"overall={overall_score:.3f} "
            f"({ex_result['elapsed_s']}s)"
        )

    # Aggregate per-stage scores
    for stage_name in ["classify", "diagnose", "filter"]:
        stage_scores = [
            ex["stages"].get(stage_name, {}).get("score", 0.0)
            for ex in results["per_example"]
            if stage_name in ex.get("stages", {})
        ]
        if stage_scores:
            results["per_stage"][stage_name] = {
                "mean_score": sum(stage_scores) / len(stage_scores),
                "num_examples": len(stage_scores),
                "zero_scores": sum(1 for s in stage_scores if s == 0.0),
            }

    results["overall_score"] = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0

    log.info(f"Pipeline evaluation complete: overall={results['overall_score']:.3f}")
    for name, stats in results["per_stage"].items():
        log.info(f"  {name}: {stats['mean_score']:.3f} ({stats['zero_scores']}/{stats['num_examples']} zeros)")

    return results


def _extract_score(score_result) -> float:
    """Extract a float score from various metric return types."""
    if hasattr(score_result, "score"):
        return float(score_result.score)
    elif isinstance(score_result, bool):
        return 1.0 if score_result else 0.0
    else:
        return float(score_result)
