"""Stage 6: LINK — Package everything into a deployable artifact directory."""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from typing import Callable, TYPE_CHECKING

import dspy

from llm_compiler.parse import CompiledProgram, Dataset
from llm_compiler.persistence import write_json, write_jsonl

if TYPE_CHECKING:
    from llm_compiler.observability import CompilerTracer

log = logging.getLogger(__name__)


def link(
    program: CompiledProgram,
    optimized,
    dataset: Dataset,
    eval_score: float,
    artifact_dir: str,
    duration_seconds: float,
    tracer: CompilerTracer | None = None,
    skip_training_data: bool = True,
    stage_scores: dict[str, float] | None = None,
    compiler_agent=None,
    eval_results: dict | None = None,
) -> str:
    """Package the final artifact directory.

    Args:
        optimized: Either a single dspy.Module (legacy) or dict[str, dspy.Module] (multi-stage)
        stage_scores: Per-stage optimization scores
        compiler_agent: CompilerAgent with step results for reporting
        eval_results: End-to-end evaluation results

    Adds:
    - manifest.json (identity)
    - dataset/ (evaluation data)
    - stages/ (per-stage optimized prompts)
    - compilation.json (build metadata)
    - COMPILATION_REPORT.md (human-readable summary)
    """
    stage_scores = stage_scores or {}

    # Manifest
    write_json(os.path.join(artifact_dir, "manifest.json"), {
        "name": program.name,
        "version": "1.0",
        "model": program.target_config.get("model", ""),
        "target": program.target_config.get("type", "cloud"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "compiler_version": "0.1.0",
        "stages": list(stage_scores.keys()),
    })

    # Copy dataset into artifact
    dataset_dir = os.path.join(artifact_dir, "dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    train_records = [_example_to_dict(ex) for ex in dataset.train]
    eval_records = [_example_to_dict(ex) for ex in dataset.eval]
    write_jsonl(os.path.join(dataset_dir, "train.jsonl"), train_records)
    write_jsonl(os.path.join(dataset_dir, "eval.jsonl"), eval_records)
    write_json(os.path.join(dataset_dir, "metadata.json"), dataset.metadata)

    # Package per-stage artifacts
    stage_modules = optimized if isinstance(optimized, dict) else {"default": optimized}
    stages_dir = os.path.join(artifact_dir, "stages")
    os.makedirs(stages_dir, exist_ok=True)

    for stage_name, module in stage_modules.items():
        stage_dir = os.path.join(stages_dir, stage_name)
        os.makedirs(stage_dir, exist_ok=True)

        # Save optimized prompt/instructions
        if hasattr(module, "signature"):
            instructions = str(module.signature.instructions)
            # Strip workspace content from saved instructions (too large)
            marker = "=== REFERENCE MATERIALS ==="
            idx = instructions.find(marker)
            if idx >= 0:
                instructions = instructions[:idx].strip()
            with open(os.path.join(stage_dir, "optimized_prompt.txt"), "w") as f:
                f.write(instructions)

        # Save DSPy state
        try:
            state = module.dump_state()
            write_json(os.path.join(stage_dir, "dspy_state.json"), _make_serializable(state))
        except (AttributeError, TypeError):
            pass

        # Package GEPA artifacts if present
        if hasattr(module, "_gepa_result"):
            _package_gepa_artifacts(module, stage_dir)

        # Save stage score
        if stage_name in stage_scores:
            write_json(os.path.join(stage_dir, "score.json"), {
                "stage": stage_name,
                "eval_score": stage_scores[stage_name],
            })

    # Export fine-tuning training data (opt-in via --link flag)
    training_pairs = []
    if skip_training_data:
        log.info("Skipping fine-tuning data export (use --link to enable)")

    # Flush traces if tracing is enabled
    trace_counts = {}
    if tracer:
        traces_dir = os.path.join(artifact_dir, "traces")
        log.info("Flushing traces...")
        tracer.flush(traces_dir)
        trace_counts = {
            "tool_calls": len(tracer._tool_calls),
            "lm_calls": len(tracer._lm_calls),
            "evaluations": len(tracer._evaluations),
        }

    # Compilation metadata
    compilation_meta = {
        "task_file": program.name,
        "model": program.target_config.get("model", ""),
        "target": program.target_config.get("type", "cloud"),
        "stages": {name: score for name, score in stage_scores.items()},
        "overall_score": eval_score,
        "duration_seconds": round(duration_seconds, 1),
        "dataset_size": len(dataset.train) + len(dataset.eval),
        "tools": [t["name"] for t in program.tools_spec],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if trace_counts:
        compilation_meta["traces"] = trace_counts
    if eval_results:
        compilation_meta["evaluation"] = {
            "per_stage": eval_results.get("per_stage", {}),
            "overall_score": eval_results.get("overall_score", 0.0),
        }
    write_json(os.path.join(artifact_dir, "compilation.json"), compilation_meta)

    # Compilation report
    observability_section = tracer.generate_report_section() if tracer else None
    agent_report = compiler_agent.generate_report() if compiler_agent else None
    report = _generate_multistage_report(
        program, eval_score, stage_scores, dataset, duration_seconds,
        observability_section, agent_report, eval_results,
    )
    with open(os.path.join(artifact_dir, "COMPILATION_REPORT.md"), "w") as f:
        f.write(report)

    log.info(f"Artifact linked: {artifact_dir}")
    return artifact_dir


def _package_gepa_artifacts(optimized: dspy.Module, artifact_dir: str) -> dict:
    """Package GEPA evolution artifacts into the artifact directory.

    Creates:
    - gepa/best_instruction_prompt.txt — winning evolved instruction prompt
    - gepa/traces.db — copy of SQLite trace database
    - gepa/evolution_summary.json — metrics + trajectory
    - gepa/candidates/candidate_NNN_score_X.XXX.txt — all evolved instruction prompts
    """
    gepa_dir = os.path.join(artifact_dir, "gepa")
    candidates_dir = os.path.join(gepa_dir, "candidates")
    os.makedirs(candidates_dir, exist_ok=True)

    result = optimized._gepa_result
    best_instruction = getattr(optimized, "_gepa_best_instruction", "")
    db_path = getattr(optimized, "_gepa_trace_db_path", "")

    # Best instruction prompt
    if best_instruction:
        with open(os.path.join(gepa_dir, "best_instruction_prompt.txt"), "w") as f:
            f.write(best_instruction)
        log.info(f"GEPA: saved best instruction prompt ({len(best_instruction)} chars)")

    # Copy SQLite trace DB
    if db_path and os.path.exists(db_path):
        shutil.copy2(db_path, os.path.join(gepa_dir, "traces.db"))
        log.info(f"GEPA: copied traces.db")

    # Save all candidates with scores
    for i, (candidate, score) in enumerate(
        zip(result.candidates, result.val_aggregate_scores)
    ):
        instruction = candidate.get("instruction_prompt", "")
        if instruction:
            filename = f"candidate_{i:03d}_score_{score:.3f}.txt"
            with open(os.path.join(candidates_dir, filename), "w") as f:
                f.write(instruction)

    log.info(f"GEPA: saved {len(result.candidates)} candidate instruction prompts")

    # Evolution summary
    summary = {
        "best_idx": result.best_idx,
        "best_score": result.val_aggregate_scores[result.best_idx],
        "total_candidates": len(result.candidates),
        "total_metric_calls": result.total_metric_calls,
        "score_trajectory": [
            {"idx": i, "score": s, "method": "seed" if i == 0 else "evolved"}
            for i, s in enumerate(result.val_aggregate_scores)
        ],
        "per_instance_scores": {
            str(k): v for k, v in result.val_subscores[result.best_idx].items()
        } if result.val_subscores else {},
    }
    write_json(os.path.join(gepa_dir, "evolution_summary.json"), summary)
    log.info(f"GEPA: saved evolution_summary.json")

    return {
        "best_score": summary["best_score"],
        "total_candidates": summary["total_candidates"],
        "total_metric_calls": summary["total_metric_calls"],
    }


def _export_training_data(
    optimized: dspy.Module,
    dataset: Dataset,
    metric: Callable,
    output_dir: str,
    min_score: float = 0.5,
) -> list[dict]:
    """Run optimized program on dataset, export high-quality pairs for fine-tuning."""
    training_pairs = []

    all_examples = dataset.train + dataset.eval
    for example in all_examples:
        try:
            prediction = optimized(**dict(example.inputs()))
            score = metric(example, prediction)

            if score and (score is True or score >= min_score):
                input_dict = {k: str(getattr(example, k, '')) for k in example.inputs()}
                output_keys = [k for k in prediction.keys() if k not in example.inputs()]
                output_dict = {k: str(getattr(prediction, k, '')) for k in output_keys}

                pair = {
                    "messages": [
                        {"role": "user", "content": json.dumps(input_dict)},
                        {"role": "assistant", "content": json.dumps(output_dict)},
                    ],
                }
                training_pairs.append(pair)
        except Exception as e:
            log.debug(f"Skipping example for training data export: {e}")
            continue

    # Save
    os.makedirs(output_dir, exist_ok=True)
    write_jsonl(os.path.join(output_dir, "train.jsonl"), training_pairs)

    return training_pairs


def _make_serializable(obj):
    """Make DSPy state dict JSON-serializable."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        return str(obj)


def _generate_multistage_report(
    program: CompiledProgram,
    eval_score: float,
    stage_scores: dict[str, float],
    dataset: Dataset,
    duration: float,
    observability_section: str | None = None,
    agent_report: str | None = None,
    eval_results: dict | None = None,
) -> str:
    """Generate a human-readable compilation report for multi-stage pipeline."""
    stages_table = ""
    for name, score in stage_scores.items():
        stages_table += f"| {name} | {score:.2%} |\n"

    eval_section = ""
    if eval_results:
        eval_section = "\n## End-to-End Evaluation\n\n"
        eval_section += f"Overall score: {eval_results.get('overall_score', 0.0):.2%}\n\n"
        per_stage = eval_results.get("per_stage", {})
        if per_stage:
            eval_section += "| Stage | Mean Score | Zero Scores |\n|-------|-----------|-------------|\n"
            for name, stats in per_stage.items():
                eval_section += (
                    f"| {name} | {stats.get('mean_score', 0.0):.2%} | "
                    f"{stats.get('zero_scores', 0)}/{stats.get('num_examples', 0)} |\n"
                )

    return f"""# Compilation Report: {program.name}

## Summary

| Metric | Value |
|--------|-------|
| Task | {program.name} |
| Model | {program.target_config.get('model', 'N/A')} |
| Target | {program.target_config.get('type', 'cloud')} |
| Overall Eval Score | {eval_score:.2%} |
| Duration | {duration:.1f}s |
| Dataset Size | {len(dataset.train)} train + {len(dataset.eval)} eval |
| Stages | {len(stage_scores)} |

## Per-Stage Optimization Scores

| Stage | Score |
|-------|-------|
{stages_table}

## Description

{program.description}

## Signature

`{str(program.target_agent.signature)}`
{eval_section}
## Files

```
artifact/
├── manifest.json           # Identity and version
├── stages/
│   ├── classify/
│   │   ├── optimized_prompt.txt
│   │   ├── dspy_state.json
│   │   └── score.json
│   ├── diagnose/
│   │   ├── optimized_prompt.txt
│   │   ├── dspy_state.json
│   │   ├── score.json
│   │   └── gepa/           # GEPA artifacts (if used)
│   └── filter/
│       ├── optimized_prompt.txt
│       ├── dspy_state.json
│       └── score.json
├── dataset/
│   ├── train.jsonl
│   ├── eval.jsonl
│   └── metadata.json
├── compilation.json
└── COMPILATION_REPORT.md    # This file
```
{f"""
{observability_section}
""" if observability_section else ""}
{f"""
{agent_report}
""" if agent_report else ""}
---
Generated by llm-compiler v0.1.0
"""


def _example_to_dict(ex: dspy.Example) -> dict:
    """Convert dspy.Example to serializable dict."""
    d = {}
    for key in ex.keys():
        val = getattr(ex, key, None)
        d[key] = val
    return d
