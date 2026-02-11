"""Stage 4: OPTIMIZE — Multi-stage pipeline optimization.

Dispatches each optimization stage to the appropriate optimizer:
- "bootstrap_fewshot" → optimize_bootstrap.py (for classify, filter)
- "gepa_coding_agent" → optimize_gepa_program.py (for diagnose)

The CompilerAgent wraps each stage with quality checks and
diagnose/fix/retry logic.
"""

import logging
from typing import Callable

import dspy

from llm_compiler.parse import CompiledProgram, Dataset, OptimizationStage
from llm_compiler.metric import build_metric
from llm_compiler.compiler_agent import (
    CompilerAgent,
    check_score_threshold,
    check_parse_success_rate,
    check_no_overfitting,
)

log = logging.getLogger(__name__)


def optimize(
    program: CompiledProgram,
    dataset: Dataset,
    target_lm: dspy.BaseLM,
    sandbox=None,
) -> tuple[dict[str, dspy.Module], dict[str, float], CompilerAgent]:
    """Multi-stage optimization.

    Args:
        program: Compiled program with stages config
        dataset: Training and evaluation dataset
        target_lm: Configured DSPy LM for the target model
        sandbox: Sandbox executor

    Returns:
        (stage_modules, stage_scores, compiler_agent)
        stage_modules: dict of stage_name -> optimized dspy.Module
        stage_scores: dict of stage_name -> eval_score
        compiler_agent: the agent with step results for reporting
    """
    dspy.configure(lm=target_lm)

    agent = CompilerAgent(max_retries=3)
    stage_modules = {}
    stage_scores = {}

    stages = program.stages
    if not stages:
        # Fallback: single-stage GEPA optimization (backward compat)
        log.warning("No optimization stages configured — falling back to single-stage GEPA")
        return _fallback_single_stage(program, dataset, target_lm, sandbox)

    log.info(f"Optimization: {len(stages)} stages")
    for s in stages:
        log.info(f"  {s.name}: {s.optimizer} (seed: {s.seed_prompt})")

    overall_metric = dataset.metric or program.metric

    for stage in stages:
        log.info(f"")
        log.info(f"── Optimizing: {stage.name} ({stage.optimizer}) ──")

        # Build stage-specific metric
        if stage.metric_config and stage.metric_config.get("type"):
            stage_metric = build_metric(stage.metric_config, sandbox=sandbox)
        else:
            stage_metric = overall_metric

        # Build quality checks for this stage
        seed_prompt_text = ""
        try:
            from llm_compiler.optimize_bootstrap import _load_seed_prompt
            seed_prompt_text = _load_seed_prompt(stage.seed_prompt, program.base_prompts_dir)
        except FileNotFoundError:
            pass

        work_dir = program.sandbox.work_dir if program.sandbox else None

        checks = [
            check_parse_success_rate,
            lambda result, sp=seed_prompt_text, wd=work_dir: check_no_overfitting(result, sp, wd),
            lambda result: check_score_threshold(result, stage.config.get("threshold", 0.5)),
        ]

        if stage.optimizer == "bootstrap_fewshot":
            step_result = agent.run_with_monitoring(
                step_name=f"optimize_{stage.name}",
                fn=_run_bootstrap,
                fn_args={
                    "stage": stage,
                    "program": program,
                    "dataset": dataset,
                    "target_lm": target_lm,
                    "metric": stage_metric,
                },
                checks=checks,
            )
        elif stage.optimizer == "gepa_coding_agent":
            step_result = agent.run_with_monitoring(
                step_name=f"optimize_{stage.name}",
                fn=_run_gepa,
                fn_args={
                    "stage": stage,
                    "program": program,
                    "dataset": dataset,
                    "target_lm": target_lm,
                    "metric": stage_metric,
                },
                checks=checks,
            )
        else:
            raise ValueError(f"Unknown optimizer: {stage.optimizer}")

        if step_result.result:
            module, score = step_result.result
            stage_modules[stage.name] = module
            stage_scores[stage.name] = score
            log.info(f"[{stage.name}] Final score: {score:.3f}")
        else:
            log.error(f"[{stage.name}] Optimization failed — no module produced")
            stage_scores[stage.name] = 0.0

    log.info("")
    log.info("── Optimization Summary ──")
    for name, score in stage_scores.items():
        log.info(f"  {name}: {score:.3f}")

    return stage_modules, stage_scores, agent


def _run_bootstrap(
    stage: OptimizationStage,
    program: CompiledProgram,
    dataset: Dataset,
    target_lm: dspy.BaseLM,
    metric: Callable,
) -> tuple[dspy.Module, float]:
    """Run BootstrapFewShot for a stage."""
    from llm_compiler.optimize_bootstrap import optimize_bootstrap
    return optimize_bootstrap(stage, program, dataset, target_lm, metric)


def _run_gepa(
    stage: OptimizationStage,
    program: CompiledProgram,
    dataset: Dataset,
    target_lm: dspy.BaseLM,
    metric: Callable,
) -> tuple[dspy.Module, float]:
    """Run GEPA for a stage."""
    from llm_compiler.optimize_gepa_program import optimize_gepa
    return optimize_gepa(stage, program, dataset, target_lm, metric)


def _fallback_single_stage(program, dataset, target_lm, sandbox):
    """Backward-compatible single-stage GEPA optimization."""
    from llm_compiler.optimize_gepa_program import optimize_gepa

    # Create a synthetic stage from the old-style config
    stage = OptimizationStage(
        name="diagnose",
        seed_prompt="diagnoze.txt",
        optimizer="gepa_coding_agent",
        signature=str(program.target_agent.signature),
        config=program.optimization_config,
    )

    metric = dataset.metric or program.metric
    module, score = optimize_gepa(stage, program, dataset, target_lm, metric)

    agent = CompilerAgent()
    return {"diagnose": module}, {"diagnose": score}, agent
