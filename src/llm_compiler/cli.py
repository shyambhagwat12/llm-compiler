"""CLI entry point: llm-compiler compile <task.yaml> --model <model> | llm-compiler view <artifact-dir>"""

import logging
import os
import sys
import time

import click
from dotenv import load_dotenv


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet noisy loggers
    if not verbose:
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("litellm").setLevel(logging.WARNING)


def _create_target_lm(model: str, thinking_level: str | None = None):
    """Create the appropriate LM for the target model.

    Handles special routing for Vertex AI (API key auth via google-genai).
    """
    import dspy

    # Check if this is a Gemini/Vertex AI model that needs special handling
    if model.startswith("gemini/") or model.startswith("vertex_ai/"):
        model_name = model.split("/", 1)[1]
        from llm_compiler.gemini_lm import create_gemini_lm
        max_tokens = 16384 if thinking_level else 8192
        return create_gemini_lm(
            model=model_name, max_tokens=max_tokens, thinking_level=thinking_level,
        )
    else:
        return dspy.LM(model, max_tokens=2048)


@click.group()
def cli():
    """LLM Compiler — compile task definitions into optimized LLM agents."""
    pass


@cli.command()
@click.argument("task_file", type=click.Path(exists=True))
@click.option("--model", required=True, help="Target LLM model (e.g., gemini/gemini-2.5-flash-lite)")
@click.option("--target", default="cloud", type=click.Choice(["cloud", "android", "browser"]), help="Deployment target")
@click.option("--synthesis-model", default="anthropic/claude-sonnet-4-20250514", help="Model for dataset synthesis (internal)")
@click.option("--output-dir", default=".", help="Output directory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose logging")
@click.option("--skip-optimize", is_flag=True, help="Skip optimization (just parse + synthesize + analyze)")
@click.option("--trace", is_flag=True, help="Enable observability tracing (writes trace files to artifact/traces/)")
@click.option("--link/--no-link", default=False, help="Enable fine-tuning data export in LINK phase (slow, re-runs all examples)")
@click.option("--thinking-level", type=click.Choice(["none", "low", "medium", "high"]), default=None, help="Gemini thinking depth (default: from task YAML or none)")
def compile(task_file, model, target, synthesis_model, output_dir, verbose, skip_optimize, trace, link, thinking_level):
    """Compile a task definition into an optimized LLM agent.

    TASK_FILE is a YAML file describing the agent to build.
    """
    # Load .env for API keys
    load_dotenv()

    _setup_logging(verbose)
    log = logging.getLogger("llm-compiler")

    start_time = time.time()

    log.info("=" * 60)
    log.info("LLM-COMPILER v0.1.0")
    log.info("=" * 60)
    log.info(f"Task file: {task_file}")
    log.info(f"Target model: {model}")
    log.info(f"Synthesis model: {synthesis_model}")
    log.info(f"Target platform: {target}")
    log.info(f"Output dir: {output_dir}")
    log.info("=" * 60)

    # Import here to avoid loading heavy deps on --help
    import dspy
    from llm_compiler.sandbox import SandboxExecutor
    from llm_compiler.parse import parse_task
    from llm_compiler.synthesize import DatasetSynthesizer
    from llm_compiler.analyze import analyze
    from llm_compiler.optimize import optimize
    from llm_compiler.generate import generate
    from llm_compiler.link import link as link_artifact
    from llm_compiler.evaluate_pipeline import evaluate_pipeline

    # Set up tracing if requested
    tracer = None
    if trace:
        from llm_compiler.observability import CompilerTracer
        tracer = CompilerTracer()
        dspy.configure(callbacks=[tracer])
        log.info("Tracing enabled — will write trace files to artifact/traces/")

    # Override target config
    import yaml
    with open(task_file) as f:
        raw = yaml.safe_load(f)
    if "target" not in raw:
        raw["target"] = {}
    raw["target"]["model"] = model
    raw["target"]["type"] = target

    # Resolve workspace path to absolute before writing to temp file
    if "workspace" in raw:
        task_dir = os.path.dirname(os.path.abspath(task_file))
        raw["workspace"] = os.path.normpath(os.path.join(task_dir, raw["workspace"]))

    # Write modified task back to temp location
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tf:
        yaml.dump(raw, tf, default_flow_style=False)
        task_file = tf.name

    try:
        # ── Stage 1: PARSE ──
        log.info("")
        log.info("─── Stage 1: PARSE ───")
        if tracer:
            tracer.set_phase("PARSE")
        sandbox = SandboxExecutor(work_dir=output_dir, phase="parse")
        log.info(f"Sandbox: {'srt' if sandbox.has_srt else 'subprocess'} mode")

        program = parse_task(task_file, sandbox)
        log.info(f"Parsed: {program.name}")
        log.info(f"Signature: {program.target_agent.signature}")
        log.info(f"Tools: {[t['name'] for t in program.tools_spec]}")

        # ── Stage 2: SYNTHESIZE ──
        log.info("")
        log.info("─── Stage 2: SYNTHESIZE ───")
        if tracer:
            tracer.set_phase("SYNTHESIZE")
        if program.dataset is None:
            synthesizer = DatasetSynthesizer(
                synthesis_model=synthesis_model,
                sandbox=sandbox,
            )
            dataset = synthesizer.synthesize(program, output_dir)
        else:
            dataset = program.dataset
            log.info(f"Using provided dataset: {len(dataset.train)} train, {len(dataset.eval)} eval")

        # Ensure metric is set on dataset
        if dataset.metric is None:
            dataset.metric = program.metric

        # ── Stage 3: ANALYZE ──
        log.info("")
        log.info("─── Stage 3: ANALYZE ───")
        if tracer:
            tracer.set_phase("ANALYZE")
        analysis = analyze(program, dataset)

        if skip_optimize:
            log.info("Skipping optimization (--skip-optimize flag)")
            log.info(f"Dataset: {analysis.dataset_train_size} train, {analysis.dataset_eval_size} eval")
            if tracer:
                traces_dir = os.path.join(output_dir, "artifact", "traces")
                log.info("Flushing partial traces...")
                tracer.flush(traces_dir)
            duration = time.time() - start_time
            log.info(f"Done in {duration:.1f}s")
            return

        # ── Stage 4: OPTIMIZE ──
        log.info("")
        log.info("─── Stage 4: OPTIMIZE ───")
        if tracer:
            tracer.set_phase("OPTIMIZE")
        # Resolve thinking_level: CLI flag > task YAML > none
        effective_thinking = thinking_level or raw.get("agent", {}).get("thinking_level")
        target_lm = _create_target_lm(model, thinking_level=effective_thinking)
        log.info(f"Target LM: {target_lm.model}")
        if effective_thinking:
            log.info(f"Thinking level: {effective_thinking}")
        stage_modules, stage_scores, compiler_agent = optimize(
            program, dataset, target_lm=target_lm, sandbox=sandbox
        )

        # Compute overall score as average of stage scores
        eval_score = sum(stage_scores.values()) / len(stage_scores) if stage_scores else 0.0
        log.info(f"Average optimization score: {eval_score:.3f}")

        # Log cache stats if tracing
        if tracer:
            token_stats = tracer.get_token_stats()
            if token_stats["total_prompt_tokens"] > 0:
                log.info(
                    f"Cache: {token_stats['total_cached_tokens']:,}/{token_stats['total_prompt_tokens']:,} "
                    f"prompt tokens cached ({token_stats['cache_hit_rate']:.1f}%)"
                )

        # ── Stage 5: EVALUATE ──
        log.info("")
        log.info("─── Stage 5: EVALUATE ───")
        if tracer:
            tracer.set_phase("EVALUATE")

        # Build per-stage metrics for evaluation
        from llm_compiler.metric import build_metric
        stage_metrics = {}
        for stage in program.stages:
            if stage.metric_config and stage.metric_config.get("type"):
                stage_metrics[stage.name] = build_metric(stage.metric_config, sandbox=sandbox)
            else:
                stage_metrics[stage.name] = program.metric

        overall_metric = dataset.metric or program.metric
        eval_results = evaluate_pipeline(
            stages=stage_modules,
            dataset=dataset,
            stage_metrics=stage_metrics,
            overall_metric=overall_metric,
        )

        # Use e2e score as the final score
        if eval_results.get("overall_score", 0.0) > 0:
            eval_score = eval_results["overall_score"]

        # ── Stage 6: GENERATE ──
        log.info("")
        log.info("─── Stage 6: GENERATE ───")
        if tracer:
            tracer.set_phase("GENERATE")
        # Use the first available module for generate (backward compat)
        primary_module = next(iter(stage_modules.values())) if stage_modules else program.target_agent
        artifact_dir = generate(program, primary_module, eval_score, output_dir)

        # ── Stage 7: LINK ──
        log.info("")
        log.info("─── Stage 7: LINK ───")
        if tracer:
            tracer.set_phase("LINK")
        duration = time.time() - start_time
        link_artifact(
            program, stage_modules, dataset, eval_score, artifact_dir, duration,
            tracer=tracer, skip_training_data=not link,
            stage_scores=stage_scores, compiler_agent=compiler_agent,
            eval_results=eval_results,
        )

        log.info("")
        log.info("=" * 60)
        log.info("COMPILATION COMPLETE")
        log.info(f"  Overall Score: {eval_score:.2%}")
        for name, score in stage_scores.items():
            log.info(f"  {name}: {score:.2%}")
        log.info(f"  Duration: {duration:.1f}s")
        log.info(f"  Artifact: {artifact_dir}")
        log.info("=" * 60)

    finally:
        # Clean up temp task file
        try:
            os.unlink(task_file)
        except OSError:
            pass


@cli.command()
@click.argument("artifact_dir", default="artifact", type=click.Path(exists=True))
@click.option("--port", default=8080, help="Port for web viewer")
@click.option("--no-open", is_flag=True, help="Don't auto-open browser")
def view(artifact_dir, port, no_open):
    """Open a web dashboard to explore compilation results.

    ARTIFACT_DIR is the path to the artifact directory (default: artifact/).
    """
    from llm_compiler.viewer import serve
    serve(artifact_dir, port, open_browser=not no_open)


if __name__ == "__main__":
    cli()
