"""GEPA coding agent optimizer — evolves the DIAGNOSE prompt via full program evolution.

Uses GEPA's DspyFullProgramAdapter pattern to evolve the instruction_prompt
for the diagnostic stage. GEPA's reflection LM proposes structural improvements
to the prompt based on metric feedback.

This is the coding agent for the OPTIMIZE step — GEPA writes mutated prompts
that improve diagnostic quality based on score + feedback from the LLM judge.
"""

import json
import logging
import os
import re
import time
from typing import Any, Callable, Mapping, Sequence

import dspy
from gepa import EvaluationBatch

from llm_compiler.parse import CompiledProgram, Dataset, OptimizationStage

log = logging.getLogger(__name__)


def _strip_markdown_fences(text: str) -> str:
    """Strip markdown code fences from LM output."""
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def _extract_json_from_error(error: Exception) -> str | None:
    """Try to extract JSON from a DSPy adapter parsing error."""
    err_str = str(error)
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', err_str, re.DOTALL)
    if m:
        candidate = m.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass
    # Try finding raw JSON object
    for start in range(len(err_str)):
        if err_str[start] == '{':
            depth = 0
            for end in range(start, len(err_str)):
                if err_str[end] == '{':
                    depth += 1
                elif err_str[end] == '}':
                    depth -= 1
                    if depth == 0:
                        candidate = err_str[start:end + 1]
                        try:
                            json.loads(candidate)
                            return candidate
                        except json.JSONDecodeError:
                            break
            break
    return None


def _strip_inputs_section(raw: str) -> str:
    """Remove the Inputs: section from a base prompt."""
    marker = "\nInputs:"
    idx = raw.find(marker)
    if idx >= 0:
        return raw[:idx].strip()
    return raw.strip()


def _load_seed_prompt(filename: str, base_prompts_dir: str) -> str:
    """Load a seed prompt file and strip the Inputs: section."""
    if base_prompts_dir:
        path = os.path.join(base_prompts_dir, filename)
        if os.path.exists(path):
            with open(path) as f:
                raw = f.read().strip()
            return _strip_inputs_section(raw)

    for d in [
        os.path.join(os.getcwd(), "base-prompts"),
        os.path.join(os.getcwd(), "test", "base-prompts"),
    ]:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            with open(path) as f:
                raw = f.read().strip()
            return _strip_inputs_section(raw)

    raise FileNotFoundError(f"Seed prompt not found: {filename}")


def _read_workspace_files(work_dir: str, max_file_size: int = 50_000) -> str:
    """Read workspace files and format as numbered-line context."""
    extensions = {'.txt', '.md', '.json', '.csv'}
    parts = []
    for entry in sorted(os.listdir(work_dir)):
        path = os.path.join(work_dir, entry)
        if not os.path.isfile(path):
            continue
        if entry.startswith('.') or entry.endswith('.pyc'):
            continue
        if not any(entry.endswith(ext) for ext in extensions):
            continue
        try:
            with open(path) as f:
                content = f.read(max_file_size)
        except (UnicodeDecodeError, PermissionError):
            continue
        lines = content.split('\n')
        numbered = '\n'.join(f'L{i+1}: {line}' for i, line in enumerate(lines))
        parts.append(f"=== {entry} ===\n{numbered}")
    return '\n\n'.join(parts)


class DiagnoseGEPAAdapter:
    """GEPA adapter that evolves instruction_prompt for the DIAGNOSE stage.

    Implements the GEPAAdapter protocol:
      - evaluate(batch, candidate, capture_traces) -> EvaluationBatch
      - make_reflective_dataset(candidate, eval_batch, components_to_update) -> dict

    Single-stage: DIAGNOSE only (FILTER is a separate optimization stage).
    """

    propose_new_texts = None  # Use GEPA's default reflection-based proposer

    def __init__(
        self,
        target_lm: dspy.BaseLM,
        workspace_content: str,
        signature: dspy.Signature,
        metric_fn: Callable,
        failure_score: float = 0.0,
    ):
        self.target_lm = target_lm
        self.workspace_content = workspace_content
        self.base_signature = signature
        self.metric_fn = metric_fn
        self.failure_score = failure_score
        self._iteration = 0

    def _build_predict(self, instruction_prompt: str) -> dspy.Predict:
        """Build a Predict module with evolved instructions + workspace."""
        full_instructions = (
            f"{instruction_prompt}\n\n"
            f"=== REFERENCE MATERIALS ===\n\n"
            f"{self.workspace_content}\n\n"
            f"=== END REFERENCE MATERIALS ===\n"
        )
        sig = self.base_signature.with_instructions(full_instructions)
        return dspy.Predict(sig)

    def evaluate(
        self,
        batch: list,
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        """Run DIAGNOSE on batch with candidate's instruction_prompt."""
        self._iteration += 1
        instruction_prompt = candidate.get("instruction_prompt", "")

        if not instruction_prompt:
            log.warning("GEPA candidate has empty instruction_prompt")
            return EvaluationBatch(
                outputs=[None] * len(batch),
                scores=[self.failure_score] * len(batch),
                trajectories=[{"error": "empty instruction_prompt"}] * len(batch) if capture_traces else None,
            )

        predict = self._build_predict(instruction_prompt)

        outputs = []
        scores = []
        trajectories = []

        for i, example in enumerate(batch):
            start = time.time()
            log.info(f"GEPA eval [{i+1}/{len(batch)}] iter={self._iteration}")

            traj = {"inputs": {}, "outputs": {}, "score": 0.0, "feedback": ""}

            try:
                input_args = {}
                for k in example.inputs():
                    input_args[k] = getattr(example, k, "")
                traj["inputs"] = {k: str(v)[:500] for k, v in input_args.items()}

                # Run DIAGNOSE
                diagnose_output = None
                try:
                    with dspy.context(lm=self.target_lm):
                        pred = predict(**input_args)
                    # Get the output field
                    for key in self.base_signature.output_fields:
                        diagnose_output = getattr(pred, key, None)
                        if diagnose_output is not None:
                            break
                except Exception as parse_err:
                    if "failed to parse" in str(parse_err).lower() or "output fields" in str(parse_err).lower():
                        raw = _extract_json_from_error(parse_err)
                        if raw:
                            diagnose_output = raw
                            log.info(f"  Recovered JSON from adapter error ({len(raw)} chars)")
                        else:
                            raise
                    else:
                        raise

                diagnose_output = diagnose_output or "(no output)"

                # Strip markdown fences if present
                if isinstance(diagnose_output, str) and diagnose_output.startswith("```"):
                    diagnose_output = _strip_markdown_fences(diagnose_output)

                traj["outputs"] = {list(self.base_signature.output_fields.keys())[0]: str(diagnose_output)[:500]}

                # Build prediction for scoring
                output_key = list(self.base_signature.output_fields.keys())[0]
                prediction = dspy.Prediction(**{output_key: diagnose_output})

                # Score
                score_result = self.metric_fn(example, prediction)
                if hasattr(score_result, "score"):
                    score = float(score_result.score)
                    feedback = str(getattr(score_result, "feedback", ""))
                elif isinstance(score_result, bool):
                    score = 1.0 if score_result else 0.0
                    feedback = ""
                else:
                    score = float(score_result)
                    feedback = ""

                traj["score"] = score
                traj["feedback"] = feedback

            except Exception as e:
                log.warning(f"Example {i} failed: {e}")
                score = self.failure_score
                feedback = f"Error: {e}"
                prediction = None
                traj["score"] = score
                traj["feedback"] = feedback
                traj["error"] = str(e)

            elapsed = time.time() - start
            traj["elapsed_s"] = round(elapsed, 1)

            outputs.append(prediction)
            scores.append(score)
            trajectories.append(traj)

            log.info(f"  score={score:.3f} ({elapsed:.1f}s)")

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Build reflective dataset for GEPA's instruction proposer."""
        instruction_prompt = candidate.get("instruction_prompt", "")

        if isinstance(eval_batch.trajectories, str):
            return {
                "instruction_prompt": [{
                    "Feedback": eval_batch.trajectories,
                    "Instruction Prompt": instruction_prompt,
                }]
            }

        records = []
        trajs = eval_batch.trajectories or []
        for traj in trajs:
            if not isinstance(traj, dict):
                continue
            record = {
                "Inputs": traj.get("inputs", {}),
                "Generated Outputs": traj.get("outputs", {}),
                "Instruction Prompt": instruction_prompt[:1000],
                "Score": traj.get("score", 0.0),
                "Feedback": traj.get("feedback", "No feedback"),
            }
            records.append(record)

        return {"instruction_prompt": records}


def optimize_gepa(
    stage: OptimizationStage,
    program: CompiledProgram,
    dataset: Dataset,
    target_lm: dspy.BaseLM,
    metric: Callable,
) -> tuple[dspy.Module, float]:
    """Run GEPA to evolve the instruction_prompt for a stage.

    Args:
        stage: The optimization stage config
        program: Full compiled program
        dataset: Training/eval dataset
        target_lm: Target LM
        metric: Metric function

    Returns:
        (optimized_module, eval_score)
    """
    import gepa
    from gepa import NoImprovementStopper

    dspy.configure(lm=target_lm)

    # Load seed prompt
    seed_prompt = _load_seed_prompt(stage.seed_prompt, program.base_prompts_dir)
    log.info(f"[{stage.name}] Loaded seed prompt: {len(seed_prompt)} chars")

    # Load workspace
    workspace_content = ""
    if program.sandbox:
        workspace_content = _read_workspace_files(program.sandbox.work_dir)
        log.info(f"[{stage.name}] Workspace context: {len(workspace_content):,} chars")

    # Build signature (no instructions — GEPA provides them)
    signature = dspy.Signature(stage.signature).with_instructions("")

    # Config
    max_metric_calls = stage.config.get("max_metric_calls", 100)
    reflection_model = stage.config.get(
        "reflection_model", "anthropic/claude-sonnet-4-20250514"
    )
    early_stop_patience = stage.config.get("early_stop_patience", 5)

    log.info(f"[{stage.name}] GEPA: max_metric_calls={max_metric_calls}, "
             f"reflection={reflection_model}, patience={early_stop_patience}")

    # Create adapter
    adapter = DiagnoseGEPAAdapter(
        target_lm=target_lm,
        workspace_content=workspace_content,
        signature=signature,
        metric_fn=metric,
    )

    # Set up run directory
    gepa_dir = os.path.join("gepa_runs")
    os.makedirs(gepa_dir, exist_ok=True)
    run_dir = os.path.join(gepa_dir, f"run_{stage.name}_{len(os.listdir(gepa_dir)) + 1}")
    os.makedirs(run_dir, exist_ok=True)

    log.info(f"[{stage.name}] GEPA run dir: {run_dir}")
    log.info(f"[{stage.name}] Starting GEPA evolution...")

    no_improvement_stopper = NoImprovementStopper(early_stop_patience)

    try:
        result = gepa.optimize(
            seed_candidate={"instruction_prompt": seed_prompt},
            trainset=dataset.train,
            valset=dataset.eval,
            adapter=adapter,
            reflection_lm=reflection_model,
            max_metric_calls=max_metric_calls,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            run_dir=run_dir,
            display_progress_bar=True,
            cache_evaluation=True,
            reflection_minibatch_size=min(3, len(dataset.train)),
            stop_callbacks=no_improvement_stopper,
        )

        best_candidate = result.best_candidate
        best_instruction = best_candidate.get("instruction_prompt", "")
        best_score = result.val_aggregate_scores[result.best_idx] if result.val_aggregate_scores else 0.0
        total_candidates = len(result.candidates)

        log.info(f"[{stage.name}] GEPA evolution complete")
        log.info(f"  Best score: {best_score:.3f}")
        log.info(f"  Total candidates: {total_candidates}")
        log.info(f"  Best instruction: {len(best_instruction)} chars")

        # Post-optimization: analyze workspace grounding of candidates
        work_dir = program.sandbox.work_dir if program.sandbox else None
        if work_dir and result.candidates and result.val_aggregate_scores:
            from llm_compiler.workspace_search import analyze_candidates
            analysis = analyze_candidates(
                result.candidates, work_dir, result.val_aggregate_scores,
            )
            log.info(
                f"  Candidate grounding: high-score={analysis.high_score_grounding:.2f} "
                f"({analysis.high_score_candidates} candidates), "
                f"low-score={analysis.low_score_grounding:.2f} "
                f"({analysis.low_score_candidates} candidates)"
            )
            if analysis.warning:
                log.warning(f"  {analysis.warning}")

        # Save best prompt
        with open(os.path.join(run_dir, "best_instruction_prompt.txt"), "w") as f:
            f.write(best_instruction)

        # Build final optimized module
        optimized = _build_optimized_module(
            best_instruction, workspace_content, signature
        )

        # Attach GEPA metadata for LINK phase
        optimized._gepa_best_instruction = best_instruction
        optimized._gepa_run_dir = run_dir
        optimized._gepa_total_candidates = total_candidates
        optimized._gepa_result = result

        return optimized, best_score

    except Exception as e:
        log.error(f"[{stage.name}] GEPA optimization failed: {e}", exc_info=True)
        # Return unoptimized module
        fallback = _build_optimized_module(seed_prompt, workspace_content, signature)
        return fallback, 0.0


def _build_optimized_module(
    instruction_prompt: str,
    workspace_content: str,
    base_signature: dspy.Signature,
) -> dspy.Module:
    """Build the final optimized module with GEPA's best instruction_prompt."""
    output_fields = list(base_signature.output_fields.keys())

    class OptimizedDiagnoseModule(dspy.Module):
        def __init__(self):
            super().__init__()
            full_instructions = (
                f"{instruction_prompt}\n\n"
                f"=== REFERENCE MATERIALS ===\n\n"
                f"{workspace_content}\n\n"
                f"=== END REFERENCE MATERIALS ===\n"
            )
            sig = base_signature.with_instructions(full_instructions)
            self.predict = dspy.Predict(sig)
            self.signature = base_signature.with_instructions(instruction_prompt)

        def forward(self, **kwargs):
            try:
                pred = self.predict(**kwargs)
            except Exception as e:
                err_str = str(e)
                if "failed to parse" in err_str.lower() or "output fields" in err_str.lower():
                    raw = _extract_json_from_error(e)
                    if raw:
                        return dspy.Prediction(**{output_fields[0]: raw})
                output = {k: "(failed)" for k in output_fields}
                return dspy.Prediction(**output)

            output = {}
            for key in output_fields:
                val = getattr(pred, key, None)
                if isinstance(val, str) and val.startswith("```"):
                    val = _strip_markdown_fences(val)
                output[key] = val if val is not None else "(no output)"
            return dspy.Prediction(**output)

    return OptimizedDiagnoseModule()
