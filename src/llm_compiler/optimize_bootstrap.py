"""DSPy BootstrapFewShot optimizer — reusable for classify and filter stages.

Loads a seed prompt, strips the Inputs: section, builds a dspy.Module
wrapping dspy.Predict, and compiles with BootstrapFewShot.

Used for stages where the prompt structure is stable and we just need
good few-shot demonstrations (classify, filter). For stages that need
structural evolution (diagnose), use optimize_gepa_program.py instead.
"""

import json
import logging
import os
import re
from typing import Callable

import dspy

from llm_compiler.parse import CompiledProgram, Dataset, OptimizationStage

log = logging.getLogger(__name__)


def _strip_markdown_fences(text: str) -> str:
    """Strip markdown code fences from LM output."""
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def _load_seed_prompt(filename: str, base_prompts_dir: str) -> str:
    """Load a seed prompt file and strip the Inputs: section."""
    # Try base_prompts_dir first
    if base_prompts_dir:
        path = os.path.join(base_prompts_dir, filename)
        if os.path.exists(path):
            with open(path) as f:
                raw = f.read().strip()
            return _strip_inputs_section(raw)

    # Fallback: look relative to cwd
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


def _strip_inputs_section(raw: str) -> str:
    """Remove the Inputs: section from a base prompt (it has placeholders we don't need)."""
    marker = "\nInputs:"
    idx = raw.find(marker)
    if idx >= 0:
        return raw[:idx].strip()
    return raw.strip()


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


class SeedPromptModule(dspy.Module):
    """A dspy.Module wrapping Predict with a seed prompt + workspace context.

    Compatible with BootstrapFewShot — forward() returns dspy.Prediction.
    """

    def __init__(self, signature: dspy.Signature, seed_prompt: str, workspace_content: str = ""):
        super().__init__()

        # Build full instructions: seed prompt + workspace
        instructions = seed_prompt
        if workspace_content:
            instructions += (
                "\n\n=== REFERENCE MATERIALS ===\n\n"
                f"{workspace_content}\n\n"
                "=== END REFERENCE MATERIALS ===\n"
            )

        sig = signature.with_instructions(instructions)
        self.predict = dspy.Predict(sig)
        self.signature = sig
        self._output_fields = list(signature.output_fields.keys())

    def forward(self, **kwargs):
        try:
            pred = self.predict(**kwargs)
        except Exception as e:
            # Try to recover JSON from markdown-fenced error
            err_str = str(e)
            if "failed to parse" in err_str.lower() or "output fields" in err_str.lower():
                m = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', err_str, re.DOTALL)
                if m:
                    raw_json = m.group(1).strip()
                    try:
                        json.loads(raw_json)  # validate
                        output = {self._output_fields[0]: raw_json}
                        return dspy.Prediction(**output)
                    except (json.JSONDecodeError, IndexError):
                        pass
            # Can't recover
            output = {k: "(failed)" for k in self._output_fields}
            return dspy.Prediction(**output)

        output = {}
        for key in self._output_fields:
            val = getattr(pred, key, None)
            if val is not None:
                # Strip markdown fences if present
                if isinstance(val, str) and val.startswith("```"):
                    val = _strip_markdown_fences(val)
            output[key] = val if val is not None else "(no output)"
        return dspy.Prediction(**output)


def optimize_bootstrap(
    stage: OptimizationStage,
    program: CompiledProgram,
    dataset: Dataset,
    target_lm: dspy.BaseLM,
    metric: Callable,
) -> tuple[dspy.Module, float]:
    """Run BootstrapFewShot optimization for a single stage.

    Args:
        stage: The optimization stage config
        program: Full compiled program (for workspace access)
        dataset: Training/eval dataset
        target_lm: Target LM
        metric: Metric function for scoring

    Returns:
        (optimized_module, eval_score)
    """
    dspy.configure(lm=target_lm)

    # Load seed prompt
    seed_prompt = _load_seed_prompt(
        stage.seed_prompt,
        program.base_prompts_dir,
    )
    log.info(f"[{stage.name}] Loaded seed prompt: {len(seed_prompt)} chars")

    # Load workspace content
    workspace_content = ""
    if program.sandbox:
        workspace_content = _read_workspace_files(program.sandbox.work_dir)
        log.info(f"[{stage.name}] Workspace context: {len(workspace_content):,} chars")

    # Build signature
    signature = dspy.Signature(stage.signature)

    # Build the seed module
    module = SeedPromptModule(signature, seed_prompt, workspace_content)

    # Configure BootstrapFewShot
    max_bootstrapped = stage.config.get("max_bootstrapped_demos", 4)
    max_labeled = stage.config.get("max_labeled_demos", 8)

    log.info(
        f"[{stage.name}] BootstrapFewShot: "
        f"max_bootstrapped={max_bootstrapped}, max_labeled={max_labeled}, "
        f"train={len(dataset.train)}, eval={len(dataset.eval)}"
    )

    try:
        optimizer = dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=max_bootstrapped,
            max_labeled_demos=max_labeled,
        )

        optimized = optimizer.compile(
            module,
            trainset=dataset.train,
        )

        # Evaluate on eval set
        eval_scores = []
        for ex in dataset.eval:
            try:
                pred = optimized(**dict(ex.inputs()))
                score_result = metric(ex, pred)
                if hasattr(score_result, "score"):
                    eval_scores.append(float(score_result.score))
                elif isinstance(score_result, bool):
                    eval_scores.append(1.0 if score_result else 0.0)
                else:
                    eval_scores.append(float(score_result))
            except Exception as e:
                log.warning(f"[{stage.name}] Eval example failed: {e}")
                eval_scores.append(0.0)

        eval_score = sum(eval_scores) / len(eval_scores) if eval_scores else 0.0
        log.info(f"[{stage.name}] BootstrapFewShot eval score: {eval_score:.3f}")

        return optimized, eval_score

    except Exception as e:
        log.error(f"[{stage.name}] BootstrapFewShot failed: {e}", exc_info=True)
        return module, 0.0
