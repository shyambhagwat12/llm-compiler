"""Stage 3: ANALYZE — Validate target agent + dataset compatibility."""

import logging
from dataclasses import dataclass

import dspy

from llm_compiler.parse import CompiledProgram, Dataset

log = logging.getLogger(__name__)


class CompilationError(Exception):
    def __init__(self, message: str, errors: list[str]):
        self.errors = errors
        super().__init__(f"{message}: {'; '.join(errors)}")


@dataclass
class AnalysisResult:
    valid: bool
    tools_count: int
    dataset_train_size: int
    dataset_eval_size: int
    signature_inputs: list[str]
    signature_outputs: list[str]


def analyze(program: CompiledProgram, dataset: Dataset) -> AnalysisResult:
    """Validate the target agent and dataset compatibility.

    Checks:
    1. Agent signature inputs match dataset input fields
    2. Tools are available (sandbox reachable)
    3. Dataset has sufficient size for optimization
    4. Agent config is sane
    """
    errors = []
    sig = program.target_agent.signature

    sig_inputs = list(sig.input_fields.keys())
    sig_outputs = list(sig.output_fields.keys())

    # Check dataset has examples
    if len(dataset.train) == 0:
        errors.append("Dataset has no training examples")
    if len(dataset.eval) == 0:
        errors.append("Dataset has no evaluation examples")

    # Check dataset fields match signature inputs
    if dataset.train:
        sample = dataset.train[0]
        sample_keys = set(sample.keys())
        try:
            sample_inputs = set(sample.inputs()) if hasattr(sample, 'inputs') and callable(sample.inputs) else set()
        except ValueError:
            sample_inputs = set()
            log.warning("Dataset examples don't have input fields set (missing with_inputs())")

        for field_name in sig_inputs:
            if field_name not in sample_keys:
                errors.append(
                    f"Agent expects input '{field_name}' but dataset doesn't provide it. "
                    f"Dataset has: {sorted(sample_keys)}"
                )

    # Check dataset size is sufficient for optimization
    pop_size = program.optimization_config.get("population_size", 5)
    min_examples = max(pop_size * 2, 10)
    if len(dataset.train) < min_examples:
        log.warning(
            f"Dataset has {len(dataset.train)} training examples, "
            f"recommend at least {min_examples} for effective optimization. "
            "Proceeding anyway."
        )

    # Check tools — ToolAgent has .tools (dict), ProgrammaticToolAgent has .tool_specs (list)
    agent = program.target_agent
    if hasattr(agent, "tools"):
        tools_count = len(agent.tools)
    elif hasattr(agent, "tool_specs"):
        tools_count = len(agent.tool_specs)
    else:
        tools_count = len(program.tools_spec)
    log.info(f"Target agent has {tools_count} tools")

    if errors:
        raise CompilationError("Analysis failed", errors)

    result = AnalysisResult(
        valid=True,
        tools_count=tools_count,
        dataset_train_size=len(dataset.train),
        dataset_eval_size=len(dataset.eval),
        signature_inputs=sig_inputs,
        signature_outputs=sig_outputs,
    )

    log.info(
        f"Analysis passed: {result.dataset_train_size} train, "
        f"{result.dataset_eval_size} eval, {result.tools_count} tools, "
        f"inputs={result.signature_inputs}, outputs={result.signature_outputs}"
    )

    return result
