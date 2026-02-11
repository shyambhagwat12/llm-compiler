"""Stage 1: PARSE — Read task.yaml, build target ToolAgent.

The parser reads a task definition and constructs:
1. A ToolAgent from the description + signature + tools
2. Dataset config (path to existing data or synthesis config)
3. Metric function
4. Optimization and target configs
"""

import logging
import os
import shutil

import yaml
import dspy
from dataclasses import dataclass, field
from typing import Any, Callable

from llm_compiler.agent_tools import build_agent_tools
from llm_compiler.diagnostic_agent import DiagnosticPipeline
from llm_compiler.direct_agent import DirectCallAgent
from llm_compiler.metric import build_metric
from llm_compiler.pipeline_agent import PipelineAgent
from llm_compiler.programmatic_agent import ProgrammaticToolAgent
from llm_compiler.sandbox import SandboxExecutor
from llm_compiler.persistence import read_jsonl
from llm_compiler.tool_agent import ToolAgent

log = logging.getLogger(__name__)


@dataclass
class Dataset:
    """Evaluation dataset with train/eval split."""
    train: list[dspy.Example] = field(default_factory=list)
    eval: list[dspy.Example] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    metric: Callable | None = None


@dataclass
class OptimizationStage:
    """A single optimization stage (e.g., classify, diagnose, filter)."""
    name: str
    seed_prompt: str  # filename in base-prompts/
    optimizer: str  # "bootstrap_fewshot" or "gepa_coding_agent"
    signature: str  # DSPy signature string
    metric_config: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)  # optimizer-specific config


@dataclass
class CompiledProgram:
    """The output of the PARSE stage — everything needed for compilation."""
    name: str
    description: str
    target_agent: dspy.Module
    tools_spec: list[dict]
    dataset: Dataset | None
    synthesis_config: dict
    metric: Callable
    metric_config: dict
    optimization_config: dict
    target_config: dict
    sandbox: SandboxExecutor | None = None
    stages: list[OptimizationStage] = field(default_factory=list)
    base_prompts_dir: str = ""


def parse_task(path: str, sandbox: SandboxExecutor) -> CompiledProgram:
    """Parse task YAML and build a target ToolAgent from it.

    Args:
        path: Path to task.yaml file
        sandbox: SandboxExecutor for wiring sandbox-backed tools

    Returns:
        CompiledProgram with target agent and all configs
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    _validate_task_schema(raw)

    # Build the metric function
    metric_config = raw["metric"]
    metric = build_metric(metric_config, sandbox=sandbox)

    # Load dataset if path provided, otherwise leave for SYNTHESIZE
    dataset_spec = raw.get("dataset", {})
    dataset = None
    if "path" in dataset_spec:
        dataset = _load_dataset(dataset_spec["path"], metric)
    synthesis_config = dataset_spec.get("synthesis", {})

    # Hydrate workspace files into work_dir if specified
    workspace_dir = raw.get("workspace")
    if workspace_dir:
        _hydrate_workspace(workspace_dir, path, sandbox.work_dir)

    # Build tools from spec → wired to sandbox
    tool_specs = raw.get("tools", [])
    sandbox.set_phase("optimize_tools")
    tools = build_agent_tools(tool_specs, sandbox)

    # Build the target agent
    agent_config = raw.get("agent", {})
    agent_mode = agent_config.get("mode", "reactive")
    max_iters = agent_config.get("max_iterations", 5)

    # Create signature with instructions from description
    signature = dspy.Signature(raw["signature"])
    description = raw.get("description", "")
    if description:
        signature = signature.with_instructions(description)

    if agent_mode == "pipeline":
        log.info(f"Agent mode: pipeline (3-step: CLASSIFY→DIAGNOSE→MAP)")
        target_agent = PipelineAgent(signature=signature)
    elif agent_mode == "diagnostic":
        # Extract model name for creating per-step LMs
        target_model = raw.get("target", {}).get("model", "")
        if "/" in target_model:
            model_name = target_model.split("/", 1)[1]
        else:
            model_name = target_model
        if not model_name:
            raise ValueError("diagnostic mode requires target.model to be set (e.g., gemini/gemini-3-flash-preview)")
        log.info(f"Agent mode: diagnostic (4-step pipeline: TRIAGE→HYPOTHESIZE→VERIFY→SYNTHESIZE)")
        target_agent = DiagnosticPipeline(
            signature=signature,
            sandbox=sandbox,
            model_name=model_name,
        )
    elif agent_mode == "direct":
        log.info(f"Agent mode: direct (single LLM call, workspace embedded in prompt)")
        target_agent = DirectCallAgent(
            signature=signature,
            sandbox=sandbox,
        )
    elif agent_mode == "programmatic":
        log.info(f"Agent mode: programmatic (single-call code generation)")
        target_agent = ProgrammaticToolAgent(
            signature=signature,
            tool_specs=tool_specs,
            sandbox=sandbox,
        )
    else:
        log.info(f"Agent mode: reactive (iterative tool loop, max_iters={max_iters})")
        target_agent = ToolAgent(
            signature=signature,
            tools=tools,
            max_iters=max_iters,
        )

    # Parse multi-stage optimization config
    opt_config = raw.get("optimization", {})
    stages = []
    base_prompts_dir = raw.get("base_prompts_dir", "")
    for stage_raw in opt_config.get("stages", []):
        stages.append(OptimizationStage(
            name=stage_raw["name"],
            seed_prompt=stage_raw["seed_prompt"],
            optimizer=stage_raw["optimizer"],
            signature=stage_raw["signature"],
            metric_config=stage_raw.get("metric", {}),
            config=stage_raw.get("config", {}),
        ))

    return CompiledProgram(
        name=raw["name"],
        description=description,
        target_agent=target_agent,
        tools_spec=tool_specs,
        dataset=dataset,
        synthesis_config=synthesis_config,
        metric=metric,
        metric_config=metric_config,
        optimization_config=opt_config,
        target_config=raw.get("target", {}),
        sandbox=sandbox,
        stages=stages,
        base_prompts_dir=base_prompts_dir,
    )


def _validate_task_schema(raw: dict) -> None:
    """Validate required fields in the task YAML."""
    required = ["name", "signature", "metric"]
    missing = [f for f in required if f not in raw]
    if missing:
        raise ValueError(f"Task file missing required fields: {missing}")

    # Validate metric has type
    if "type" not in raw["metric"]:
        raise ValueError("metric must have a 'type' field")

    # Validate signature is parseable
    sig_str = raw["signature"]
    if "->" not in sig_str:
        raise ValueError(f"Invalid signature (must contain '->'): {sig_str}")

    # Validate tools if present
    for i, tool in enumerate(raw.get("tools", [])):
        if "name" not in tool:
            raise ValueError(f"Tool {i} missing 'name'")
        if "type" not in tool:
            raise ValueError(f"Tool '{tool['name']}' missing 'type'")


def _hydrate_workspace(workspace_dir: str, task_file_path: str, work_dir: str) -> None:
    """Copy workspace files into the sandbox work directory.

    workspace_dir is resolved relative to the task file's parent directory.
    """
    task_parent = os.path.dirname(os.path.abspath(task_file_path))
    src = os.path.normpath(os.path.join(task_parent, workspace_dir))
    if not os.path.isdir(src):
        log.warning(f"Workspace directory not found: {src}")
        return
    dst = os.path.abspath(work_dir)
    count = 0
    for item in os.listdir(src):
        s = os.path.join(src, item)
        d = os.path.join(dst, item)
        if os.path.isfile(s):
            shutil.copy2(s, d)
            count += 1
        elif os.path.isdir(s):
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(s, d)
            count += 1
    log.info(f"Hydrated workspace: copied {count} items from {src}")


def _load_dataset(path: str, metric: Callable) -> Dataset:
    """Load a user-provided JSONL dataset."""
    records = read_jsonl(path)
    examples = []
    for record in records:
        input_data = record.get("input", record)
        expected = record.get("expected_output", {})
        # Merge input and expected into one Example
        merged = {**input_data, **expected}
        ex = dspy.Example(**merged)
        # Set input keys
        input_keys = list(input_data.keys()) if isinstance(input_data, dict) else []
        if input_keys:
            ex = ex.with_inputs(*input_keys)
        examples.append(ex)

    # Split 80/20
    split_idx = int(len(examples) * 0.8)
    return Dataset(
        train=examples[:split_idx],
        eval=examples[split_idx:],
        metadata={"source": "user_provided", "path": path, "total": len(examples)},
        metric=metric,
    )
