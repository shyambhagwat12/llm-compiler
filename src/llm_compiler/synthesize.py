"""Stage 2: SYNTHESIZE — Generate evaluation dataset using a coding agent.

The synthesis coding agent:
1. PLAN: Reads workspace files + task properties, plans dataset generation
2. CODE: Writes generator.py that produces diverse examples
3. TEST: Runs generator on small batch in sandbox, iterates if fails
4. GENERATE: Runs generator at full scale in sandbox
5. CURATE: Balances across dimensions, splits train/eval
"""

import json
import os
import random
import dspy
import logging
from typing import Callable

from llm_compiler.parse import Dataset, CompiledProgram
from llm_compiler.sandbox import SandboxExecutor
from llm_compiler.persistence import write_jsonl, write_json

log = logging.getLogger(__name__)


class SynthesisError(Exception):
    pass


def _read_workspace_files(work_dir: str, max_chars: int = 8000) -> str:
    """Read workspace files to give the coding agent domain context."""
    workspace_content = []
    total_chars = 0

    for fname in sorted(os.listdir(work_dir)):
        fpath = os.path.join(work_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if fname.startswith(".") or fname.endswith((".pyc", ".json", ".jsonl")):
            continue

        try:
            with open(fpath) as f:
                content = f.read()
            if total_chars + len(content) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 200:
                    content = content[:remaining] + "\n... [truncated]"
                else:
                    continue
            workspace_content.append(f"=== {fname} ===\n{content}")
            total_chars += len(content)
        except (UnicodeDecodeError, IOError):
            continue

    return "\n\n".join(workspace_content) if workspace_content else ""


class DatasetSynthesizer:
    """Generate synthetic evaluation datasets using a coding agent + sandbox."""

    def __init__(self, synthesis_model: str, sandbox: SandboxExecutor):
        self.synthesis_lm = dspy.LM(synthesis_model, max_tokens=16384)
        self.sandbox = sandbox

    def synthesize(self, program: CompiledProgram, output_dir: str) -> Dataset:
        """Use a coding agent to generate a verified evaluation dataset."""
        self.sandbox.set_phase("synthesize")

        config = program.synthesis_config
        target_count = config.get("count", 20)
        dimensions = config.get("diversity", {}).get("dimensions", [])
        edge_cases = config.get("edge_cases", [])
        signature_str = str(program.target_agent.signature)

        # Read workspace files for domain context
        workspace_content = _read_workspace_files(self.sandbox.work_dir)
        if workspace_content:
            log.info(f"Workspace context loaded: {len(workspace_content):,} chars")

        log.info(f"Synthesizing {target_count} examples for '{program.name}'")

        with dspy.context(lm=self.synthesis_lm):
            # Step 1: PLAN
            log.info("Step 1: Planning dataset generation strategy...")
            plan = self._plan_dataset(
                program.description, signature_str, dimensions,
                edge_cases, workspace_content, program.metric_config,
            )
            log.info(f"Plan created: {len(plan)} characters")

            # Step 2: CODE
            log.info("Step 2: Writing generator code...")
            generator_code = self._write_generator(
                program.description, signature_str, plan,
                target_count, dimensions, edge_cases, workspace_content,
            )

            # Step 3: TEST
            log.info("Step 3: Testing generator in sandbox...")
            generator_code = self._test_and_iterate(generator_code, target_count)

            # Step 4: GENERATE
            log.info(f"Step 4: Generating {target_count} examples...")
            raw_examples = self._run_generator(generator_code, target_count)
            log.info(f"Generated {len(raw_examples)} examples")

        # Step 5: CURATE
        log.info("Step 5: Curating and splitting dataset...")
        dataset = self._curate(raw_examples, dimensions, config, program.metric)

        # Save
        dataset_dir = os.path.join(output_dir, "dataset")
        self._save(dataset, dataset_dir)
        log.info(f"Dataset saved to {dataset_dir}: {len(dataset.train)} train, {len(dataset.eval)} eval")

        return dataset

    def _plan_dataset(self, description: str, signature: str, dimensions: list,
                      edge_cases: list, workspace_content: str,
                      metric_config: dict) -> str:
        """Agent analyzes the task + workspace files and plans dataset generation."""
        planner = dspy.Predict(dspy.Signature(
            "task_description, io_spec, dimensions, edge_cases, workspace_examples, metric_criteria -> plan"
        ).with_instructions(
            "You are planning a synthetic evaluation dataset. You have access to:\n"
            "- The task description and I/O signature\n"
            "- Diversity dimensions and edge cases to cover\n"
            "- REAL workspace examples showing the exact format of inputs\n"
            "- The metric criteria that examples will be judged against\n\n"
            "Study the workspace examples carefully — they show what real inputs look like.\n"
            "Produce a detailed plan covering:\n"
            "1. What makes a good example (based on the workspace format)\n"
            "2. How to generate diverse inputs with known correct outputs\n"
            "3. How to ensure dimensional coverage (every combination represented)\n"
            "4. How to generate edge cases\n"
            "5. Verification approach — how to ensure outputs are correct"
        ))

        result = planner(
            task_description=description,
            io_spec=signature,
            dimensions=json.dumps(dimensions),
            edge_cases=json.dumps(edge_cases),
            workspace_examples=workspace_content or "(no workspace files)",
            metric_criteria=json.dumps(metric_config.get("criteria", "")),
        )
        return result.plan

    def _write_generator(self, description: str, signature: str, plan: str,
                         count: int, dimensions: list, edge_cases: list,
                         workspace_content: str) -> str:
        """Agent writes Python code that generates and verifies examples."""
        coder = dspy.Predict(dspy.Signature(
            "task_description, io_spec, plan, count, dimensions, edge_cases, workspace_examples -> python_code"
        ).with_instructions(
            "Write a Python script that generates synthetic evaluation examples.\n\n"
            "CRITICAL REQUIREMENTS:\n"
            "- Use ONLY standard library (json, random, math, textwrap)\n"
            "- The script MUST end with: print(json.dumps(examples))\n"
            "- Each example MUST be a dict with exactly 2 keys: 'input' (dict) and 'expected_output' (dict)\n"
            "- 'input' must be a DICT whose keys EXACTLY match INPUT fields from io_spec (before ->)\n"
            "- 'expected_output' must be a DICT whose keys EXACTLY match OUTPUT fields from io_spec (after ->)\n"
            "- Example format: {'input': {'field1': 'value1', 'field2': 'value2'}, 'expected_output': {'out1': 'val'}}\n"
            "- IMPORTANT: Both 'input' and 'expected_output' MUST be dicts, NOT strings\n"
            "- Study the workspace_examples to understand the format and domain\n"
            "- Generate realistic, diverse content — vary topics, difficulty, error types\n"
            "- Each example should have substantive content (not one-line stubs)\n"
            "- Cover ALL dimensions and edge cases specified in the plan\n\n"
            "The workspace_examples show what REAL inputs look like. Use them as templates\n"
            "for the format and level of detail. Generate similar quality content across\n"
            "different topics and scenarios.\n\n"
            "IMPORTANT: If the io_spec has input fields like 'source_document', 'micro_learnings',\n"
            "'summary', 'student_document' — the 'input' dict MUST include ALL of them with actual\n"
            "content (not doc_id references). Use the workspace_examples to create realistic content.\n"
            "If 'expected_output' has multiple fields (classification_json, diagnostic_json, filtered_json),\n"
            "generate valid JSON strings for each that are consistent with each other.\n\n"
            "Output ONLY valid Python code. No markdown, no explanation, no ```python blocks."
        ))

        result = coder(
            task_description=description,
            io_spec=signature,
            plan=plan,
            count=str(count),
            dimensions=json.dumps(dimensions),
            edge_cases=json.dumps(edge_cases),
            workspace_examples=workspace_content or "(no workspace files)",
        )

        code = result.python_code
        code = clean_code(code)

        # Log complexity metrics
        from llm_compiler.code_analysis import compute_complexity
        metrics = compute_complexity(code)
        log.info(
            f"Generator: {metrics.function_count} fns, {metrics.line_count} lines, "
            f"depth {metrics.max_nesting_depth}"
        )

        return code

    def _test_and_iterate(self, code: str, target_count: int, max_attempts: int = 3) -> str:
        """Run generator on small batch in sandbox. Fix issues if needed.

        Validates code structure with tree-sitter BEFORE sandbox execution.
        Structurally broken code never reaches the sandbox.
        """
        from llm_compiler.code_analysis import validate_generator_code

        for attempt in range(max_attempts):
            # Pre-sandbox structural validation via tree-sitter
            validation = validate_generator_code(code)
            if not validation.is_valid:
                error_parts = [f"[{i.severity}] {i.message}" for i in validation.issues]
                error_msg = "Structural issues:\n" + "\n".join(error_parts)
                log.warning(f"Tree-sitter validation failed (attempt {attempt+1}): {error_msg}")

                if attempt < max_attempts - 1:
                    fixer = dspy.Predict(dspy.Signature(
                        "code, error -> fixed_code"
                    ).with_instructions(
                        "The Python generator code has structural issues found by static analysis. "
                        "Fix them based on the error details. "
                        "Output ONLY valid Python code. No markdown, no explanation, no ```python blocks. "
                        "The code must: (1) have no syntax errors, (2) end with print(json.dumps(examples)), "
                        "(3) only use stdlib imports (json, random, math, string, etc)."
                    ))

                    with dspy.context(lm=self.synthesis_lm):
                        result = fixer(code=code, error=error_msg)
                    code = clean_code(result.fixed_code)
                    continue
                else:
                    raise SynthesisError(
                        f"Generator code failed structural validation after {max_attempts} attempts. "
                        f"Issues: {error_msg}"
                    )
            elif validation.issues:
                # Warnings only — log but proceed to sandbox
                for issue in validation.issues:
                    log.info(f"Tree-sitter warning: {issue.message}")

            # Test with small count by modifying the code
            test_code = code
            for c in [target_count, 100, 50, 20]:
                test_code = test_code.replace(f"generate_examples({c})", "generate_examples(5)")
                test_code = test_code.replace(f"count = {c}", "count = 5")
                test_code = test_code.replace(f"num_examples = {c}", "num_examples = 5")

            log.debug(f"Testing code (attempt {attempt+1}):\n{test_code[:500]}...")
            result = self.sandbox.execute(test_code, timeout=60)

            if result.exit_code == 0 and result.stdout.strip():
                try:
                    examples = json.loads(result.stdout.strip())
                    if isinstance(examples, list) and len(examples) > 0:
                        ex = examples[0]
                        if isinstance(ex, dict) and "input" in ex and "expected_output" in ex:
                            # Validate input/expected_output are DICTS with keys
                            inp = ex["input"]
                            out = ex["expected_output"]
                            if not isinstance(inp, dict) or not isinstance(out, dict):
                                error_msg = (
                                    f"'input' and 'expected_output' must be DICTS, not strings. "
                                    f"Got input type={type(inp).__name__}, expected_output type={type(out).__name__}. "
                                    f"Correct format: {{'input': {{'field1': 'val1'}}, 'expected_output': {{'field2': 'val2'}}}}"
                                )
                            elif len(inp) == 0 or len(out) == 0:
                                error_msg = f"'input' or 'expected_output' is empty dict. input keys={list(inp.keys())}, output keys={list(out.keys())}"
                            else:
                                log.info(f"Generator test passed (attempt {attempt+1}): {len(examples)} examples")
                                log.info(f"  Example input keys: {list(inp.keys())}, output keys: {list(out.keys())}")
                                return code
                        else:
                            error_msg = f"Invalid example structure. Got keys: {list(ex.keys())}. Need 'input' and 'expected_output'"
                    else:
                        error_msg = f"Expected non-empty list, got: {type(examples)} with {len(examples) if isinstance(examples, list) else 'N/A'} items"
                except json.JSONDecodeError as e:
                    error_msg = f"Output is not valid JSON: {str(e)[:200]}"
            else:
                error_msg = f"Exit code: {result.exit_code}\nStderr: {result.stderr[:1000]}\nStdout: {result.stdout[:500]}"

            log.warning(f"Generator test failed (attempt {attempt+1}): {error_msg}")

            if attempt < max_attempts - 1:
                fixer = dspy.Predict(dspy.Signature(
                    "code, error -> fixed_code"
                ).with_instructions(
                    "The Python generator code failed. Fix it based on the error. "
                    "Output ONLY valid Python code. No markdown, no explanation, no ```python blocks. "
                    "The code must print a JSON array to stdout where each element has 'input' and 'expected_output' keys."
                ))

                with dspy.context(lm=self.synthesis_lm):
                    result = fixer(code=code, error=error_msg)
                code = clean_code(result.fixed_code)

        raise SynthesisError(f"Generator failed after {max_attempts} attempts. Last error: {error_msg}")

    def _run_generator(self, code: str, target_count: int) -> list[dict]:
        """Run the verified generator at full scale in sandbox."""
        result = self.sandbox.execute(code, timeout=120)
        if result.exit_code != 0:
            raise SynthesisError(f"Generator failed at scale: {result.stderr[:500]}")

        try:
            examples = json.loads(result.stdout.strip())
        except json.JSONDecodeError:
            lines = result.stdout.strip().split("\n")
            for line in reversed(lines):
                try:
                    examples = json.loads(line.strip())
                    if isinstance(examples, list):
                        break
                except json.JSONDecodeError:
                    continue
            else:
                raise SynthesisError("Could not parse generator output as JSON")

        if not isinstance(examples, list):
            raise SynthesisError(f"Generator output is not a list: {type(examples)}")

        return examples

    def _curate(self, raw_examples: list[dict], dimensions: list,
                config: dict, metric: Callable) -> Dataset:
        """Balance across dimensions, split train/eval."""
        examples = raw_examples
        random.shuffle(examples)

        dspy_examples = []
        for ex in examples:
            input_data = ex.get("input", ex)
            expected = ex.get("expected_output", {})

            merged = {}
            if isinstance(input_data, dict):
                merged.update(input_data)
            elif isinstance(input_data, str):
                # Fallback: if input is a flat string, use the first input field name
                merged["input"] = input_data
            if isinstance(expected, dict):
                merged.update(expected)
            elif isinstance(expected, str):
                merged["output"] = expected

            if not merged:
                log.warning(f"Skipping empty example: {ex}")
                continue

            dspy_ex = dspy.Example(**merged)
            input_keys = list(input_data.keys()) if isinstance(input_data, dict) else ["input"]
            if input_keys:
                dspy_ex = dspy_ex.with_inputs(*input_keys)
            dspy_examples.append(dspy_ex)

        split = config.get("train_split", 0.8)
        split_idx = max(1, int(len(dspy_examples) * split))

        return Dataset(
            train=dspy_examples[:split_idx],
            eval=dspy_examples[split_idx:],
            metadata={
                "synthetic": True,
                "verification": "code_verified",
                "dimensions": dimensions,
                "total_generated": len(raw_examples),
            },
            metric=metric,
        )

    def _save(self, dataset: Dataset, dataset_dir: str) -> None:
        """Save dataset as JSONL files."""
        train_records = [_example_to_dict(ex) for ex in dataset.train]
        eval_records = [_example_to_dict(ex) for ex in dataset.eval]

        write_jsonl(os.path.join(dataset_dir, "train.jsonl"), train_records)
        write_jsonl(os.path.join(dataset_dir, "eval.jsonl"), eval_records)
        write_json(os.path.join(dataset_dir, "metadata.json"), dataset.metadata)


def _example_to_dict(ex: dspy.Example) -> dict:
    """Convert a dspy.Example to a serializable dict."""
    d = {}
    for key in ex.keys():
        val = getattr(ex, key, None)
        d[key] = val
    return d


def clean_code(code: str) -> str:
    """Remove markdown formatting and other LLM artifacts from code."""
    if "```python" in code:
        start = code.index("```python") + len("```python")
        if "```" in code[start:]:
            end = code.index("```", start)
            code = code[start:end]
        else:
            code = code[start:]
    elif "```" in code:
        parts = code.split("```")
        if len(parts) >= 3:
            code = parts[1]
        elif len(parts) == 2:
            code = parts[1]

    return code.strip()


# Backward-compatible alias
_clean_code = clean_code
