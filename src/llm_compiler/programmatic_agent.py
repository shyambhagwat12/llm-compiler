"""ProgrammaticToolAgent — generate → execute → verify → revise agent.

Instead of a fully reactive loop (8-12 LLM calls) or a blind single-shot
(1 LLM call), this agent uses a balanced approach:

  1. GENERATE: 1 LLM call produces a complete Python script
  2. EXECUTE:  Script runs in sandbox (pure Python, no LLM)
  3. VERIFY:   1 LLM call checks output quality against the task
  4. REVISE:   If verification fails, 1 LLM call revises the script
               with specific feedback, then re-executes

Typical cost: 2-3 LLM calls per sample (vs 8-12 reactive, vs 1 blind).
The verify step catches semantic errors (missing analysis, uncited evidence)
that pure crash-detection misses.
"""

import json
import logging
import re

import dspy

from llm_compiler.sandbox import SandboxExecutor

log = logging.getLogger(__name__)


def _clean_code(code: str) -> str:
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


# Tool helper preamble injected at the top of every generated script.
# These mirror agent_tools.py functions but as plain Python — the script
# IS running in the sandbox, so no sandbox wrapper is needed.
TOOL_PREAMBLE = '''\
import subprocess, os, json

os.makedirs("out", exist_ok=True)

def read_file(path, start_line=0, end_line=0):
    with open(path) as f:
        lines = f.readlines()
    if start_line > 0:
        s = start_line - 1
        e = end_line if end_line > 0 else len(lines)
        lines = lines[s:e]
        return ''.join(f'L{s+i+1}: {l}' for i, l in enumerate(lines))
    return ''.join(f'L{i+1}: {l}' for i, l in enumerate(lines[:500]))

def write_file(path, content):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"

def run(command):
    r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    return r.stdout[:5000] if r.returncode == 0 else f"Error: {r.stderr[:2000]}"
'''


def _build_tool_spec_text(tool_specs: list[dict]) -> str:
    """Build human-readable tool descriptions from raw YAML dicts."""
    lines = []
    for spec in tool_specs:
        name = spec.get("name", "unknown")
        desc = spec.get("description", "").strip()
        lines.append(f"  {name} — {desc}")
    return "\n".join(lines)


class ProgrammaticToolAgent(dspy.Module):
    """Agent that generates, executes, verifies, and revises a Python script.

    Flow: generate → execute → verify → (revise if needed)

    The verify step is the key difference from blind single-shot: after the
    script runs successfully, a lightweight LLM call checks whether the output
    actually accomplishes the task (semantic correctness), not just whether
    it crashed (syntactic correctness).

    Compatible with BootstrapFewShot — forward() returns dspy.Prediction.
    The trace has 2-3 Predict calls per sample. BootstrapFewShot collects
    (input → code) demos from the generate call.

    Args:
        signature: DSPy signature (same as ToolAgent)
        tool_specs: Raw tool dicts from task YAML (for descriptions)
        sandbox: SandboxExecutor instance
        max_revisions: Max revision attempts after verification failure (default 1)
    """

    def __init__(
        self,
        signature,
        tool_specs: list[dict],
        sandbox: SandboxExecutor,
        max_revisions: int = 1,
    ):
        super().__init__()

        self.signature = dspy.Signature(signature) if isinstance(signature, str) else signature
        self.sandbox = sandbox
        self.max_revisions = max_revisions
        self.tool_specs = tool_specs

        tool_desc = _build_tool_spec_text(tool_specs)
        output_field_names = list(self.signature.output_fields.keys())

        # ── 1. Code generation signature ──
        codegen_instructions = (
            f"{self.signature.instructions}\n\n"
            f"You have access to these tool functions (already defined):\n{tool_desc}\n\n"
            f"Write a Python script that accomplishes the task.\n"
            f"The script has these helper functions pre-defined:\n"
            f"  read_file(path, start_line=0, end_line=0) — Read a file with line numbers\n"
            f"  write_file(path, content) — Write content to a file\n"
            f"  run(command) — Execute a shell command and return output\n\n"
            f"CRITICAL RULES:\n"
            f"1. ALWAYS use read_file() to read input files. NEVER hardcode file contents or data.\n"
            f"2. Parse and analyze the ACTUAL file contents at runtime.\n"
            f"3. Keep the script SHORT (under 80 lines). Use loops and variables, not hardcoded arrays.\n"
            f"4. At the end, print a JSON object with these keys: {output_field_names}\n"
            f"   Use: print(json.dumps({{...}}))\n"
            f"5. Do NOT import the helper functions — they are already available.\n"
            f"6. Output ONLY Python code. No markdown, no explanation, no ```python blocks.\n"
        )

        codegen_sig = dspy.Signature(
            {**self.signature.input_fields},
            codegen_instructions,
        )
        codegen_sig = codegen_sig.append("python_code", dspy.OutputField(
            desc="Complete Python script that uses the helper functions and prints JSON output.",
        ), type_=str)

        self.generate = dspy.Predict(codegen_sig)

        # ── 2. Verification signature ──
        # Lightweight check: does the output actually accomplish the task?
        verify_sig = dspy.Signature(
            {**self.signature.input_fields},
            (
                "You are verifying whether a script's output correctly accomplishes the task.\n"
                "Check for:\n"
                "- Did it read and analyze the relevant input files?\n"
                "- Are the outputs complete (not placeholder or dummy data)?\n"
                "- Does it cite specific evidence from source material?\n"
                "- Are there obvious errors, hallucinations, or missing steps?\n\n"
                "Be concise. If the output is good enough, say PASS.\n"
                "If there are real problems, say FAIL and list specific issues to fix."
            ),
        )
        verify_sig = verify_sig.append("script_stdout", dspy.InputField(
            desc="The stdout output from running the script.",
        ), type_=str)
        verify_sig = verify_sig.append("verdict", dspy.OutputField(
            desc="PASS if output is acceptable, or FAIL: <specific issues to fix>",
        ), type_=str)

        self.verify = dspy.Predict(verify_sig)

        # ── 3. Revision signature ──
        # Generate a fixed script given the original + verification feedback
        revise_instructions = codegen_instructions + (
            "\nYou are REVISING a previous script that had issues.\n"
            "Fix the specific problems identified in the verification feedback.\n"
            "Keep what worked. Only change what's broken.\n"
            "IMPORTANT: Read from files, don't hardcode data. Keep script under 80 lines.\n"
        )

        revise_sig = dspy.Signature(
            {**self.signature.input_fields},
            revise_instructions,
        )
        revise_sig = revise_sig.append("previous_script", dspy.InputField(
            desc="The previous script that needs revision.",
        ), type_=str)
        revise_sig = revise_sig.append("previous_output", dspy.InputField(
            desc="The stdout from running the previous script.",
        ), type_=str)
        revise_sig = revise_sig.append("issues", dspy.InputField(
            desc="Specific issues found during verification that must be fixed.",
        ), type_=str)
        revise_sig = revise_sig.append("python_code", dspy.OutputField(
            desc="Revised Python script that fixes the identified issues.",
        ), type_=str)

        self.revise = dspy.Predict(revise_sig)

        # ── 4. Extraction signature (last-resort fallback) ──
        extract_sig = dspy.Signature(
            {**self.signature.input_fields, **self.signature.output_fields},
            self.signature.instructions,
        )
        extract_sig = extract_sig.append("script_output", dspy.InputField(
            desc="The raw stdout/stderr output from running the script.",
        ), type_=str)
        self.extract = dspy.Predict(extract_sig)

    def forward(self, **input_args):
        """Generate → execute → verify → (revise if needed)."""
        output_field_names = list(self.signature.output_fields.keys())

        # ── Step 1: Generate initial script ──
        code, stdout, output = self._generate_and_execute(
            input_args, output_field_names, pred_call=self.generate, pred_kwargs=input_args,
        )

        if code is None:
            # Generation itself failed (empty code or crash) — try once more with error
            return self._fallback_extract(input_args, output_field_names, stdout or "", "Generation failed")

        # ── Step 2: Verify output quality ──
        verdict = self._verify_output(input_args, stdout)

        if verdict is None or verdict.upper().startswith("PASS"):
            log.debug("Verification: PASS")
            trajectory = self._make_trajectory(code, stdout, attempts=1, verified=True)
            return dspy.Prediction(trajectory=trajectory, **output)

        # ── Step 3: Revise (up to max_revisions times) ──
        log.info(f"Verification: FAIL — {verdict[:200]}")

        for revision in range(self.max_revisions):
            revise_kwargs = {
                **input_args,
                "previous_script": code,
                "previous_output": stdout[:3000],
                "issues": verdict,
            }
            code, stdout, output = self._generate_and_execute(
                input_args, output_field_names, pred_call=self.revise, pred_kwargs=revise_kwargs,
            )

            if code is None:
                log.warning(f"Revision {revision + 1} failed to produce working script")
                continue

            # Re-verify after revision
            verdict = self._verify_output(input_args, stdout)

            if verdict is None or verdict.upper().startswith("PASS"):
                log.debug(f"Revision {revision + 1}: verification PASS")
                trajectory = self._make_trajectory(
                    code, stdout, attempts=2 + revision, verified=True,
                )
                return dspy.Prediction(trajectory=trajectory, **output)

            log.info(f"Revision {revision + 1}: still failing — {verdict[:200]}")

        # Revisions exhausted — return best output we have
        if output is not None:
            log.warning("Returning output despite failed verification")
            trajectory = self._make_trajectory(
                code or "", stdout or "", attempts=2 + self.max_revisions, verified=False,
                note=f"Verification issues: {verdict[:300]}",
            )
            return dspy.Prediction(trajectory=trajectory, **output)

        return self._fallback_extract(input_args, output_field_names, stdout or "", verdict or "")

    def _generate_and_execute(
        self, input_args: dict, output_field_names: list[str],
        pred_call, pred_kwargs: dict,
    ) -> tuple[str | None, str | None, dict | None]:
        """Run a Predict call to get code, execute it, parse output.

        Returns (code, stdout, parsed_output) or (None, error_msg, None) on failure.
        """
        try:
            pred = pred_call(**pred_kwargs)
        except Exception as e:
            log.warning(f"Predict call failed: {e}")
            return None, str(e), None

        raw_code = getattr(pred, "python_code", "") or ""
        code = _clean_code(raw_code)

        if not code.strip():
            return None, "Generated empty code", None

        # Prepend tool preamble and run
        full_script = TOOL_PREAMBLE + "\n" + code
        log.debug(f"Executing script ({len(code)} chars)")
        result = self.sandbox.execute(full_script, timeout=60)

        if result.exit_code != 0:
            error = f"Script failed (exit {result.exit_code}): {result.stderr[:2000]}"
            log.warning(error)
            # Retry once with error context
            retry_kwargs = {**input_args, "previous_script": code, "previous_output": "", "issues": error}
            try:
                pred2 = self.revise(**retry_kwargs)
                code2 = _clean_code(getattr(pred2, "python_code", "") or "")
                if code2.strip():
                    result2 = self.sandbox.execute(TOOL_PREAMBLE + "\n" + code2, timeout=60)
                    if result2.exit_code == 0:
                        output = self._parse_json_output(result2.stdout, output_field_names)
                        if output:
                            return code2, result2.stdout, output
            except Exception:
                pass
            return None, error, None

        # Parse JSON output
        output = self._parse_json_output(result.stdout, output_field_names)
        if output is not None:
            return code, result.stdout, output

        # JSON parse failed — still return the code/stdout so verify can look at it
        log.warning(f"Could not parse JSON from stdout ({len(result.stdout)} chars)")
        return None, result.stdout, None

    def _verify_output(self, input_args: dict, stdout: str) -> str | None:
        """Check output quality. Returns None or 'PASS...' if good, 'FAIL: ...' if bad."""
        try:
            result = self.verify(
                **input_args,
                script_stdout=stdout[:4000],
            )
            verdict = getattr(result, "verdict", "") or ""
            return verdict.strip() if verdict.strip() else None
        except Exception as e:
            log.debug(f"Verification call failed: {e}, treating as PASS")
            return None

    def _fallback_extract(
        self, input_args: dict, output_field_names: list[str],
        stdout: str, error: str,
    ) -> dspy.Prediction:
        """Last resort: use LM to extract output fields from whatever we have."""
        log.warning("Using extract fallback")
        try:
            extract_result = self.extract(
                **input_args,
                script_output=f"stdout: {stdout[:3000]}\nerror: {error[:1000]}",
            )
            output = {}
            for key in output_field_names:
                val = getattr(extract_result, key, None)
                output[key] = val if val is not None else "(extraction failed)"
            trajectory = {"mode": "programmatic", "fallback": "extract", "error": error[:500]}
            return dspy.Prediction(trajectory=trajectory, **output)
        except Exception as e:
            log.warning(f"Extract fallback also failed: {e}")
            output = {k: "(failed)" for k in output_field_names}
            trajectory = {"mode": "programmatic", "fallback": "extract", "error": str(e)}
            return dspy.Prediction(trajectory=trajectory, **output)

    def _make_trajectory(self, code: str, stdout: str, attempts: int,
                         verified: bool, note: str = "") -> dict:
        """Build trajectory dict for the prediction."""
        traj = {
            "mode": "programmatic",
            "attempts": attempts,
            "verified": verified,
            "script": code,
            "stdout": stdout[:5000],
        }
        if note:
            traj["note"] = note
        return traj

    def _parse_json_output(self, stdout: str, expected_keys: list[str]) -> dict | None:
        """Try to extract a JSON object from stdout containing expected output fields.

        Tries multiple strategies:
        1. Parse the last line as JSON
        2. Find a JSON object anywhere in stdout
        """
        stdout = stdout.strip()
        if not stdout:
            return None

        # Strategy 1: last line is JSON
        lines = stdout.strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and any(k in data for k in expected_keys):
                        return {k: data.get(k, "(not provided)") for k in expected_keys}
                except json.JSONDecodeError:
                    continue

        # Strategy 2: find JSON object with regex
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', stdout)
        if json_match:
            try:
                data = json.loads(json_match.group())
                if isinstance(data, dict) and any(k in data for k in expected_keys):
                    return {k: data.get(k, "(not provided)") for k in expected_keys}
            except json.JSONDecodeError:
                pass

        return None
