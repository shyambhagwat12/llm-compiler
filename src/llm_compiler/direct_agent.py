"""DirectCallAgent — single LLM call with all context pre-loaded.

For bounded analysis tasks where all input data is known upfront and
fits in context. Instead of a reactive tool loop that re-reads the
same 126 lines 14 times (8-12 LLM calls, 98.5% spent on inference),
this agent:

  1. Reads all workspace files at init time
  2. Embeds them in the signature instructions (cached by Gemini)
  3. Uses ONE dspy.Predict call per sample

Combined with thinking_level="high", the model does deep analysis
in a single pass. Typical: 1 LLM call x ~20-30s vs 15 calls x ~180s.

Compatible with BootstrapFewShot — forward() returns dspy.Prediction.
The trace has 1 Predict call per sample. BootstrapFewShot collects
(input -> output) demos from the predict call.
"""

import logging
import os

import dspy

from llm_compiler.sandbox import SandboxExecutor

log = logging.getLogger(__name__)

# Only embed educational content — prevents scripts, binaries, and generated files
# from polluting the system message (was 62K of noise in previous runs).
WORKSPACE_EXTENSIONS = {'.txt', '.md', '.json', '.csv'}


def _read_workspace_files(work_dir: str, max_file_size: int = 50_000) -> str:
    """Read all files in workspace and format as numbered-line context."""
    parts = []
    for entry in sorted(os.listdir(work_dir)):
        path = os.path.join(work_dir, entry)
        if not os.path.isfile(path):
            continue
        if entry.startswith('.') or entry.endswith('.pyc'):
            continue
        if not any(entry.endswith(ext) for ext in WORKSPACE_EXTENSIONS):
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


class DirectCallAgent(dspy.Module):
    """Agent that uses a single LLM call with workspace context embedded.

    Workspace files are embedded in the signature instructions (system
    message) which enables Gemini's implicit caching — the ~47K char
    workspace is sent once and cached for subsequent calls (~40% hit rate).

    Args:
        signature: DSPy signature (same as ToolAgent)
        sandbox: SandboxExecutor (workspace files read from work_dir)
    """

    def __init__(self, signature, sandbox: SandboxExecutor):
        super().__init__()

        self.signature = (
            dspy.Signature(signature) if isinstance(signature, str) else signature
        )

        workspace_content = _read_workspace_files(sandbox.work_dir)
        workspace_size = len(workspace_content)
        log.info(f"DirectCallAgent: embedded {workspace_size:,} chars of workspace context")

        instructions = (
            f"{self.signature.instructions}\n\n"
            f"=== WORKSPACE FILES (pre-loaded — do NOT request these via tools) ===\n\n"
            f"{workspace_content}\n\n"
            f"=== END WORKSPACE FILES ===\n\n"
            f"You have ALL the data above. Analyze thoroughly.\n"
            f"IMPORTANT: Cite evidence by file name and line number "
            f"(e.g., doc.txt:L19-L21) for every finding.\n"
        )

        predict_sig = dspy.Signature(
            {**self.signature.input_fields, **self.signature.output_fields},
            instructions,
        )
        self.predict = dspy.Predict(predict_sig)

    def forward(self, **input_args):
        """Single LLM call with all context pre-loaded."""
        try:
            pred = self.predict(**input_args)
        except Exception as e:
            log.warning(f"Direct call failed: {e}")
            output = {k: "(failed)" for k in self.signature.output_fields}
            return dspy.Prediction(
                trajectory={"mode": "direct", "error": str(e)}, **output
            )

        output = {}
        for key in self.signature.output_fields:
            val = getattr(pred, key, None)
            output[key] = val if val is not None else "(no output)"

        trajectory = {"mode": "direct", "steps": 1}
        return dspy.Prediction(trajectory=trajectory, **output)
