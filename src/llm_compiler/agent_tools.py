"""Build agent tools from task file YAML specifications.

Tools are wired to the sandbox at parse time so that when DSPy runs
the target agent during optimization, tool calls go through the sandbox.

Supported tool types:
  - sandbox:       Execute arbitrary Python code in sandbox
  - terminal:      Run shell commands (no network, restricted cwd)
  - read_file:     Read a file with optional line-range slicing
  - write_file:    Write/append to files in allowed output directories
  - list_dir:      List directory contents
  - validate_json: Validate JSON against schemas defined in the task YAML
  - api_call:      Placeholder for external API calls
"""

import json
import logging
import os

import dspy
from llm_compiler.sandbox import SandboxExecutor

log = logging.getLogger(__name__)

# Tool type → builder function registry
_BUILDERS: dict[str, callable] = {}


def _register(tool_type: str):
    def decorator(fn):
        _BUILDERS[tool_type] = fn
        return fn
    return decorator


def build_agent_tools(tool_specs: list[dict], sandbox: SandboxExecutor) -> list[dspy.Tool]:
    """Convert tool definitions from task YAML into DSPy-compatible tools.

    Args:
        tool_specs: List of tool dicts from task.yaml, each with name, type, description
        sandbox: SandboxExecutor instance for sandbox-backed tools

    Returns:
        List of dspy.Tool instances
    """
    tools = []
    for spec in tool_specs:
        tool_type = spec.get("type", "sandbox")
        builder = _BUILDERS.get(tool_type)
        if builder is None:
            raise ValueError(f"Unknown tool type: {tool_type}. Available: {list(_BUILDERS.keys())}")
        tool = builder(spec, sandbox)
        tools.append(tool)
    return tools


# ── Tool builders ──


@_register("sandbox")
def _build_sandbox_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that executes Python code in the sandbox."""
    name = spec["name"]
    desc = spec.get("description", f"Execute code using {name}")

    def execute_code(code: str) -> str:
        """Execute Python code in a sandboxed environment and return the output."""
        result = sandbox.execute(code, timeout=60)
        if result.exit_code != 0:
            error_msg = result.stderr[:2000] if result.stderr else "Unknown error"
            return f"Error (exit code {result.exit_code}): {error_msg}"
        output = result.stdout
        if not output.strip():
            return "Code executed successfully (no output)"
        return output[:5000]

    return dspy.Tool(func=execute_code, name=name, desc=desc)


@_register("execute_python")
def _build_execute_python_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that runs Python code with workspace helpers pre-loaded.

    Aligns with Claude Code's PTC pattern: the model can write Python that
    batches multiple read/write/run operations in a single tool call. Helpers
    (read_file, write_file, run) are pre-defined in the script's scope.
    """
    name = spec.get("name", "execute_python")
    desc = spec.get("description",
        "Execute a Python script with helper functions pre-loaded: "
        "read_file(path, start_line=0, end_line=0), "
        "write_file(path, content), "
        "run(command). "
        "Use this when you need to do multiple operations in one step "
        "(e.g., read several files, process data, write outputs). "
        "Print your results to stdout.")
    timeout = spec.get("config", {}).get("timeout", 60)

    # Preamble with helper functions available inside the sandbox
    preamble = (
        "import subprocess, os, json, re\n"
        "os.makedirs('out', exist_ok=True)\n\n"
        "def read_file(path, start_line=0, end_line=0):\n"
        "    with open(path) as f:\n"
        "        lines = f.readlines()\n"
        "    if start_line > 0:\n"
        "        s = start_line - 1\n"
        "        e = end_line if end_line > 0 else len(lines)\n"
        "        lines = lines[s:e]\n"
        "        return ''.join(f'L{s+i+1}: {l}' for i, l in enumerate(lines))\n"
        "    return ''.join(f'L{i+1}: {l}' for i, l in enumerate(lines[:500]))\n\n"
        "def write_file(path, content):\n"
        "    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)\n"
        "    with open(path, 'w') as f:\n"
        "        f.write(content)\n"
        "    return f'Wrote {len(content)} chars to {path}'\n\n"
        "def run(command):\n"
        "    r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)\n"
        "    return r.stdout[:5000] if r.returncode == 0 else f'Error: {r.stderr[:2000]}'\n\n"
    )

    def execute_python(code: str) -> str:
        """Execute Python code with read_file, write_file, run helpers available."""
        full_code = preamble + code
        result = sandbox.execute(full_code, timeout=timeout)
        if result.exit_code != 0:
            error_msg = result.stderr[:2000] if result.stderr else "Unknown error"
            return f"Error (exit {result.exit_code}): {error_msg}"
        output = result.stdout
        if not output.strip():
            return "Code executed successfully (no output)"
        return output[:5000]

    return dspy.Tool(func=execute_python, name=name, desc=desc)


@_register("terminal")
def _build_terminal_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that runs shell commands in the sandbox."""
    name = spec.get("name", "run")
    desc = spec.get("description", "Execute a shell command in the sandbox. No network access.")
    timeout = spec.get("config", {}).get("timeout", 30)

    def run(command: str) -> str:
        """Run a shell command and return stdout/stderr."""
        result = sandbox.execute(command, language="bash", timeout=timeout)
        if result.exit_code != 0:
            return f"Error (exit {result.exit_code}): {result.stderr[:2000]}"
        return result.stdout[:5000] or "(no output)"

    return dspy.Tool(func=run, name=name, desc=desc)


@_register("read_file")
def _build_read_file_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that reads files through the sandbox with line-numbered output."""
    name = spec.get("name", "read_file")
    desc = spec.get("description",
        "Read a file. Returns numbered lines (L1: ..., L2: ...). "
        "Use start_line/end_line to read a specific range (1-indexed).")

    def read_file(path: str, start_line: int = 0, end_line: int = 0) -> str:
        """Read a file, optionally slicing by line range (1-indexed). 0 means no limit."""
        if start_line > 0 and end_line > 0:
            cmd = f"awk 'NR>={start_line} && NR<={end_line}' '{path}' | awk 'NR==1{{s={start_line}}} {{printf \"L%d: %s\\n\", s+NR-1, $0}}'"
        elif start_line > 0:
            cmd = f"awk 'NR>={start_line}' '{path}' | head -500 | awk 'NR==1{{s={start_line}}} {{printf \"L%d: %s\\n\", s+NR-1, $0}}'"
        else:
            cmd = f"awk '{{printf \"L%d: %s\\n\", NR, $0}}' '{path}' | head -500"
        result = sandbox.execute(cmd, language="bash", timeout=10)
        if result.exit_code != 0:
            return f"Error: {result.stderr[:500]}"
        return result.stdout[:10000] or f"Error: file not found or empty: {path}"

    return dspy.Tool(func=read_file, name=name, desc=desc)


@_register("write_file")
def _build_write_file_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that writes files, restricted to allowed output directories."""
    name = spec.get("name", "write_file")
    desc = spec.get("description",
        "Write content to a file. Restricted to the output directory.")
    work_dir = os.path.abspath(sandbox.work_dir)
    allowed_prefixes = spec.get("config", {}).get("allowed_dirs", ["out"])

    def write_file(path: str, content: str, mode: str = "overwrite") -> str:
        """Write content to a file. mode: 'overwrite' or 'append'. Path relative to workspace."""
        full_path = os.path.normpath(os.path.join(work_dir, path))
        if not full_path.startswith(work_dir):
            return "Error: path outside workspace"
        rel_path = os.path.relpath(full_path, work_dir)
        if not any(rel_path.startswith(prefix) for prefix in allowed_prefixes):
            return f"Error: writes restricted to {allowed_prefixes}"
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        open_mode = "a" if mode == "append" else "w"
        with open(full_path, open_mode) as f:
            f.write(content)
        return f"OK: wrote {len(content)} chars to {path}"

    return dspy.Tool(func=write_file, name=name, desc=desc)


@_register("list_dir")
def _build_list_dir_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that lists directory contents."""
    name = spec.get("name", "list_dir")
    desc = spec.get("description", "List files and directories in a path.")
    work_dir = os.path.abspath(sandbox.work_dir)

    def list_dir(path: str = ".") -> str:
        """List files in a directory. Path relative to workspace."""
        full_path = os.path.normpath(os.path.join(work_dir, path))
        if not full_path.startswith(work_dir):
            return "Error: path outside workspace"
        if not os.path.isdir(full_path):
            return f"Error: not a directory: {path}"
        entries = sorted(os.listdir(full_path))
        result = []
        for entry in entries[:100]:
            ep = os.path.join(full_path, entry)
            suffix = "/" if os.path.isdir(ep) else ""
            result.append(f"  {entry}{suffix}")
        return "\n".join(result) or "(empty directory)"

    return dspy.Tool(func=list_dir, name=name, desc=desc)


@_register("validate_json")
def _build_validate_json_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that validates JSON against schemas defined in the task YAML."""
    name = spec.get("name", "validate_json")
    desc = spec.get("description",
        "Validate a JSON string against a named schema. Returns OK or error details.")
    schemas = spec.get("schemas", {})

    def validate_json(schema_name: str, json_text: str) -> str:
        """Validate json_text against a named schema. Returns 'OK: valid' or error list."""
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"
        if schema_name not in schemas:
            return f"Unknown schema: {schema_name}. Available: {list(schemas.keys())}"
        schema = schemas[schema_name]
        errors = _check_schema(data, schema, path="$")
        if errors:
            return "Validation errors:\n" + "\n".join(f"  - {e}" for e in errors)
        return "OK: valid"

    return dspy.Tool(func=validate_json, name=name, desc=desc)


@_register("api_call")
def _build_api_tool(spec: dict, sandbox: SandboxExecutor) -> dspy.Tool:
    """Build a tool that makes API calls (placeholder)."""
    name = spec["name"]
    desc = spec.get("description", f"API tool: {name}")
    endpoint = spec.get("endpoint", "")

    def api_call(query: str) -> str:
        """Make an API call with the given query."""
        return f"API call to {endpoint} with query: {query} - (API tool not yet configured)"

    return dspy.Tool(func=api_call, name=name, desc=desc)


# ── Schema validation helpers ──


def _check_schema(data, schema: dict, path: str) -> list[str]:
    """Simple structural validation against a schema dict.

    Schema format:
      type: "object" | "array"
      required_keys: ["key1", "key2"]          # for objects
      item_required_keys: ["key1", "key2"]     # for array items
    """
    errors = []
    expected_type = schema.get("type", "object")

    if expected_type == "array":
        if not isinstance(data, list):
            return [f"{path}: expected array, got {type(data).__name__}"]
        item_keys = schema.get("item_required_keys", [])
        for i, item in enumerate(data):
            if item_keys and isinstance(item, dict):
                missing = [k for k in item_keys if k not in item]
                if missing:
                    errors.append(f"{path}[{i}]: missing keys {missing}")
            elif item_keys and not isinstance(item, dict):
                errors.append(f"{path}[{i}]: expected object, got {type(item).__name__}")

    elif expected_type == "object":
        if not isinstance(data, dict):
            return [f"{path}: expected object, got {type(data).__name__}"]
        required = schema.get("required_keys", [])
        missing = [k for k in required if k not in data]
        if missing:
            errors.append(f"{path}: missing keys {missing}")

    return errors
