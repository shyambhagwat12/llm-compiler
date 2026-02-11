"""ToolAgent — a forgiving agent loop that replaces dspy.ReAct.

dspy.ReAct requires rigid JSON output (next_thought, next_tool_name, next_tool_args)
which many models (Gemini 3 Flash, etc.) fail to produce reliably. ToolAgent uses
a single text output field parsed with regex:

    Thought: I need to read the source material first.
    Action: read_file("doc.txt")

By using a SINGLE output field (response), the JSONAdapter only needs to extract
one string — dramatically more reliable than two separate structured fields.
The thought/action parsing happens in Python, not in the adapter.
"""

import logging
import re
from typing import Any, Callable

import dspy

log = logging.getLogger(__name__)


def _build_tool_descriptions(tools: dict[str, dspy.Tool]) -> str:
    """Build a human-readable tool description block."""
    lines = []
    for name, tool in tools.items():
        if name == "finish":
            lines.append(f"  finish() — Call when you're done.")
            continue
        args_desc = ""
        if tool.args:
            arg_parts = []
            for arg_name, arg_schema in tool.args.items():
                arg_type = arg_schema.get("type", "any")
                arg_parts.append(f"{arg_name}: {arg_type}")
            args_desc = ", ".join(arg_parts)
        desc = tool.desc or ""
        lines.append(f"  {name}({args_desc}) — {desc}")
    return "\n".join(lines)


def _extract_thought_and_action(response: str) -> tuple[str, str]:
    """Extract thought and action from a single response string.

    Handles many formats:
        Thought: ... Action: tool(args)
        Thought: ... \n Action: tool(args)
        I think ... so I'll call run("cmd")
        run("cmd")
    """
    response = response.strip()

    # Try explicit "Thought:" and "Action:" markers
    thought_match = re.search(r'(?:^|\n)\s*(?:Thought|Reasoning|Think)\s*:\s*(.+?)(?=\n\s*(?:Action|Tool|Call)\s*:|$)', response, re.DOTALL | re.IGNORECASE)
    action_match = re.search(r'(?:^|\n)\s*(?:Action|Tool|Call)\s*:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE)

    if thought_match and action_match:
        return thought_match.group(1).strip(), action_match.group(1).strip()

    # Try: just action with no thought marker
    if action_match:
        # Everything before the action marker is the thought
        action_start = action_match.start()
        thought = response[:action_start].strip()
        return thought, action_match.group(1).strip()

    # Try: response IS a tool call (no markers at all)
    # Look for function-call pattern anywhere in the response
    func_match = re.search(r'(\w+)\s*\(.*\)\s*$', response, re.DOTALL)
    if func_match:
        func_start = func_match.start()
        thought = response[:func_start].strip()
        action = func_match.group(0).strip()
        return thought, action

    # Last resort: treat the whole thing as thought, no action
    return response, ""


def _parse_action(action_text: str, available_tools: set[str]) -> tuple[str, dict[str, Any]]:
    """Parse a text action into (tool_name, kwargs).

    Supports formats:
        run("grep -n ACE doc.txt")
        read_file("doc.txt", start_line=10, end_line=20)
        finish()
        tool_name(arg1, key=value)

    Returns (tool_name, kwargs_dict). On parse failure returns ("_error", {"msg": ...}).
    """
    action_text = action_text.strip()
    if not action_text:
        return "_error", {"msg": "Empty action"}

    # Pattern 1: function-call style — tool_name(args...)
    match = re.match(r'^(\w+)\s*\((.*)\)\s*$', action_text, re.DOTALL)
    if match:
        tool_name = match.group(1)
        args_str = match.group(2).strip()
        if tool_name in available_tools:
            kwargs = _parse_args(args_str)
            return tool_name, kwargs

    # Pattern 2: just the tool name (no parens)
    if action_text in available_tools:
        return action_text, {}

    # Pattern 3: structured text — "Tool: name" or "Action: name(args)"
    tool_match = re.search(r'(?:tool|action|call)\s*[:=]\s*(\w+)', action_text, re.IGNORECASE)
    if tool_match:
        tool_name = tool_match.group(1)
        if tool_name in available_tools:
            args_match = re.search(r'(?:args?|arguments?|params?)\s*[:=]\s*(.+)', action_text, re.IGNORECASE | re.DOTALL)
            if args_match:
                kwargs = _parse_args(args_match.group(1).strip())
                return tool_name, kwargs
            return tool_name, {}

    # Pattern 4: tool name starts the text
    for name in available_tools:
        if action_text.startswith(name):
            rest = action_text[len(name):].strip()
            if rest:
                return name, {"_positional_0": rest.strip('"\'() ')}
            return name, {}

    return "_error", {"msg": f"Could not parse action: {action_text[:200]!r}"}


def _parse_args(args_str: str) -> dict[str, Any]:
    """Parse function arguments from a string."""
    if not args_str:
        return {}

    kwargs = {}
    positional_idx = 0
    parts = _split_args(args_str)

    for part in parts:
        part = part.strip()
        if not part:
            continue

        kw_match = re.match(r'^(\w+)\s*=\s*(.+)$', part, re.DOTALL)
        if kw_match:
            key = kw_match.group(1)
            value = _parse_value(kw_match.group(2).strip())
            kwargs[key] = value
        else:
            value = _parse_value(part)
            kwargs[f"_positional_{positional_idx}"] = value
            positional_idx += 1

    return kwargs


def _split_args(s: str) -> list[str]:
    """Split argument string on commas, respecting quotes, parens, brackets, and braces."""
    parts = []
    current = []
    depth = 0
    in_quote = None
    prev_ch = ''

    _openers = {'(', '[', '{'}
    _closers = {')', ']', '}'}

    for ch in s:
        if ch in ('"', "'") and in_quote is None:
            in_quote = ch
            current.append(ch)
        elif ch == in_quote and prev_ch != '\\':
            in_quote = None
            current.append(ch)
        elif in_quote:
            current.append(ch)
        elif ch in _openers:
            depth += 1
            current.append(ch)
        elif ch in _closers:
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            parts.append(''.join(current))
            current = []
        else:
            current.append(ch)
        prev_ch = ch

    if current:
        parts.append(''.join(current))
    return parts


def _parse_value(s: str) -> Any:
    """Parse a single value from a string."""
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    if s.lower() == 'true':
        return True
    if s.lower() == 'false':
        return False
    return s


def _call_tool(tool: dspy.Tool, kwargs: dict[str, Any]) -> str:
    """Call a tool with parsed kwargs, mapping positional args to actual parameter names.

    When JSON content gets over-split by commas (e.g. write_file("path", '[{"a": 1}, {"b": 2}]')),
    extra positional args are rejoined with commas into the last expected parameter.
    """
    if not kwargs:
        return str(tool())

    expected_args = list(tool.args.keys()) if tool.args else []

    final_kwargs = {}
    positional_values = []
    for key, value in kwargs.items():
        if key.startswith("_positional_"):
            positional_values.append(value)
        else:
            final_kwargs[key] = value

    # Map positionals to expected args. If we have MORE positionals than expected,
    # rejoin the extras with commas into the last expected positional arg.
    # This handles JSON content that got over-split by _split_args.
    num_expected = len([a for a in expected_args if a not in final_kwargs])
    if len(positional_values) > num_expected and num_expected > 0:
        # Keep first (num_expected - 1) as-is, join the rest into the last one
        merged = positional_values[:num_expected - 1]
        remainder = ", ".join(str(v) for v in positional_values[num_expected - 1:])
        merged.append(remainder)
        positional_values = merged

    for i, value in enumerate(positional_values):
        if i < len(expected_args):
            arg_name = expected_args[i]
            if arg_name not in final_kwargs:
                final_kwargs[arg_name] = value
        elif expected_args and expected_args[0] not in final_kwargs:
            final_kwargs[expected_args[0]] = value

    return str(tool(**final_kwargs))


class ToolAgent(dspy.Module):
    """Agent loop with forgiving text-based action parsing.

    Uses a SINGLE output field 'response' that the adapter must extract,
    then parses thought/action from it with regex. This is dramatically
    more reliable than requiring the adapter to parse multiple structured fields.

    Args:
        signature: DSPy signature string or object
        tools: List of dspy.Tool or callable objects
        max_iters: Maximum agent loop iterations (default 15)
    """

    def __init__(
        self,
        signature,
        tools: list[dspy.Tool | Callable],
        max_iters: int = 15,
    ):
        super().__init__()

        self.signature = dspy.Signature(signature) if isinstance(signature, str) else signature
        self.max_iters = max_iters

        # Build tool registry
        self.tools = {}
        for t in tools:
            if isinstance(t, dspy.Tool):
                self.tools[t.name] = t
            else:
                tool = dspy.Tool(t)
                self.tools[tool.name] = tool

        # Add finish tool
        def finish() -> str:
            """Call this when you have completed the task."""
            return "Task complete."
        self.tools["finish"] = dspy.Tool(func=finish, name="finish", desc="Call when done.")

        tool_desc = _build_tool_descriptions(self.tools)
        tool_names = ", ".join(self.tools.keys())

        # Single-field reasoning signature
        # Key insight: ONE output field = adapter only needs to extract one string
        react_instructions = (
            f"{self.signature.instructions}\n\n"
            f"You have access to these tools:\n{tool_desc}\n\n"
            f"RULES:\n"
            f"1. Every response MUST end with an Action line. No exceptions.\n"
            f"2. Keep Thought brief (1-2 sentences). Do NOT write analysis in Thought.\n"
            f"3. When you're done investigating, call finish() immediately.\n\n"
            f"Format:\n"
            f"Thought: <1-2 sentences>\n"
            f"Action: <tool_call>\n\n"
            f"Action examples:\n"
            f'  Action: run("grep -n ACE doc.txt")\n'
            f'  Action: read_file("doc.txt", start_line=1, end_line=10)\n'
            f'  Action: write_file("out/results.json", \'[{{"key": "value"}}]\')\n'
            f"  Action: finish()\n\n"
            f"Available tools: {tool_names}\n"
            f"IMPORTANT: EVERY response must end with Action. If done, use: Action: finish()"
        )

        react_sig = dspy.Signature(
            {**self.signature.input_fields},
            react_instructions,
        )
        react_sig = react_sig.append("trajectory", dspy.InputField(
            desc="Previous thoughts, actions, and observations.",
        ), type_=str)
        react_sig = react_sig.append("response", dspy.OutputField(
            desc=f"Your thought and action. Format: 'Thought: <reasoning>\\nAction: <tool_call>'. Tools: {tool_names}",
        ), type_=str)

        self.react = dspy.Predict(react_sig)

        # Extract signature for final answer
        extract_sig = dspy.Signature(
            {**self.signature.input_fields, **self.signature.output_fields},
            self.signature.instructions,
        )
        extract_sig = extract_sig.append("trajectory", dspy.InputField(
            desc="The full agent trajectory with all observations.",
        ), type_=str)
        self.extract = dspy.Predict(extract_sig)

    def forward(self, **input_args):
        """Run the agent loop: think -> act -> observe -> repeat."""
        trajectory = {}
        tool_names = set(self.tools.keys())
        max_iters = input_args.pop("max_iters", self.max_iters)
        consecutive_no_action = 0

        for idx in range(max_iters):
            traj_text = self._format_trajectory(trajectory)

            # Call predict — single output field 'response'
            try:
                pred = self.react(
                    **input_args,
                    trajectory=traj_text if traj_text else "No actions taken yet.",
                )
            except Exception as e:
                log.warning(f"Predict failed at step {idx}: {e}")
                break

            response = getattr(pred, "response", None) or ""

            # Parse thought and action from the single response string
            thought, action_text = _extract_thought_and_action(response)

            trajectory[f"thought_{idx}"] = thought
            trajectory[f"action_{idx}"] = action_text

            if not action_text:
                consecutive_no_action += 1
                # Safety net: auto-finish after 3 consecutive no-action steps
                if consecutive_no_action >= 3:
                    log.debug(f"Step {idx}: auto-finishing after {consecutive_no_action} consecutive no-action steps")
                    trajectory[f"observation_{idx}"] = "Auto-finishing: no tool calls for 3 consecutive steps."
                    break
                trajectory[f"observation_{idx}"] = (
                    "You didn't call a tool. Every response MUST end with an Action line. "
                    "If you're done, use: Action: finish(). "
                    "If you need to write a file, use: Action: write_file(\"path\", \"content\"). "
                    f"Available tools: {', '.join(sorted(tool_names))}"
                )
                continue

            # Reset consecutive counter on successful action
            consecutive_no_action = 0

            # Parse the action
            tool_name, tool_kwargs = _parse_action(action_text, tool_names)

            if tool_name == "_error":
                observation = (
                    f"Parse error: {tool_kwargs.get('msg', 'unknown')}. "
                    f"Use format: tool_name(args). Available: {', '.join(sorted(tool_names))}"
                )
                trajectory[f"observation_{idx}"] = observation
                log.debug(f"Step {idx}: parse error — {tool_kwargs.get('msg')}")
                continue

            trajectory[f"tool_name_{idx}"] = tool_name
            trajectory[f"tool_args_{idx}"] = tool_kwargs

            if tool_name == "finish":
                trajectory[f"observation_{idx}"] = "Task complete."
                break

            # Execute the tool
            try:
                tool = self.tools[tool_name]
                observation = _call_tool(tool, tool_kwargs)
            except Exception as e:
                observation = f"Error executing {tool_name}: {e}"
                log.debug(f"Step {idx}: tool error — {e}")

            trajectory[f"observation_{idx}"] = str(observation)[:5000]

        # Extract final answer
        traj_text = self._format_trajectory(trajectory)
        try:
            extract = self.extract(
                **input_args,
                trajectory=traj_text if traj_text else "Agent completed with no actions.",
            )
        except Exception as e:
            log.warning(f"Extract failed: {e}")
            output_fields = {k: "(extraction failed)" for k in self.signature.output_fields}
            return dspy.Prediction(trajectory=trajectory, **output_fields)

        # Build prediction — ensure no None values
        output = {}
        for key in self.signature.output_fields:
            val = getattr(extract, key, None)
            output[key] = val if val is not None else "(no output)"
        return dspy.Prediction(trajectory=trajectory, **output)

    def _format_trajectory(self, trajectory: dict) -> str:
        """Format trajectory dict as human-readable text."""
        if not trajectory:
            return ""

        lines = []
        idx = 0
        while True:
            thought_key = f"thought_{idx}"
            if thought_key not in trajectory:
                break

            thought = trajectory.get(thought_key, "")
            action = trajectory.get(f"action_{idx}", "")
            observation = trajectory.get(f"observation_{idx}", "")

            lines.append(f"[Step {idx + 1}]")
            if thought:
                lines.append(f"Thought: {thought}")
            if action:
                lines.append(f"Action: {action}")
            if observation:
                obs = str(observation)
                if len(obs) > 2000:
                    obs = obs[:2000] + "... (truncated)"
                lines.append(f"Observation: {obs}")
            lines.append("")
            idx += 1

        return "\n".join(lines)
