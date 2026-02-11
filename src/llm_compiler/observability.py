"""Observability for the LLM compiler pipeline.

Provides CompilerTracer — a DSPy BaseCallback that captures tool calls,
LM calls, module calls, and evaluations with call-stack context and
compilation phase tagging.

Usage:
    tracer = CompilerTracer()
    dspy.configure(callbacks=[tracer])
    tracer.set_phase("OPTIMIZE")
    # ... run DSPy pipeline ...
    tracer.flush(traces_dir)
"""

import logging
import time
from typing import Any

import dspy
from dspy.utils.callback import BaseCallback, ACTIVE_CALL_ID

from llm_compiler.persistence import write_json, write_jsonl, ensure_dir

log = logging.getLogger(__name__)


class CompilerTracer(BaseCallback):
    """DSPy callback that records tool, LM, module, and evaluation events."""

    def __init__(self):
        self._phase = "INIT"
        self._tool_calls: list[dict] = []
        self._lm_calls: list[dict] = []
        self._module_calls: list[dict] = []
        self._evaluations: list[dict] = []

        # In-flight call tracking (call_id -> start record)
        self._pending: dict[str, dict] = {}

        # Score trajectory during optimization
        self._score_trajectory: list[dict] = []

    def set_phase(self, phase: str):
        self._phase = phase

    # ── Tool callbacks ──

    def on_tool_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        self._pending[call_id] = {
            "call_id": call_id,
            "parent_call_id": ACTIVE_CALL_ID.get(),
            "phase": self._phase,
            "tool_name": getattr(instance, "name", str(instance)),
            "args": _safe_serialize(inputs),
            "start_time": time.time(),
        }

    def on_tool_end(self, call_id: str, outputs: Any | None, exception: Exception | None = None):
        rec = self._pending.pop(call_id, None)
        if rec is None:
            return
        start = rec.pop("start_time")
        end = time.time()
        rec["started_at"] = start
        rec["ended_at"] = end
        rec["duration_ms"] = round((end - start) * 1000, 1)
        rec["success"] = exception is None
        if exception:
            rec["error"] = str(exception)
        rec["return_value"] = _safe_serialize(outputs)
        self._tool_calls.append(rec)

    # ── LM callbacks ──

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        self._pending[call_id] = {
            "call_id": call_id,
            "parent_call_id": ACTIVE_CALL_ID.get(),
            "phase": self._phase,
            "model": getattr(instance, "model", str(instance)),
            "messages": _truncate_messages(inputs.get("messages") or inputs.get("prompt", "")),
            "start_time": time.time(),
            "_lm_instance": instance,
        }

    def on_lm_end(self, call_id: str, outputs: dict[str, Any] | None, exception: Exception | None = None):
        rec = self._pending.pop(call_id, None)
        if rec is None:
            return
        lm_instance = rec.pop("_lm_instance", None)
        start = rec.pop("start_time")
        end = time.time()
        rec["started_at"] = start
        rec["ended_at"] = end
        rec["duration_ms"] = round((end - start) * 1000, 1)
        rec["success"] = exception is None
        if exception:
            rec["error"] = str(exception)
        # Extract usage from LM history
        usage = self._extract_usage(lm_instance)
        if usage:
            rec["usage"] = usage
        rec["completions"] = _truncate_completions(outputs)
        self._lm_calls.append(rec)

    # ── Module callbacks ──
    # NOTE: GeminiVertexLM extends dspy.BaseLM (not dspy.LM), so DSPy's
    # callback system routes its calls to on_module_start/end instead of
    # on_lm_start/end. We detect this and route accordingly.

    def on_module_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        is_lm = isinstance(instance, dspy.BaseLM)
        if is_lm:
            # Route BaseLM calls to LM tracking
            self._pending[call_id] = {
                "call_id": call_id,
                "parent_call_id": ACTIVE_CALL_ID.get(),
                "phase": self._phase,
                "model": getattr(instance, "model", str(instance)),
                "messages": _truncate_messages(inputs.get("messages") or inputs.get("prompt", "")),
                "start_time": time.time(),
                "_is_lm": True,
                "_lm_instance": instance,
            }
        else:
            self._pending[call_id] = {
                "call_id": call_id,
                "parent_call_id": ACTIVE_CALL_ID.get(),
                "phase": self._phase,
                "module_type": type(instance).__name__,
                "inputs": _safe_serialize(inputs),
                "start_time": time.time(),
                "_is_lm": False,
            }

    def on_module_end(self, call_id: str, outputs: Any | None, exception: Exception | None = None):
        rec = self._pending.pop(call_id, None)
        if rec is None:
            return

        is_lm = rec.pop("_is_lm", False)
        lm_instance = rec.pop("_lm_instance", None)
        start = rec.pop("start_time")
        end = time.time()
        rec["started_at"] = start
        rec["ended_at"] = end
        rec["duration_ms"] = round((end - start) * 1000, 1)
        rec["success"] = exception is None
        if exception:
            rec["error"] = str(exception)

        if is_lm:
            # Extract usage from the LM's last history entry
            usage = self._extract_usage(lm_instance)
            if usage:
                rec["usage"] = usage
            rec["completions"] = _truncate_completions(outputs)
            self._lm_calls.append(rec)
        else:
            self._module_calls.append(rec)

    # ── Evaluate callbacks ──

    def on_evaluate_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        self._pending[call_id] = {
            "call_id": call_id,
            "phase": self._phase,
            "devset_size": len(getattr(instance, "devset", [])),
            "start_time": time.time(),
        }

    def on_evaluate_end(self, call_id: str, outputs: Any | None, exception: Exception | None = None):
        rec = self._pending.pop(call_id, None)
        if rec is None:
            return
        rec["duration_ms"] = round((time.time() - rec.pop("start_time")) * 1000, 1)
        rec["success"] = exception is None
        if exception:
            rec["error"] = str(exception)

        # Extract score from DSPy's EvaluationResult or float
        score = None
        if outputs is not None:
            if isinstance(outputs, (int, float)):
                score = float(outputs)
            else:
                score = float(outputs) if outputs else None
        rec["score"] = score
        self._evaluations.append(rec)

        if score is not None:
            self._score_trajectory.append({
                "phase": self._phase,
                "score": score,
                "eval_index": len(self._evaluations),
            })

    # ── Usage extraction ──

    def _extract_usage(self, lm_instance: Any) -> dict | None:
        """Extract token usage from an LM instance's last history entry."""
        if lm_instance is None:
            return None
        history = getattr(lm_instance, "history", None)
        if not history:
            return None
        last = history[-1]
        # Handle OpenAI-style response objects (including our _CompletionResponse)
        usage_obj = getattr(last, "usage", None)
        if usage_obj is None and isinstance(last, dict):
            usage_obj = last.get("usage")
        if usage_obj is None:
            return None
        # Convert usage to dict
        usage = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_content_token_count"):
            val = getattr(usage_obj, key, None)
            if val is None and hasattr(usage_obj, "get"):
                val = usage_obj.get(key)
            if val is not None and val != 0:
                usage[key] = val
        return usage if usage else None

    def get_token_stats(self) -> dict:
        """Aggregate token usage across all LM calls."""
        total_prompt = 0
        total_completion = 0
        total_cached = 0
        calls_with_usage = 0

        for call in self._lm_calls:
            usage = call.get("usage")
            if not usage:
                continue
            calls_with_usage += 1
            total_prompt += usage.get("prompt_tokens", 0)
            total_completion += usage.get("completion_tokens", 0)
            total_cached += usage.get("cached_content_token_count", 0)

        cache_hit_rate = (total_cached / max(total_prompt, 1)) * 100 if total_prompt > 0 else 0.0

        return {
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": total_cached,
            "cache_hit_rate": round(cache_hit_rate, 1),
            "calls_with_usage": calls_with_usage,
        }

    # ── Flush to disk ──

    def flush(self, traces_dir: str):
        """Write all captured events to JSONL/JSON files in traces_dir."""
        ensure_dir(traces_dir)

        if self._tool_calls:
            write_jsonl(f"{traces_dir}/tool_calls.jsonl", self._tool_calls)
            log.info(f"  Wrote {len(self._tool_calls)} tool call traces")

        if self._lm_calls:
            write_jsonl(f"{traces_dir}/lm_calls.jsonl", self._lm_calls)
            log.info(f"  Wrote {len(self._lm_calls)} LM call traces")

        if self._evaluations:
            write_jsonl(f"{traces_dir}/evaluations.jsonl", self._evaluations)
            log.info(f"  Wrote {len(self._evaluations)} evaluation traces")

        summary = self._build_summary()
        write_json(f"{traces_dir}/optimization_summary.json", summary)
        log.info(f"  Wrote optimization summary")

    def _build_summary(self) -> dict:
        """Aggregate stats across all captured events."""
        phases = set()
        for calls in (self._tool_calls, self._lm_calls, self._module_calls, self._evaluations):
            for c in calls:
                phases.add(c.get("phase", "UNKNOWN"))

        phase_breakdown = {}
        for phase in sorted(phases):
            phase_breakdown[phase] = {
                "tool_calls": sum(1 for c in self._tool_calls if c.get("phase") == phase),
                "lm_calls": sum(1 for c in self._lm_calls if c.get("phase") == phase),
                "module_calls": sum(1 for c in self._module_calls if c.get("phase") == phase),
                "evaluations": sum(1 for c in self._evaluations if c.get("phase") == phase),
                "errors": sum(
                    1 for calls in (self._tool_calls, self._lm_calls, self._module_calls)
                    for c in calls if c.get("phase") == phase and not c.get("success", True)
                ),
            }

        lm_durations = [c["duration_ms"] for c in self._lm_calls]
        tool_durations = [c["duration_ms"] for c in self._tool_calls]

        return {
            "totals": {
                "tool_calls": len(self._tool_calls),
                "lm_calls": len(self._lm_calls),
                "module_calls": len(self._module_calls),
                "evaluations": len(self._evaluations),
                "errors": sum(
                    1 for calls in (self._tool_calls, self._lm_calls, self._module_calls)
                    for c in calls if not c.get("success", True)
                ),
            },
            "timing": {
                "total_lm_ms": round(sum(lm_durations), 1) if lm_durations else 0,
                "avg_lm_ms": round(sum(lm_durations) / len(lm_durations), 1) if lm_durations else 0,
                "total_tool_ms": round(sum(tool_durations), 1) if tool_durations else 0,
                "avg_tool_ms": round(sum(tool_durations) / len(tool_durations), 1) if tool_durations else 0,
            },
            "phase_breakdown": phase_breakdown,
            "score_trajectory": self._score_trajectory,
            "token_usage": self.get_token_stats(),
        }

    # ── Report generation ──

    def generate_report_section(self) -> str:
        """Generate a markdown section for the compilation report."""
        summary = self._build_summary()
        totals = summary["totals"]
        timing = summary["timing"]

        lines = [
            "## Observability",
            "",
            "### Call Summary",
            "",
            "| Metric | Count |",
            "|--------|-------|",
            f"| LM Calls | {totals['lm_calls']} |",
            f"| Tool Calls | {totals['tool_calls']} |",
            f"| Module Calls | {totals['module_calls']} |",
            f"| Evaluations | {totals['evaluations']} |",
            f"| Errors | {totals['errors']} |",
            "",
            "### Timing",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total LM time | {timing['total_lm_ms']:.0f}ms |",
            f"| Avg LM call | {timing['avg_lm_ms']:.0f}ms |",
            f"| Total Tool time | {timing['total_tool_ms']:.0f}ms |",
            f"| Avg Tool call | {timing['avg_tool_ms']:.0f}ms |",
        ]

        # Phase breakdown
        if summary["phase_breakdown"]:
            lines += [
                "",
                "### Calls by Phase",
                "",
                "| Phase | LM | Tools | Modules | Evals | Errors |",
                "|-------|-----|-------|---------|-------|--------|",
            ]
            for phase, counts in summary["phase_breakdown"].items():
                lines.append(
                    f"| {phase} | {counts['lm_calls']} | {counts['tool_calls']} "
                    f"| {counts['module_calls']} | {counts['evaluations']} | {counts['errors']} |"
                )

        # Token Usage
        token_usage = summary.get("token_usage", {})
        if token_usage.get("total_prompt_tokens", 0) > 0:
            lines += [
                "",
                "### Token Usage",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Prompt tokens | {token_usage['total_prompt_tokens']:,} |",
                f"| Completion tokens | {token_usage['total_completion_tokens']:,} |",
                f"| Cached tokens | {token_usage['total_cached_tokens']:,} |",
                f"| Cache hit rate | {token_usage['cache_hit_rate']:.1f}% |",
            ]

        # Score trajectory
        if self._score_trajectory:
            lines += [
                "",
                "### Score Trajectory",
                "",
                "| # | Phase | Score |",
                "|---|-------|-------|",
            ]
            for entry in self._score_trajectory:
                lines.append(f"| {entry['eval_index']} | {entry['phase']} | {entry['score']:.1f}% |")

        lines += [
            "",
            "*Trace files in `traces/` — `tool_calls.jsonl`, `lm_calls.jsonl`, `evaluations.jsonl`, `optimization_summary.json`*",
        ]

        return "\n".join(lines)


# ── Helpers ──

def _safe_serialize(obj: Any, max_str_len: int = 500) -> Any:
    """Best-effort serialization, truncating long strings."""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj[:max_str_len] + "..." if len(obj) > max_str_len else obj
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v, max_str_len) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(v, max_str_len) for v in obj[:20]]
    return str(obj)[:max_str_len]


def _truncate_messages(messages: Any, max_content_len: int = 300) -> Any:
    """Truncate message content for trace logs."""
    if isinstance(messages, str):
        return messages[:max_content_len] + "..." if len(messages) > max_content_len else messages
    if isinstance(messages, list):
        truncated = []
        for msg in messages[-5:]:  # Keep last 5 messages
            if isinstance(msg, dict):
                t = dict(msg)
                if "content" in t and isinstance(t["content"], str) and len(t["content"]) > max_content_len:
                    t["content"] = t["content"][:max_content_len] + "..."
                truncated.append(t)
            else:
                truncated.append(str(msg)[:max_content_len])
        return truncated
    return _safe_serialize(messages, max_content_len)


def _truncate_completions(outputs: Any, max_len: int = 500) -> Any:
    """Truncate completion outputs for trace logs."""
    if outputs is None:
        return None
    if isinstance(outputs, dict):
        result = {}
        for k, v in outputs.items():
            if isinstance(v, str) and len(v) > max_len:
                result[k] = v[:max_len] + "..."
            elif isinstance(v, list):
                result[k] = [
                    (s[:max_len] + "..." if isinstance(s, str) and len(s) > max_len else _safe_serialize(s, max_len))
                    for s in v[:5]
                ]
            else:
                result[k] = _safe_serialize(v, max_len)
        return result
    return _safe_serialize(outputs, max_len)
