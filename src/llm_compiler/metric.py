"""Scoring strategies for DSPy optimization.

All metrics return bool (pass/fail) or float [0,1].
DSPy MIPROv2 uses these directly during optimization.
"""

import dspy
import json
from typing import Callable


def build_metric(config: dict, sandbox=None) -> Callable:
    """Build a metric function compatible with DSPy's optimizer interface.

    Args:
        config: Metric configuration from task.yaml
        sandbox: SandboxExecutor for custom_script metrics

    Returns:
        A callable: (example, prediction, trace=None) -> bool|float
    """
    metric_type = config["type"]

    if metric_type == "exact_match":
        return _exact_match_metric(config)
    elif metric_type == "llm_judge":
        return _llm_judge_metric(config)
    elif metric_type == "llm_judge_rich":
        return _llm_judge_rich_metric(config)
    elif metric_type == "classify_accuracy":
        return _classify_accuracy_metric(config)
    elif metric_type == "custom_script":
        return _custom_script_metric(config, sandbox)
    elif metric_type == "f1":
        return _f1_metric(config)
    else:
        raise ValueError(f"Unknown metric type: {metric_type}")


def _exact_match_metric(config: dict) -> Callable:
    """Exact string match between prediction and expected output."""
    output_field = config.get("output_field")

    def metric(example, prediction, trace=None):
        if output_field:
            expected = getattr(example, output_field, None)
            predicted = getattr(prediction, output_field, None)
        else:
            # Compare all output fields
            for key in example.keys():
                if key not in (example.inputs() if hasattr(example, 'inputs') else {}):
                    expected = getattr(example, key, None)
                    predicted = getattr(prediction, key, None)
                    if str(expected).strip() != str(predicted).strip():
                        return False
            return True
        return str(expected).strip() == str(predicted).strip()

    return metric


def _llm_judge_metric(config: dict) -> Callable:
    """Use a separate LLM to judge output quality."""
    judge_model_name = config.get("judge_model", "anthropic/claude-sonnet-4-20250514")
    criteria = config.get("criteria", "accuracy, completeness, and correctness")
    threshold = config.get("threshold", 0.7)

    judge_lm = dspy.LM(judge_model_name, max_tokens=500)

    class JudgeSignature(dspy.Signature):
        """Judge the quality of an AI agent's output given the input task and scoring criteria.
        Score from 0.0 (terrible) to 1.0 (perfect)."""
        task_input: str = dspy.InputField(desc="The input that was given to the agent")
        agent_output: str = dspy.InputField(desc="The output produced by the agent")
        criteria: str = dspy.InputField(desc="The criteria to judge against")
        score: float = dspy.OutputField(desc="Score from 0.0 to 1.0")
        reasoning: str = dspy.OutputField(desc="Brief explanation of the score")

    judge = dspy.Predict(JudgeSignature)

    def metric(example, prediction, trace=None):
        try:
            # Collect input and output as strings
            input_str = json.dumps({k: str(getattr(example, k, '') or '') for k in example.inputs()}, indent=2)
            output_keys = [k for k in prediction.keys() if k not in example.inputs() and k != "trajectory"]
            # Fallback: if all prediction keys overlap with inputs, include all non-trajectory keys
            if not output_keys:
                output_keys = [k for k in prediction.keys() if k != "trajectory"]
            output_str = json.dumps({k: str(getattr(prediction, k, '') or '') for k in output_keys}, indent=2)

            with dspy.context(lm=judge_lm):
                result = judge(
                    task_input=input_str,
                    agent_output=output_str,
                    criteria=criteria,
                )
            score = float(result.score)
            return score >= threshold
        except Exception as e:
            # On judge failure, return False
            return False

    return metric


def _llm_judge_rich_metric(config: dict) -> Callable:
    """LLM judge that returns dspy.Prediction with score + feedback.

    Unlike llm_judge (which returns bool), this returns a Prediction object
    so GEPA's make_reflective_dataset() can read the .feedback field to
    feed the reflection LM with specific error analysis.

    The returned metric(example, prediction, trace=None) returns a
    dspy.Prediction with .score (float 0-1) and .feedback (str).
    GEPA checks hasattr(score, 'feedback') and hasattr(score, 'score').
    """
    judge_model_name = config.get("judge_model", "anthropic/claude-sonnet-4-20250514")
    criteria = config.get("criteria", "accuracy, completeness, and correctness")
    threshold = config.get("threshold", 0.7)

    judge_lm = dspy.LM(judge_model_name, max_tokens=1000)

    class RichJudgeSignature(dspy.Signature):
        """Judge the quality of an AI agent's output given the input task and scoring criteria.
        Provide a detailed score and specific feedback about what was correct, incorrect,
        and missing. The feedback should be actionable — explain exactly what errors exist
        and how the output should be improved."""
        task_input: str = dspy.InputField(desc="The input that was given to the agent")
        agent_output: str = dspy.InputField(desc="The output produced by the agent")
        criteria: str = dspy.InputField(desc="The criteria to judge against")
        score: float = dspy.OutputField(desc="Score from 0.0 to 1.0")
        feedback: str = dspy.OutputField(
            desc="Detailed feedback: what was correct, what was wrong, what was missed. "
                 "Be specific about errors and cite evidence."
        )

    judge = dspy.Predict(RichJudgeSignature)

    def metric(example, prediction, trace=None):
        try:
            input_str = json.dumps(
                {k: str(getattr(example, k, '') or '') for k in example.inputs()},
                indent=2,
            )
            output_keys = [
                k for k in prediction.keys()
                if k not in example.inputs() and k != "trajectory"
            ]
            # Fallback: if all prediction keys overlap with inputs, include all non-trajectory keys
            if not output_keys:
                output_keys = [k for k in prediction.keys() if k != "trajectory"]
            output_str = json.dumps(
                {k: str(getattr(prediction, k, '') or '') for k in output_keys},
                indent=2,
            )

            with dspy.context(lm=judge_lm):
                result = judge(
                    task_input=input_str,
                    agent_output=output_str,
                    criteria=criteria,
                )

            score = float(result.score)
            feedback = str(getattr(result, "feedback", ""))

            # Return a Prediction so GEPA can read .score and .feedback
            return dspy.Prediction(score=score, feedback=feedback)
        except Exception as e:
            return dspy.Prediction(score=0.0, feedback=f"Judge failed: {e}")

    return metric


def _f1_metric(config: dict) -> Callable:
    """Token-level F1 score between prediction and expected."""
    threshold = config.get("threshold", 0.7)
    output_field = config.get("output_field")

    def metric(example, prediction, trace=None):
        if output_field:
            expected = str(getattr(example, output_field, ""))
            predicted = str(getattr(prediction, output_field, ""))
        else:
            expected = str(example)
            predicted = str(prediction)

        expected_tokens = set(expected.lower().split())
        predicted_tokens = set(predicted.lower().split())

        if not expected_tokens or not predicted_tokens:
            return expected_tokens == predicted_tokens

        intersection = expected_tokens & predicted_tokens
        precision = len(intersection) / len(predicted_tokens) if predicted_tokens else 0
        recall = len(intersection) / len(expected_tokens) if expected_tokens else 0

        if precision + recall == 0:
            return False

        f1 = 2 * precision * recall / (precision + recall)
        return f1 >= threshold

    return metric


def _classify_accuracy_metric(config: dict) -> Callable:
    """Classification accuracy metric for the CLASSIFY stage.

    Compares predicted classification_json against expected.
    Scores based on:
    - JSON validity (0.0 if invalid)
    - Per-claim classification type accuracy (correct, misconception, access_issue, not_covered)
    - Summary counts accuracy
    """
    threshold = config.get("threshold", 0.7)

    def metric(example, prediction, trace=None):
        try:
            predicted_raw = getattr(prediction, "classification_json", None) or ""
            expected_raw = getattr(example, "classification_json", None) or ""

            if not predicted_raw or predicted_raw == "(failed)":
                return False

            # Parse JSON
            try:
                predicted = json.loads(predicted_raw) if isinstance(predicted_raw, str) else predicted_raw
            except json.JSONDecodeError:
                return False

            # Validate structure
            if not isinstance(predicted, dict) or "classifications" not in predicted:
                return False

            classifications = predicted.get("classifications", [])
            if not isinstance(classifications, list):
                return False

            # Check each classification has required fields
            valid_types = {"correct", "misconception", "access_issue", "not_covered"}
            valid = 0
            for c in classifications:
                if not isinstance(c, dict):
                    continue
                has_required = all(k in c for k in ["id", "type", "student_evidence"])
                type_valid = c.get("type", "") in valid_types
                has_quote = isinstance(c.get("student_evidence"), dict) and c["student_evidence"].get("quote")
                if has_required and type_valid and has_quote:
                    valid += 1

            if not classifications:
                # If expected also has no classifications, that's fine
                if not expected_raw:
                    return True
                return False

            score = valid / len(classifications) if classifications else 0.0

            # If we have expected output, compare types
            if expected_raw:
                try:
                    expected = json.loads(expected_raw) if isinstance(expected_raw, str) else expected_raw
                    expected_types = {
                        c.get("id"): c.get("type")
                        for c in expected.get("classifications", [])
                        if isinstance(c, dict)
                    }
                    if expected_types:
                        correct = 0
                        total = 0
                        for c in classifications:
                            cid = c.get("id")
                            if cid in expected_types:
                                total += 1
                                if c.get("type") == expected_types[cid]:
                                    correct += 1
                        if total > 0:
                            score = correct / total
                except (json.JSONDecodeError, TypeError):
                    pass

            return score >= threshold
        except Exception:
            return False

    return metric


def _custom_script_metric(config: dict, sandbox) -> Callable:
    """Run user's scoring script in sandbox."""
    script_path = config["script"]

    def metric(example, prediction, trace=None):
        if sandbox is None:
            raise RuntimeError("Custom script metric requires a sandbox")

        input_str = json.dumps({k: str(getattr(example, k, '')) for k in example.inputs()})
        output_keys = [k for k in prediction.keys() if k not in example.inputs()]
        output_str = json.dumps({k: str(getattr(prediction, k, '')) for k in output_keys})

        code = f"""
import json, sys
sys.path.insert(0, '.')
from {script_path.replace('.py', '').replace('/', '.')} import score
result = score({input_str!r}, {output_str!r})
print(float(result))
"""
        result = sandbox.execute(code)
        if result.exit_code != 0:
            return False
        try:
            return float(result.stdout.strip()) >= 0.7
        except ValueError:
            return False

    return metric
