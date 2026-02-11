"""GEPA adapter using TerminusAdapter pattern: evolve an instruction_prompt string.

Instead of evolving entire program source code via exec(), this adapter:
- Keeps CLASSIFY, HYPOTHESIZE, SYNTHESIZE as fixed dspy.Predict steps
- Uses GEPA to evolve only the instruction_prompt that guides an EXTRACT ToolAgent
- The ToolAgent uses sandbox tools (read_file, run, write_file) for evidence verification

Pipeline per example:
  CLASSIFY     (verify_lm / LOW)    -> triage label           [FIXED]
  HYPOTHESIZE  (deep_lm / HIGH)     -> raw hypotheses          [FIXED]
  EXTRACT      (verify_lm / LOW)    -> verified findings       [GEPA EVOLVES instruction_prompt]
  SYNTHESIZE   (deep_lm / HIGH)     -> diagnostic report       [FIXED]
"""

import json
import logging
import os
import time
from typing import Any, Callable

import dspy

from gepa import EvaluationBatch

from llm_compiler.agent_tools import build_agent_tools
from llm_compiler.diagnostic_agent import _read_workspace_files
from llm_compiler.sandbox import SandboxExecutor
from llm_compiler.tool_agent import ToolAgent
from llm_compiler.trace_db import TraceDB

log = logging.getLogger(__name__)


class ToolAgentGEPAAdapter:
    """GEPA adapter that evolves an instruction_prompt for an EXTRACT ToolAgent.

    Implements the GEPAAdapter protocol:
      - evaluate(batch, candidate, capture_traces) -> EvaluationBatch
      - make_reflective_dataset(candidate, eval_batch, components_to_update) -> dict

    Fixed steps (CLASSIFY, HYPOTHESIZE, SYNTHESIZE) use the same prompts as
    diagnostic_agent.py. Only the EXTRACT step's instruction_prompt is evolved.
    """

    propose_new_texts = None  # Use GEPA's default reflection-based proposer

    def __init__(
        self,
        triage_lm: dspy.BaseLM,
        deep_lm: dspy.BaseLM,
        verify_lm: dspy.BaseLM,
        sandbox: SandboxExecutor,
        tool_specs: list[dict],
        metric_fn: Callable,
        workspace_content: str,
        trace_db: TraceDB | None = None,
    ):
        self.triage_lm = triage_lm
        self.deep_lm = deep_lm
        self.verify_lm = verify_lm
        self.sandbox = sandbox
        self.tool_specs = tool_specs
        self.metric_fn = metric_fn
        self.workspace_content = workspace_content
        self.trace_db = trace_db
        self._iteration = 0

        # Build workspace block for fixed-step signature instructions
        workspace_block = (
            f"=== WORKSPACE FILES (pre-loaded) ===\n\n"
            f"{workspace_content}\n\n"
            f"=== END WORKSPACE FILES ===\n"
        )

        # ── Fixed Step 1: CLASSIFY (same as diagnostic_agent.py:108-129) ──
        triage_instructions = (
            f"You are a diagnostic triage classifier for student learning.\n\n"
            f"{workspace_block}\n\n"
            f"Examine the student's work against the source material.\n\n"
            f"Apply Bloom's taxonomy Level 1 (recall) check on the student's EXISTING work:\n"
            f"- Can the student recall basic facts? (names of structures, organs, molecules)\n"
            f"- Does the student use key terminology correctly or avoid/misuse it?\n"
            f"- Are errors in RECALLING facts (access issue) or INTERPRETING them (misconception)?\n\n"
            f"Your response MUST start with one of: ACCESS | MISCONCEPTION | MIXED\n"
            f"Then explain your Bloom's assessment and reasoning.\n\n"
            f"Classification categories:\n"
            f"- ACCESS: Student cannot access the content — vocabulary gaps, missing prerequisite\n"
            f"  knowledge, cannot recall Level 1 facts from the source material\n"
            f"- MISCONCEPTION: Student accesses content but builds wrong mental models —\n"
            f"  wrong mechanisms, confused concepts, overgeneralizations, incorrect causal chains\n"
            f"- MIXED: Both access barriers AND misconceptions present\n\n"
            f"Be specific about which Bloom's level the student demonstrates for each topic area.\n"
        )
        self.triage = dspy.Predict(dspy.Signature(
            "task_instruction -> triage_result",
            triage_instructions,
        ))

        # ── Fixed Step 2: HYPOTHESIZE (same as diagnostic_agent.py:133-158) ──
        hypothesis_instructions = (
            f"You are a diagnostic reasoning engine for student misconceptions.\n\n"
            f"{workspace_block}\n\n"
            f"Given the triage classification and the student's work, generate a COMPLETE\n"
            f"diagnostic tree of ALL candidate issues. Be exhaustive — find every error.\n\n"
            f"For each hypothesis, provide:\n"
            f"1. STUDENT CLAIM: Exact quote from student.txt\n"
            f"2. SOURCE TRUTH: What doc.txt actually says (cite line numbers, e.g., doc.txt:L19-L21)\n"
            f"3. TYPE: misconception / access_gap / prerequisite_gap / overgeneralization\n"
            f"4. SEVERITY: critical (wrong mechanism) / major (wrong detail) / minor (imprecise language)\n"
            f"5. RELATED TO: Which other hypotheses this connects to (causal chains)\n\n"
            f"CRITICAL: Look for ROOT CAUSES. If misconception A could have caused misconception B,\n"
            f"identify that chain. A student who confuses organ locations may cascade errors\n"
            f"through the entire mechanism they describe.\n\n"
            f"Format each hypothesis as:\n"
            f"## Hypothesis N: [brief title]\n"
            f"- Student claim: \"...\"\n"
            f"- Source truth: ... (doc.txt:L##-L##)\n"
            f"- Type: ...\n"
            f"- Severity: ...\n"
            f"- Related to: Hypothesis M (because...)\n"
        )
        self.hypothesize = dspy.Predict(dspy.Signature(
            "task_instruction, triage_result -> hypotheses",
            hypothesis_instructions,
        ))

        # ── Fixed Step 4: SYNTHESIZE (same as diagnostic_agent.py:186-218) ──
        synthesis_instructions = (
            f"You are a diagnostic synthesis engine producing actionable teacher outputs.\n\n"
            f"{workspace_block}\n\n"
            f"Given verified findings, produce a comprehensive diagnostic report.\n\n"
            f"Your output MUST include ALL of the following sections:\n\n"
            f"## 1. MISCONCEPTIONS IDENTIFIED\n"
            f"For each verified misconception:\n"
            f"- Student's exact claim (quote from student.txt)\n"
            f"- The correction with doc.txt line citations (e.g., doc.txt:L19-L21)\n"
            f"- Severity: critical / major / minor\n"
            f"- Root cause analysis: WHY the student likely made this error\n\n"
            f"## 2. DIAGNOSTIC TREE\n"
            f"- Which misconceptions are causally related\n"
            f"- The ROOT misconception that cascaded into others\n"
            f"- Any access/prerequisite gaps identified\n\n"
            f"## 3. VERIFICATION QUESTIONS\n"
            f"For each misconception, provide a targeted question:\n"
            f"- The question text\n"
            f"- 4 multiple-choice options\n"
            f"- The correct answer with explanation\n\n"
            f"## 4. FLASHCARDS\n"
            f"For each misconception:\n"
            f"- Front: The misconceived concept (phrased as a question)\n"
            f"- Back: The correct understanding with source citation\n\n"
            f"## 5. REMEDIATION STRATEGY\n"
            f"- Priority order for addressing misconceptions (root cause first)\n"
            f"- Which prerequisite to teach first if access gaps exist\n"
            f"- Suggested scaffolding approach\n\n"
            f"EVERY finding must cite evidence using doc.txt:L## or student.txt:L## format.\n"
        )
        self.synthesize_step = dspy.Predict(dspy.Signature(
            "task_instruction, verified_findings -> diagnostic_report",
            synthesis_instructions,
        ))

    def _build_extract_agent(self, instruction_prompt: str) -> ToolAgent:
        """Create a ToolAgent for the EXTRACT step with the GEPA-evolved instruction_prompt."""
        tools = build_agent_tools(self.tool_specs, self.sandbox)

        extract_signature = dspy.Signature(
            "task_instruction, hypotheses -> verified_findings",
            instruction_prompt,
        )

        return ToolAgent(
            signature=extract_signature,
            tools=tools,
            max_iters=10,
        )

    def _clean_sandbox_outputs(self):
        """Clear out/ directory between examples for state isolation."""
        out_dir = os.path.join(self.sandbox.work_dir, "out")
        if os.path.isdir(out_dir):
            for entry in os.listdir(out_dir):
                path = os.path.join(out_dir, entry)
                try:
                    if os.path.isfile(path):
                        os.unlink(path)
                    elif os.path.isdir(path):
                        import shutil
                        shutil.rmtree(path)
                except OSError:
                    pass

    def _run_pipeline(
        self,
        example: dspy.Example,
        extract_agent: ToolAgent,
    ) -> tuple[dspy.Prediction, dict]:
        """Run the 4-step pipeline on a single example.

        Returns (prediction, trajectory_dict) where trajectory_dict captures
        intermediate outputs for the reflective dataset.
        """
        task_instruction = getattr(example, "task_instruction", "")
        trajectory = {"steps": []}

        try:
            # Step 1: CLASSIFY (LOW thinking)
            with dspy.context(lm=self.triage_lm):
                triage_pred = self.triage(task_instruction=task_instruction)
            triage_result = getattr(triage_pred, "triage_result", "UNKNOWN")
            trajectory["steps"].append({
                "step": "classify", "length": len(triage_result),
            })

            # Step 2: HYPOTHESIZE (HIGH thinking)
            with dspy.context(lm=self.deep_lm):
                hyp_pred = self.hypothesize(
                    task_instruction=task_instruction,
                    triage_result=triage_result,
                )
            hypotheses = getattr(hyp_pred, "hypotheses", "")
            trajectory["steps"].append({
                "step": "hypothesize", "length": len(hypotheses),
            })

            # Step 3: EXTRACT (LOW thinking + tools — GEPA-evolved instruction_prompt)
            self._clean_sandbox_outputs()
            with dspy.context(lm=self.verify_lm):
                extract_pred = extract_agent(
                    task_instruction=task_instruction,
                    hypotheses=hypotheses,
                )
            verified_findings = getattr(extract_pred, "verified_findings", "")
            tool_trajectory = getattr(extract_pred, "trajectory", {})
            trajectory["steps"].append({
                "step": "extract",
                "length": len(verified_findings),
                "tool_steps": len([k for k in tool_trajectory if k.startswith("thought_")]),
            })
            trajectory["tool_trace"] = _format_tool_trace(tool_trajectory)

            # Step 4: SYNTHESIZE (HIGH thinking)
            with dspy.context(lm=self.deep_lm):
                synth_pred = self.synthesize_step(
                    task_instruction=task_instruction,
                    verified_findings=verified_findings,
                )
            summary = getattr(synth_pred, "diagnostic_report", "(no output)")
            trajectory["steps"].append({
                "step": "synthesize", "length": len(summary),
            })

            # Store intermediates for reflective dataset
            trajectory["hypotheses"] = hypotheses[:2000]
            trajectory["verified_findings"] = verified_findings[:2000]

        except Exception as e:
            log.warning(f"Pipeline failed for example: {e}", exc_info=True)
            summary = f"(pipeline failed: {e})"
            trajectory["error"] = str(e)

        prediction = dspy.Prediction(trajectory=trajectory, summary=summary)
        return prediction, trajectory

    def evaluate(
        self,
        batch: list,
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        """Run the pipeline on a batch with the candidate's instruction_prompt."""
        self._iteration += 1
        instruction_prompt = candidate.get("instruction_prompt", "")

        if not instruction_prompt:
            log.warning("GEPA candidate has empty instruction_prompt")
            return EvaluationBatch(
                outputs=[None] * len(batch),
                scores=[0.0] * len(batch),
                trajectories="Empty instruction_prompt" if capture_traces else None,
            )

        extract_agent = self._build_extract_agent(instruction_prompt)

        outputs = []
        scores = []
        trajectories = []

        for i, example in enumerate(batch):
            start = time.time()
            log.info(f"GEPA eval [{i+1}/{len(batch)}] iter={self._iteration}")

            prediction, traj = self._run_pipeline(example, extract_agent)
            elapsed = time.time() - start

            # Score
            try:
                score_result = self.metric_fn(example, prediction)
                if hasattr(score_result, "score"):
                    score = float(score_result["score"])
                    feedback = str(getattr(score_result, "feedback", ""))
                elif isinstance(score_result, bool):
                    score = 1.0 if score_result else 0.0
                    feedback = ""
                else:
                    score = float(score_result)
                    feedback = ""
            except Exception as e:
                log.warning(f"Metric failed: {e}")
                score = 0.0
                feedback = f"Metric error: {e}"

            traj["score"] = score
            traj["feedback"] = feedback
            traj["elapsed_s"] = round(elapsed, 1)

            outputs.append(prediction)
            scores.append(score)
            trajectories.append(traj)

            log.info(f"  score={score:.3f} ({elapsed:.1f}s)")

        # Record to trace DB if available
        if self.trace_db:
            self._record_to_trace_db(candidate, scores, trajectories, batch)

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> dict[str, list[dict]]:
        """Build reflective dataset for GEPA's instruction proposer.

        Surfaces per-example: hypotheses, tool trace, verified findings,
        instruction_prompt, and judge feedback. This is what the reflection LM
        uses to propose better instruction_prompt text.
        """
        instruction_prompt = candidate.get("instruction_prompt", "")

        # If trajectories is a string, it's an error message
        if isinstance(eval_batch.trajectories, str):
            return {
                "instruction_prompt": [{
                    "Feedback": eval_batch.trajectories,
                    "Instruction Prompt": instruction_prompt,
                }]
            }

        records = []
        trajs = eval_batch.trajectories or []
        for i, traj in enumerate(trajs):
            if not isinstance(traj, dict):
                continue
            record = {
                "Hypotheses": traj.get("hypotheses", "")[:1500],
                "Tool Trace": traj.get("tool_trace", "")[:2000],
                "Verified Findings": traj.get("verified_findings", "")[:1500],
                "Instruction Prompt": instruction_prompt[:1000],
                "Score": traj.get("score", 0.0),
                "Feedback": traj.get("feedback", "No feedback"),
            }
            records.append(record)

        return {"instruction_prompt": records}

    def _record_to_trace_db(
        self,
        candidate: dict[str, str],
        scores: list[float],
        trajectories: list[dict],
        batch: list,
    ):
        """Write evaluation results to SQLite trace store."""
        instruction = candidate.get("instruction_prompt", "")
        val_score_avg = sum(scores) / len(scores) if scores else None
        proposal_method = "seed" if self._iteration == 1 else "reflective_mutation"

        try:
            candidate_id = self.trace_db.record_candidate(
                iteration=self._iteration,
                source_code=instruction,
                val_score_avg=val_score_avg,
                proposal_method=proposal_method,
            )

            score_records = []
            for i, score in enumerate(scores):
                example_id = _example_id(batch[i]) if i < len(batch) else str(i)
                feedback = trajectories[i].get("feedback") if i < len(trajectories) else None
                output_summary = trajectories[i].get("verified_findings", "")[:2000] if i < len(trajectories) else None
                score_records.append((example_id, score, feedback, output_summary))

            self.trace_db.record_scores_batch(candidate_id, score_records)
        except Exception as e:
            log.warning(f"TraceDB write failed (non-fatal): {e}")


def _format_tool_trace(trajectory: dict) -> str:
    """Format a ToolAgent trajectory dict into a concise string for reflection."""
    if not trajectory:
        return "(no tool trace)"

    lines = []
    idx = 0
    while f"thought_{idx}" in trajectory:
        action = trajectory.get(f"action_{idx}", "")
        observation = trajectory.get(f"observation_{idx}", "")
        if action:
            lines.append(f"Action: {action}")
            if observation:
                obs = str(observation)[:500]
                lines.append(f"  -> {obs}")
        idx += 1

    return "\n".join(lines) if lines else "(no tool calls)"


def _example_id(example) -> str:
    """Generate a stable string identifier for a DSPy Example."""
    if hasattr(example, "id"):
        return str(example.id)
    inputs = {}
    try:
        for k in example.inputs():
            val = getattr(example, k, "")
            inputs[k] = str(val)[:200]
    except Exception:
        inputs = {"raw": str(example)[:200]}
    return str(hash(json.dumps(inputs, sort_keys=True)))
