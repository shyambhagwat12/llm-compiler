"""DiagnosticPipeline — multi-step diagnostic reasoning with tiered thinking.

Implements the hybrid bookend pattern for student misconception diagnosis:

  TRIAGE       (thinking=LOW)   Classify errors as ACCESS vs MISCONCEPTION
  HYPOTHESIZE  (thinking=HIGH)  Generate diagnostic tree of candidate issues
  VERIFY       (thinking=LOW)   Cross-check each hypothesis against evidence
  SYNTHESIZE   (thinking=HIGH)  Produce misconceptions, questions, flashcards

Each step is a dspy.Predict call routed to a Gemini LM with the appropriate
thinking level. The orchestration is Python (no LLM routing needed).

Compatible with BootstrapFewShot — forward() returns dspy.Prediction and
each Predict call is traced independently for demo collection.

Typical per-sample: 4 LLM calls, ~45s total (2x LOW ~3s + 2x HIGH ~20s).
Compared to reactive agent: 15 LLM calls, ~180s.
Compared to DirectCallAgent: 1 LLM call, ~25s (but misses exhaustive diagnosis).
"""

import logging
import os

import dspy

from llm_compiler.sandbox import SandboxExecutor

log = logging.getLogger(__name__)


def _read_workspace_files(work_dir: str, max_file_size: int = 50_000) -> str:
    """Read all files in workspace and format as numbered-line context."""
    parts = []
    for entry in sorted(os.listdir(work_dir)):
        path = os.path.join(work_dir, entry)
        if not os.path.isfile(path):
            continue
        if entry.startswith('.') or entry.endswith('.pyc'):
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


class DiagnosticPipeline(dspy.Module):
    """Multi-step diagnostic agent with tiered thinking levels.

    Uses the hybrid bookend pattern:
    - TRIAGE + VERIFY: thinking=LOW (fast, pattern matching)
    - HYPOTHESIZE + SYNTHESIZE: thinking=HIGH (deep analytical reasoning)

    Workspace files are embedded in each step's instructions for Gemini
    implicit caching. Each step sees the full context.

    Args:
        signature: DSPy signature (must have summary output field)
        sandbox: SandboxExecutor (workspace files read from work_dir)
        model_name: Gemini model name (e.g., "gemini-3-flash-preview")
        api_key: Optional API key (defaults to GEMINI_API_KEY env var)
    """

    def __init__(self, signature, sandbox: SandboxExecutor,
                 model_name: str, api_key: str | None = None):
        super().__init__()

        self.signature = (
            dspy.Signature(signature) if isinstance(signature, str) else signature
        )

        # Read workspace once
        workspace_content = _read_workspace_files(sandbox.work_dir)
        log.info(f"DiagnosticPipeline: embedded {len(workspace_content):,} chars of workspace context")

        workspace_block = (
            f"=== WORKSPACE FILES (pre-loaded) ===\n\n"
            f"{workspace_content}\n\n"
            f"=== END WORKSPACE FILES ===\n"
        )

        # Create LMs with different thinking levels
        from llm_compiler.gemini_lm import create_gemini_lm

        self._triage_lm = create_gemini_lm(
            model=model_name, thinking_level="low",
            max_tokens=4096, api_key=api_key,
        )
        self._deep_lm = create_gemini_lm(
            model=model_name, thinking_level="high",
            max_tokens=16384, api_key=api_key,
        )
        self._verify_lm = create_gemini_lm(
            model=model_name, thinking_level="low",
            max_tokens=8192, api_key=api_key,
        )

        log.info("DiagnosticPipeline: 3 LMs created (triage=LOW, deep=HIGH, verify=LOW)")

        # ── Step 1: TRIAGE ──
        # Fast classification: is the student's error an access issue or misconception?
        # Uses Bloom's Level 1 check on existing student work (no new questions needed).
        # Single output field for Gemini adapter reliability.
        triage_instructions = (
            f"You are a diagnostic triage classifier for student learning.\n\n"
            f"{workspace_block}\n\n"
            f"Examine the student's work in student.txt against the source material in doc.txt.\n\n"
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

        # ── Step 2: HYPOTHESIZE ──
        # Deep reasoning: generate exhaustive diagnostic tree of all candidate issues.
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

        # ── Step 3: VERIFY ──
        # Fast parallel check: confirm or reject each hypothesis against evidence.
        verify_instructions = (
            f"You are an evidence verification engine. Be precise and skeptical.\n\n"
            f"{workspace_block}\n\n"
            f"For each hypothesis, verify against the source material:\n\n"
            f"1. Find the EXACT lines in doc.txt that confirm or deny this hypothesis\n"
            f"2. Re-read the student's claim in student.txt — is it truly wrong or just imprecise?\n"
            f"3. Check for false positives: the student might actually be correct\n"
            f"4. Verify causal links: does hypothesis A truly cause hypothesis B?\n"
            f"5. Check if any hypotheses are actually the SAME underlying error stated differently\n\n"
            f"For each hypothesis output:\n"
            f"- VERDICT: VERIFIED (confirmed misconception) / REJECTED (student is actually correct\n"
            f"  or issue is too minor) / REFINED (partially correct, needs restatement)\n"
            f"- EVIDENCE: Exact doc.txt line citations (e.g., doc.txt:L19-L21)\n"
            f"- STUDENT QUOTE: Exact quote from student.txt with line reference\n"
            f"- If REFINED: state the actual issue clearly\n"
            f"- CORRECTION: The accurate fact from the source\n"
        )
        self.verify = dspy.Predict(dspy.Signature(
            "task_instruction, hypotheses -> verified_findings",
            verify_instructions,
        ))

        # ── Step 4: SYNTHESIZE ──
        # Deep reasoning: produce final diagnostic output with remediation materials.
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

    def forward(self, **input_args):
        """Run the 4-step diagnostic pipeline.

        Returns dspy.Prediction with 'summary' and 'trajectory' fields.
        Compatible with BootstrapFewShot optimization.
        """
        task_instruction = input_args.get("task_instruction", "")
        trajectory = {"mode": "diagnostic", "steps": []}
        summary = "(diagnostic pipeline did not complete)"

        try:
            # ── Step 1: TRIAGE (thinking=LOW, ~3s) ──
            log.info("DiagnosticPipeline: Step 1/4 — TRIAGE (thinking=LOW)")
            with dspy.context(lm=self._triage_lm):
                triage_pred = self.triage(task_instruction=task_instruction)

            triage_result = getattr(triage_pred, "triage_result", "UNKNOWN")

            # Parse classification from the single output field
            classification = "UNKNOWN"
            for label in ["MIXED", "ACCESS", "MISCONCEPTION"]:
                if label in triage_result.upper()[:50]:
                    classification = label
                    break

            trajectory["steps"].append({
                "step": "triage",
                "classification": classification,
                "triage_preview": triage_result[:200],
            })
            log.info(f"  -> {classification} | {triage_result[:100]}")

            triage_summary = triage_result

            # ── Step 2: HYPOTHESIZE (thinking=HIGH, ~20s) ──
            log.info("DiagnosticPipeline: Step 2/4 — HYPOTHESIZE (thinking=HIGH)")
            with dspy.context(lm=self._deep_lm):
                hyp_pred = self.hypothesize(
                    task_instruction=task_instruction,
                    triage_result=triage_summary,
                )

            hypotheses = getattr(hyp_pred, "hypotheses", "")
            h_count = hypotheses.lower().count("hypothesis")
            trajectory["steps"].append({
                "step": "hypothesize",
                "hypothesis_count": h_count,
                "length": len(hypotheses),
            })
            log.info(f"  -> {h_count} hypotheses ({len(hypotheses)} chars)")

            # ── Step 3: VERIFY (thinking=LOW, ~5s) ──
            log.info("DiagnosticPipeline: Step 3/4 — VERIFY (thinking=LOW)")
            with dspy.context(lm=self._verify_lm):
                verify_pred = self.verify(
                    task_instruction=task_instruction,
                    hypotheses=hypotheses,
                )

            verified = getattr(verify_pred, "verified_findings", "")
            v_count = verified.lower().count("verified")
            r_count = verified.lower().count("rejected")
            trajectory["steps"].append({
                "step": "verify",
                "verified_count": v_count,
                "rejected_count": r_count,
                "length": len(verified),
            })
            log.info(f"  -> {v_count} verified, {r_count} rejected ({len(verified)} chars)")

            # ── Step 4: SYNTHESIZE (thinking=HIGH, ~20s) ──
            log.info("DiagnosticPipeline: Step 4/4 — SYNTHESIZE (thinking=HIGH)")
            with dspy.context(lm=self._deep_lm):
                synth_pred = self.synthesize_step(
                    task_instruction=task_instruction,
                    verified_findings=verified,
                )

            # Map diagnostic_report back to summary for signature compatibility
            summary = getattr(synth_pred, "diagnostic_report", "(no output)")
            trajectory["steps"].append({
                "step": "synthesize",
                "length": len(summary),
            })
            log.info(f"  -> Synthesis complete ({len(summary)} chars)")

        except Exception as e:
            log.warning(f"DiagnosticPipeline failed: {e}", exc_info=True)
            summary = f"(diagnostic pipeline failed: {e})"
            trajectory["error"] = str(e)

        # Build output matching original signature fields
        output = {}
        for key in self.signature.output_fields:
            if key == "summary":
                output[key] = summary
            else:
                output[key] = "(not produced by diagnostic pipeline)"

        if not output:
            output["summary"] = summary

        return dspy.Prediction(trajectory=trajectory, **output)
