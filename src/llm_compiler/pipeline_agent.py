"""Simple 3-step pipeline agent: CLASSIFY -> DIAGNOSE -> MAP.

No tools, no sandbox, no reactive loop. Pure DSPy ChainOfThought steps.
DSPy BootstrapFewShot can optimize each step's instructions and demos independently.

Target model for student misconception diagnosis:
  Step 1 (CLASSIFY): ACCESS issue (can't recall) vs MISCONCEPTION (wrong understanding)
  Step 2 (DIAGNOSE): Collect all specific misconceptions
  Step 3 (MAP): Map each misconception to source content location
"""

import dspy
import logging

log = logging.getLogger(__name__)


class PipelineAgent(dspy.Module):
    """3-step diagnostic pipeline: CLASSIFY -> DIAGNOSE -> MAP.

    This is the target model that gets optimized. It's intentionally simple —
    3 ChainOfThought calls, no tools. The optimizer improves instructions and
    adds few-shot demonstrations for each step.
    """

    def __init__(self, signature):
        super().__init__()
        self.signature = signature

        self.classify = dspy.ChainOfThought(dspy.Signature(
            "student_response, source_content -> classification: str"
        ).with_instructions(
            "Classify whether the student's response indicates an ACCESS issue "
            "(student cannot recall the material, gaps in knowledge, blank or vague answers) "
            "or a MISCONCEPTION (student has wrong understanding, confuses concepts, "
            "applies wrong mechanisms, states incorrect facts confidently). "
            "Output exactly one of: 'ACCESS' or 'MISCONCEPTION'."
        ))

        self.diagnose = dspy.ChainOfThought(dspy.Signature(
            "student_response, source_content -> misconceptions: str"
        ).with_instructions(
            "Identify ALL misconceptions in the student's response by comparing it "
            "against the source content. For each misconception, describe:\n"
            "- What the student claimed\n"
            "- What is actually correct according to the source\n"
            "- Severity: critical (wrong mechanism/concept), major (wrong detail), minor (imprecise)\n"
            "Format as a numbered list. Be specific — cite what the source says."
        ))

        self.map_to_source = dspy.ChainOfThought(dspy.Signature(
            "misconceptions, source_content -> mapped_misconceptions: str"
        ).with_instructions(
            "For each misconception, find the EXACT section in the source content "
            "that contradicts the student's claim. Provide:\n"
            "- Misconception number\n"
            "- Student's wrong claim\n"
            "- Source quote that provides the correct information\n"
            "- Approximate location in source (e.g., 'paragraph about ACE inhibitors')\n"
            "This mapping enables targeted remediation — the student can be directed "
            "to the specific source material they need to review."
        ))

    def forward(self, **kwargs):
        student_response = kwargs.get("student_response", "")
        source_content = kwargs.get("source_content", "")

        # Step 1: CLASSIFY
        classify_result = self.classify(
            student_response=student_response,
            source_content=source_content,
        )
        classification = classify_result.classification.strip().upper()

        # Normalize classification
        if "ACCESS" in classification:
            classification = "ACCESS"
        else:
            classification = "MISCONCEPTION"

        # If ACCESS, return early
        if classification == "ACCESS":
            return dspy.Prediction(
                classification="ACCESS",
                misconceptions="None — this is an access/recall issue, not a misconception.",
                mapped_misconceptions="N/A — no misconceptions to map.",
            )

        # Step 2: DIAGNOSE
        diagnose_result = self.diagnose(
            student_response=student_response,
            source_content=source_content,
        )
        misconceptions = diagnose_result.misconceptions

        # Step 3: MAP
        map_result = self.map_to_source(
            misconceptions=misconceptions,
            source_content=source_content,
        )
        mapped = map_result.mapped_misconceptions

        return dspy.Prediction(
            classification=classification,
            misconceptions=misconceptions,
            mapped_misconceptions=mapped,
        )
