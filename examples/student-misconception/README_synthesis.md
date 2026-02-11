Source documents: doc_01_raas.txt through doc_10_electrolytes.txt (~250 lines each, medical education)
Micro-learnings: micro_learnings.md (5-8 per document, keyed by ML-XX-N)
Summaries: summaries.md (one summary per document, keyed by doc_XX)
Output format: JSON with has_misconceptions, correct_facts[] and misconceptions[] arrays
Each correct_fact needs: student_evidence.quote (verbatim), location_hint (lines X-Y), why_correct, material_support
Each misconception needs: student_evidence.quote (verbatim), location_hint (lines X-Y), why_incorrect, correct_concept, material_support, severity, confidence
material_support types: source_document (ref: doc_XX:LN-LM), micro_learning (ref: ML-XX-N), summary (ref: summary:doc_XX)
Input fields: doc_id (e.g. "doc_01_raas.txt"), student_document (student's work text)
IMPORTANT: Generate at least 2 examples per document. Spread evenly across all 10 documents.
Edge cases: access issues (blank/vague), semantically correct paraphrases (should NOT flag), subtle errors