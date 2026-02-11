# Misconception Detection Rules (Cross-Domain)

## What counts as a misconception
- A factual error contradicted by the source material
- A confused mechanism, process, or legal rule
- A partially correct statement with a critical detail wrong
- Applying a correct concept to the wrong context
- Confusing similar but distinct terms or processes

## Severity levels
- **critical**: Gets the concept fundamentally wrong (wrong organ/rule/formula/process)
- **major**: Correct concept, wrong detail (wrong location, wrong exception, wrong step)
- **minor**: Imprecise language that could lead to confusion on an exam

## Domain-specific notes
- **Medical**: Wrong organ, wrong enzyme, wrong receptor, wrong mechanism of action
- **Legal**: Wrong rule, wrong exception, confused defense, wrong remedy
- **Math**: Wrong rule applied, missing chain rule, computational error from conceptual gap
- **K-12 Science**: Wrong organelle, confused processes, common textbook misconceptions

## Output requirements
- Always cite evidence from the relevant doc file by line range (e.g., doc_legal.txt:L15-L18)
- Include the student's exact claim from the relevant student file
- Provide the corrected fact with source citation
- Every misconception MUST have a corresponding source citation
