"""Ripgrep-backed workspace search for grounding checks.

Uses the local rg binary to search workspace files. Primary use cases:
- Overfitting detection: classify terms in evolved prompts as workspace-grounded vs hallucinated
- Example coverage: verify synthetic examples reference real workspace concepts
- Candidate analysis: compare workspace-grounding across GEPA candidates
"""

import logging
import json
import re
import subprocess
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# Locate rg binary — prefer Homebrew, fall back to PATH
_RG_PATHS = ["/opt/homebrew/bin/rg", "/usr/local/bin/rg", "rg"]


def _find_rg() -> str:
    """Find a working rg binary."""
    import shutil
    for path in _RG_PATHS:
        if path == "rg":
            found = shutil.which("rg")
            if found:
                return found
        else:
            try:
                result = subprocess.run(
                    [path, "--version"], capture_output=True, timeout=5,
                )
                if result.returncode == 0:
                    return path
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
    raise FileNotFoundError(
        "ripgrep (rg) not found. Install via: brew install ripgrep"
    )


_rg_bin: str | None = None


def _rg() -> str:
    global _rg_bin
    if _rg_bin is None:
        _rg_bin = _find_rg()
    return _rg_bin


# ── Data classes ──


@dataclass
class SearchMatch:
    """A single ripgrep match."""
    path: str
    line_number: int
    line_text: str
    match_text: str


@dataclass
class TermClassification:
    """Result of classifying terms in an evolved prompt."""
    workspace_grounded: list[str] = field(default_factory=list)
    potentially_hallucinated: list[str] = field(default_factory=list)
    skipped_in_seed: list[str] = field(default_factory=list)
    coverage_ratio: float = 1.0  # grounded / (grounded + hallucinated)


@dataclass
class CoverageReport:
    """How well synthetic examples reference workspace concepts."""
    per_example_scores: list[float] = field(default_factory=list)
    overall_coverage: float = 0.0
    ungrounded_examples: list[int] = field(default_factory=list)


@dataclass
class CandidateAnalysis:
    """Workspace grounding comparison across GEPA candidates."""
    high_score_grounding: float = 0.0
    low_score_grounding: float = 0.0
    high_score_candidates: int = 0
    low_score_candidates: int = 0
    warning: str = ""


# ── Core functions ──


def search_workspace(
    work_dir: str,
    pattern: str,
    *,
    fixed_string: bool = False,
    case_insensitive: bool = True,
    max_results: int = 50,
    file_glob: str | None = None,
) -> list[SearchMatch]:
    """Search workspace files using ripgrep --json.

    Args:
        work_dir: Directory to search.
        pattern: Regex or fixed string to search for.
        fixed_string: Use -F (literal string matching).
        case_insensitive: Use -i.
        max_results: Cap results to avoid huge output.
        file_glob: Optional glob filter (e.g. "*.txt").

    Returns:
        List of SearchMatch objects.
    """
    cmd = [_rg(), "--json", "--max-count", str(max_results)]
    if fixed_string:
        cmd.append("-F")
    if case_insensitive:
        cmd.append("-i")
    if file_glob:
        cmd.extend(["--glob", file_glob])
    cmd.extend([pattern, work_dir])

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30,
        )
    except FileNotFoundError:
        log.warning("ripgrep binary not found")
        return []
    except subprocess.TimeoutExpired:
        log.warning(f"ripgrep timed out searching for: {pattern[:50]}")
        return []

    matches = []
    for line in result.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") != "match":
            continue
        data = obj["data"]
        path = data.get("path", {}).get("text", "")
        line_number = data.get("line_number", 0)
        line_text = data.get("lines", {}).get("text", "").rstrip("\n")
        # Extract first submatch text
        submatches = data.get("submatches", [])
        match_text = submatches[0]["match"]["text"] if submatches else ""
        matches.append(SearchMatch(
            path=path,
            line_number=line_number,
            line_text=line_text,
            match_text=match_text,
        ))

    return matches


def term_exists_in_workspace(work_dir: str, term: str) -> bool:
    """Fast existence check: is this term anywhere in the workspace?

    Uses rg -q -F (quiet, fixed string) for speed.
    """
    cmd = [_rg(), "-q", "-F", "-i", term, work_dir]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def classify_prompt_terms(
    work_dir: str,
    prompt_text: str,
    seed_prompt: str = "",
) -> TermClassification:
    """Classify terms in an evolved prompt as workspace-grounded or hallucinated.

    Extracts significant terms (multi-word phrases, technical terms, numbers+units)
    from prompt_text. Skips terms already present in seed_prompt. For remaining
    terms, checks workspace via ripgrep.

    Args:
        work_dir: Workspace directory to search.
        prompt_text: The evolved/optimized prompt text.
        seed_prompt: Original seed prompt — terms here are expected.

    Returns:
        TermClassification with grounded/hallucinated lists and ratio.
    """
    terms = _extract_significant_terms(prompt_text)

    seed_lower = seed_prompt.lower()
    classification = TermClassification()

    for term in terms:
        if term.lower() in seed_lower:
            classification.skipped_in_seed.append(term)
            continue

        if term_exists_in_workspace(work_dir, term):
            classification.workspace_grounded.append(term)
        else:
            classification.potentially_hallucinated.append(term)

    total = len(classification.workspace_grounded) + len(classification.potentially_hallucinated)
    if total > 0:
        classification.coverage_ratio = len(classification.workspace_grounded) / total
    else:
        classification.coverage_ratio = 1.0  # no novel terms = fine

    return classification


def check_example_coverage(
    work_dir: str,
    examples: list,
    content_field: str = "student_document",
) -> CoverageReport:
    """Check if synthetic examples reference concepts from the workspace.

    For each example, extracts significant terms from the content field
    and checks how many appear in the workspace.

    Args:
        work_dir: Workspace directory.
        examples: List of dspy.Example or dicts.
        content_field: Which field to check for grounding.

    Returns:
        CoverageReport with per-example scores.
    """
    report = CoverageReport()

    for i, ex in enumerate(examples):
        # Extract content from example
        if hasattr(ex, content_field):
            content = str(getattr(ex, content_field, ""))
        elif isinstance(ex, dict):
            content = str(ex.get(content_field, ex.get("input", {}).get(content_field, "")))
        else:
            content = ""

        if not content or len(content) < 20:
            report.per_example_scores.append(0.0)
            report.ungrounded_examples.append(i)
            continue

        terms = _extract_significant_terms(content)
        if not terms:
            report.per_example_scores.append(1.0)  # no significant terms = ok
            continue

        grounded = sum(1 for t in terms if term_exists_in_workspace(work_dir, t))
        score = grounded / len(terms) if terms else 0.0
        report.per_example_scores.append(score)

        if score < 0.3:
            report.ungrounded_examples.append(i)

    if report.per_example_scores:
        report.overall_coverage = (
            sum(report.per_example_scores) / len(report.per_example_scores)
        )

    return report


def analyze_candidates(
    candidates: list[dict],
    work_dir: str,
    scores: list[float] | None = None,
) -> CandidateAnalysis:
    """Compare workspace-grounding of high-scoring vs low-scoring GEPA candidates.

    Args:
        candidates: List of candidate dicts (each has "instruction_prompt").
        work_dir: Workspace directory.
        scores: Parallel list of scores. If None, skips analysis.

    Returns:
        CandidateAnalysis with grounding comparison.
    """
    analysis = CandidateAnalysis()

    if not candidates or not scores or len(candidates) != len(scores):
        analysis.warning = "No candidates or scores to analyze"
        return analysis

    # Split into high/low by median
    sorted_scores = sorted(scores)
    median = sorted_scores[len(sorted_scores) // 2]

    high_groundings = []
    low_groundings = []

    for candidate, score in zip(candidates, scores):
        prompt = candidate.get("instruction_prompt", "")
        if not prompt:
            continue
        terms = _extract_significant_terms(prompt)
        if not terms:
            continue
        grounded = sum(1 for t in terms if term_exists_in_workspace(work_dir, t))
        ratio = grounded / len(terms)

        if score >= median:
            high_groundings.append(ratio)
        else:
            low_groundings.append(ratio)

    analysis.high_score_candidates = len(high_groundings)
    analysis.low_score_candidates = len(low_groundings)

    if high_groundings:
        analysis.high_score_grounding = sum(high_groundings) / len(high_groundings)
    if low_groundings:
        analysis.low_score_grounding = sum(low_groundings) / len(low_groundings)

    if (high_groundings and low_groundings
            and analysis.high_score_grounding < analysis.low_score_grounding - 0.1):
        analysis.warning = (
            f"High-scoring candidates are LESS workspace-grounded "
            f"({analysis.high_score_grounding:.2f}) than low-scoring "
            f"({analysis.low_score_grounding:.2f}) — possible hallucination benefit"
        )

    return analysis


# ── Term extraction ──

# Common English stop words / filler to skip
_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must", "ought",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "through",
    "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "what", "which", "who", "whom", "this", "that", "these",
    "those", "it", "its", "he", "she", "they", "them", "his", "her",
    "their", "we", "you", "your", "our", "my", "me", "i",
    "if", "also", "into", "use", "using", "used", "make", "ensure",
    "provide", "based", "given", "following", "include", "including",
    "specific", "important", "must", "output", "input", "example",
    "section", "step", "format", "field", "value", "content", "text",
})

# Generic prompt/instruction terms to skip
_PROMPT_TERMS = frozenset({
    "instructions", "prompt", "response", "analyze", "analysis",
    "identify", "generate", "evaluate", "assessment", "criteria",
    "detailed", "comprehensive", "accurate", "relevant", "appropriate",
    "json", "markdown", "string", "list", "dict", "array", "object",
})


def _extract_significant_terms(text: str) -> list[str]:
    """Extract significant terms from text that are worth checking against workspace.

    Extracts:
    - Capitalized multi-word phrases (e.g., "Angiotensinogen Converting Enzyme")
    - Technical terms (words with unusual patterns: camelCase, hyphens, digits)
    - Number+unit patterns (e.g., "120mmHg", "3.5mL")
    - Quoted terms

    Skips stop words and common prompt vocabulary.
    """
    terms = set()

    # 1. Quoted strings (single or double)
    for m in re.finditer(r'["\']([^"\']{3,50})["\']', text):
        candidate = m.group(1).strip()
        if len(candidate.split()) <= 5 and not _is_trivial(candidate):
            terms.add(candidate)

    # 2. Capitalized multi-word phrases (2-4 consecutive capitalized words)
    for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b', text):
        phrase = m.group(1)
        if not _is_trivial(phrase):
            terms.add(phrase)

    # 3. ALL-CAPS acronyms (2-6 chars, not common ones)
    common_acronyms = {"JSON", "API", "LLM", "HTML", "HTTP", "URL", "SQL", "CSV", "PDF", "XML"}
    for m in re.finditer(r'\b([A-Z]{2,6})\b', text):
        acr = m.group(1)
        if acr not in common_acronyms:
            terms.add(acr)

    # 4. Technical hyphenated terms
    for m in re.finditer(r'\b([a-zA-Z]+-[a-zA-Z]+(?:-[a-zA-Z]+)*)\b', text):
        term = m.group(1)
        if len(term) > 5 and not _is_trivial(term):
            terms.add(term)

    # 5. Number+unit patterns
    for m in re.finditer(r'\b(\d+\.?\d*\s?[a-zA-Z]{1,10})\b', text):
        terms.add(m.group(1))

    # 6. camelCase or PascalCase words (likely technical)
    for m in re.finditer(r'\b([a-z]+[A-Z][a-zA-Z]+)\b', text):
        terms.add(m.group(1))

    # Filter out trivial terms
    filtered = []
    for t in terms:
        t_stripped = t.strip()
        if len(t_stripped) < 3:
            continue
        if t_stripped.lower() in _STOP_WORDS or t_stripped.lower() in _PROMPT_TERMS:
            continue
        filtered.append(t_stripped)

    return filtered


def _is_trivial(term: str) -> bool:
    """Check if a term is too generic to be worth grounding."""
    words = term.lower().split()
    if all(w in _STOP_WORDS or w in _PROMPT_TERMS for w in words):
        return True
    if len(term) < 3:
        return True
    return False
