"""Tree-sitter based Python code validation.

Validates LLM-generated Python code before sandbox execution. Catches
syntax errors, missing print(json.dumps(...)), disallowed imports, and
structural issues in milliseconds — saving sandbox round-trips.
"""

import logging
from dataclasses import dataclass, field

import tree_sitter_python as tspython
from tree_sitter import Language, Parser

log = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

# Stdlib modules safe for generator code
STDLIB_WHITELIST = frozenset({
    "json", "random", "math", "string", "re", "os", "sys",
    "collections", "itertools", "functools", "copy", "datetime",
    "hashlib", "uuid", "textwrap", "io", "csv", "pathlib",
    "typing", "dataclasses", "enum", "abc", "contextlib",
})


# ── Data classes ──


@dataclass
class ParseResult:
    """Result of parsing Python source."""
    tree: object  # tree_sitter.Tree
    has_errors: bool
    error_nodes: list[dict] = field(default_factory=list)
    source: str = ""


@dataclass
class ValidationIssue:
    """A structural problem found in generated code."""
    severity: str  # "error" or "warning"
    message: str
    line: int = 0
    column: int = 0


@dataclass
class ValidationResult:
    """Result of validating generator code."""
    is_valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)


@dataclass
class ComplexityMetrics:
    """Structural complexity of Python code."""
    function_count: int = 0
    class_count: int = 0
    max_nesting_depth: int = 0
    import_count: int = 0
    line_count: int = 0


@dataclass
class DspyValidationResult:
    """Result of validating a DSPy module source."""
    is_valid: bool
    has_module_class: bool = False
    has_forward_method: bool = False
    has_bare_exec: bool = False
    issues: list[ValidationIssue] = field(default_factory=list)


# ── Core functions ──


def parse_python(source: str) -> ParseResult:
    """Parse Python source into a tree-sitter AST.

    Args:
        source: Python source code.

    Returns:
        ParseResult with tree and any syntax errors.
    """
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(bytes(source, "utf-8"))

    error_nodes = []
    _collect_errors(tree.root_node, error_nodes)

    return ParseResult(
        tree=tree,
        has_errors=len(error_nodes) > 0,
        error_nodes=error_nodes,
        source=source,
    )


def validate_generator_code(source: str) -> ValidationResult:
    """Validate LLM-generated generator code before sandbox execution.

    Checks:
    1. No syntax errors
    2. Has print(json.dumps(...)) or equivalent output
    3. Only stdlib imports (from whitelist)
    4. Has executable code (not just function/class defs)
    5. No while True without break/return

    Args:
        source: Python source code.

    Returns:
        ValidationResult with is_valid and list of issues.
    """
    issues = []

    # 1. Parse and check syntax
    parsed = parse_python(source)
    if parsed.has_errors:
        for err in parsed.error_nodes:
            issues.append(ValidationIssue(
                severity="error",
                message=f"Syntax error: {err.get('text', 'unknown')}",
                line=err.get("start_row", 0) + 1,
                column=err.get("start_col", 0),
            ))
        return ValidationResult(is_valid=False, issues=issues)

    root = parsed.tree.root_node

    # 2. Check for print(json.dumps(...)) or print(...) with json
    has_json_output = _has_json_output(root, source)
    if not has_json_output:
        issues.append(ValidationIssue(
            severity="error",
            message="Missing print(json.dumps(...)) — generator must print JSON to stdout",
        ))

    # 3. Check imports
    disallowed = _check_imports(root, source)
    for mod in disallowed:
        issues.append(ValidationIssue(
            severity="error",
            message=f"Disallowed import: '{mod}' — only stdlib modules allowed",
        ))

    # 4. Has executable code (not just defs)
    has_executable = _has_executable_code(root)
    if not has_executable:
        issues.append(ValidationIssue(
            severity="warning",
            message="No top-level executable code found (only function/class definitions)",
        ))

    # 5. Infinite loops
    infinite_loops = _find_infinite_loops(root, source)
    for loop_info in infinite_loops:
        issues.append(ValidationIssue(
            severity="warning",
            message="while True loop without break/return — potential infinite loop",
            line=loop_info.get("line", 0),
        ))

    has_errors = any(i.severity == "error" for i in issues)
    return ValidationResult(is_valid=not has_errors, issues=issues)


def compute_complexity(source: str) -> ComplexityMetrics:
    """Compute structural complexity metrics for Python source.

    Args:
        source: Python source code.

    Returns:
        ComplexityMetrics with counts and depth.
    """
    parsed = parse_python(source)
    if parsed.has_errors:
        return ComplexityMetrics(line_count=source.count("\n") + 1)

    root = parsed.tree.root_node
    metrics = ComplexityMetrics()
    metrics.line_count = source.count("\n") + 1

    # Count functions, classes, imports
    _count_nodes(root, metrics)

    # Max nesting depth
    metrics.max_nesting_depth = _max_depth(root, 0)

    return metrics


def validate_dspy_module(source: str) -> DspyValidationResult:
    """Validate a DSPy module source (for GEPA program validation).

    Checks:
    - Has a class inheriting from dspy.Module
    - Has a forward() method
    - No bare exec/eval calls

    Args:
        source: Python source code.

    Returns:
        DspyValidationResult.
    """
    issues = []
    parsed = parse_python(source)

    if parsed.has_errors:
        for err in parsed.error_nodes:
            issues.append(ValidationIssue(
                severity="error",
                message=f"Syntax error: {err.get('text', 'unknown')}",
                line=err.get("start_row", 0) + 1,
            ))
        return DspyValidationResult(is_valid=False, issues=issues)

    root = parsed.tree.root_node
    has_module = False
    has_forward = False
    has_exec = False

    for node in _walk(root):
        # Check for class inheriting dspy.Module
        if node.type == "class_definition":
            bases = node.child_by_field_name("superclasses")
            if bases:
                bases_text = _node_text(bases, source)
                if "dspy.Module" in bases_text or "Module" in bases_text:
                    has_module = True
                    # Check for forward method inside this class
                    for child in _walk(node):
                        if child.type == "function_definition":
                            name_node = child.child_by_field_name("name")
                            if name_node and _node_text(name_node, source) == "forward":
                                has_forward = True

        # Check for bare exec/eval
        if node.type == "call":
            func = node.child_by_field_name("function")
            if func:
                func_text = _node_text(func, source)
                if func_text in ("exec", "eval"):
                    has_exec = True

    if not has_module:
        issues.append(ValidationIssue(
            severity="error",
            message="No class inheriting from dspy.Module found",
        ))
    if not has_forward:
        issues.append(ValidationIssue(
            severity="error",
            message="No forward() method found in dspy.Module subclass",
        ))
    if has_exec:
        issues.append(ValidationIssue(
            severity="warning",
            message="Bare exec/eval call found — potential security risk",
        ))

    is_valid = has_module and has_forward and not any(i.severity == "error" for i in issues)
    return DspyValidationResult(
        is_valid=is_valid,
        has_module_class=has_module,
        has_forward_method=has_forward,
        has_bare_exec=has_exec,
        issues=issues,
    )


# ── Internal helpers ──


def _collect_errors(node, errors: list[dict]):
    """Recursively collect ERROR and MISSING nodes."""
    if node.type == "ERROR" or node.is_missing:
        errors.append({
            "type": node.type,
            "start_row": node.start_point[0],
            "start_col": node.start_point[1],
            "end_row": node.end_point[0],
            "end_col": node.end_point[1],
            "text": node.text.decode("utf-8", errors="replace")[:100] if node.text else "",
        })
    for child in node.children:
        _collect_errors(child, errors)


def _walk(node):
    """Yield all nodes in the tree (depth-first)."""
    yield node
    for child in node.children:
        yield from _walk(child)


def _node_text(node, source: str) -> str:
    """Get the source text for a node."""
    return source[node.start_byte:node.end_byte]


def _has_json_output(root, source: str) -> bool:
    """Check if code has print(json.dumps(...)) or similar JSON output."""
    for node in _walk(root):
        if node.type != "call":
            continue
        func = node.child_by_field_name("function")
        if not func:
            continue
        func_text = _node_text(func, source)

        if func_text == "print":
            # Check if any argument involves json.dumps
            args = node.child_by_field_name("arguments")
            if args:
                args_text = _node_text(args, source)
                if "json.dumps" in args_text:
                    return True
                # Also accept print(json_string) pattern where json_string = json.dumps(...)
                if "json" in args_text.lower():
                    return True

    # Fallback: check raw source for the pattern
    if "print(json.dumps(" in source or "print(json.dumps (" in source:
        return True
    # Also accept sys.stdout.write(json.dumps(...))
    if "sys.stdout.write(json.dumps(" in source:
        return True

    return False


def _check_imports(root, source: str) -> list[str]:
    """Return list of disallowed import module names."""
    disallowed = []

    for node in _walk(root):
        if node.type == "import_statement":
            # import foo, bar
            for child in node.children:
                if child.type == "dotted_name":
                    mod = _node_text(child, source).split(".")[0]
                    if mod not in STDLIB_WHITELIST:
                        disallowed.append(mod)
                elif child.type == "aliased_import":
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        mod = _node_text(name_node, source).split(".")[0]
                        if mod not in STDLIB_WHITELIST:
                            disallowed.append(mod)

        elif node.type == "import_from_statement":
            # from foo import bar
            module_node = node.child_by_field_name("module_name")
            if module_node:
                mod = _node_text(module_node, source).split(".")[0]
                if mod not in STDLIB_WHITELIST:
                    disallowed.append(mod)

    return disallowed


def _has_executable_code(root) -> bool:
    """Check if there's top-level executable code (not just definitions)."""
    for child in root.children:
        if child.type in (
            "expression_statement", "print_statement", "if_statement",
            "for_statement", "while_statement", "try_statement",
            "with_statement", "assignment", "augmented_assignment",
        ):
            return True
    return False


def _find_infinite_loops(root, source: str) -> list[dict]:
    """Find while True loops without break/return."""
    results = []

    for node in _walk(root):
        if node.type != "while_statement":
            continue
        condition = node.child_by_field_name("condition")
        if not condition:
            continue
        cond_text = _node_text(condition, source).strip()
        if cond_text != "True":
            continue

        # Check body for break/return
        has_exit = False
        for child in _walk(node):
            if child.type in ("break_statement", "return_statement"):
                has_exit = True
                break

        if not has_exit:
            results.append({
                "line": node.start_point[0] + 1,
                "column": node.start_point[1],
            })

    return results


def _count_nodes(root, metrics: ComplexityMetrics):
    """Count functions, classes, and imports in the tree."""
    for node in _walk(root):
        if node.type == "function_definition":
            metrics.function_count += 1
        elif node.type == "class_definition":
            metrics.class_count += 1
        elif node.type in ("import_statement", "import_from_statement"):
            metrics.import_count += 1


def _max_depth(node, current_depth: int) -> int:
    """Calculate max nesting depth of control flow."""
    nesting_types = {
        "if_statement", "for_statement", "while_statement",
        "try_statement", "with_statement", "function_definition",
        "class_definition",
    }
    depth = current_depth
    if node.type in nesting_types:
        depth += 1
    max_child_depth = depth
    for child in node.children:
        child_depth = _max_depth(child, depth)
        max_child_depth = max(max_child_depth, child_depth)
    return max_child_depth
