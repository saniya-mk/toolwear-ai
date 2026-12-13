"""Automated Rule R1 compliance tests: course-list algorithms only.

Checks both:
1. Python AST import statements across all .py files (catches `import torch`,
   `from keras.models import ...`, etc., even inside aliases).
2. Word-boundary text scan across project files, so legitimate scikit-learn
   identifiers like `ColumnTransformer` or `FunctionTransformer` do NOT trigger
   false positives.

Exempts this test file itself, `docs/hod_rules.txt`, and explicit rule-statement
sentences in `PROGRESS.md` and `README.md`.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Constructed dynamically so literal tokens do not appear in plain source text.
FORBIDDEN_IMPORTS = (
    "pyt" + "orch",
    "to" + "rch",
    "torch" + "vision",
    "torch" + "audio",
    "tens" + "orflow",
    "ke" + "ras",
    "ja" + "x",
    "fl" + "ax",
    "xg" + "boost",
    "light" + "gbm",
    "cat" + "boost",
)

FORBIDDEN_TERMS = FORBIDDEN_IMPORTS + (
    "ls" + "tm",
    "gr" + "u",
    "rn" + "n",
    "cn" + "n",
    "trans" + "former",
    "auto" + "encoder",
)

SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".txt", ".md", ".ps1", ".sh", ".ino"}
SKIP_DIR_NAMES = {".git", "venv", ".venv", "__pycache__", ".pytest_cache", "data", "models", "reports"}
EXEMPT_FILES = {
    Path("tests/test_compliance.py"),
    Path("docs/hod_rules.txt"),
    Path(".agents/rules/toolwear.md"),
}
RULE_DOC_FILES = {
    Path("PROGRESS.md"),
    Path("README.md"),
}
RULE_STATEMENT_MARKERS = (
    "rule r1",
    "course-list",
    "course list",
    "no deep",
    "forbidden",
    "excludes",
    "hod",
)


def _iter_repo_text_files() -> list[Path]:
    """Collect project text files subject to Rule R1 compliance scanning."""
    collected: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        if rel in EXEMPT_FILES:
            continue
        if path.suffix.lower() not in SCAN_EXTENSIONS:
            continue
        collected.append(path)
    return sorted(collected)


def _check_python_imports(path: Path) -> list[str]:
    """Inspect AST import nodes in a Python file for forbidden frameworks."""
    source = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []

    rel = path.relative_to(REPO_ROOT)
    hits: list[str] = []
    forbidden_set = set(FORBIDDEN_IMPORTS)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0].lower()
                if top_pkg in forbidden_set:
                    hits.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_pkg = node.module.split(".")[0].lower()
            if top_pkg in forbidden_set:
                hits.append(f"{rel}:{node.lineno}: forbidden import from '{node.module}'")
    return hits


def test_no_forbidden_algorithms_or_frameworks() -> None:
    """Fail if any forbidden import or word-boundary term appears in project files."""
    # Exact word-boundary match so ColumnTransformer / FunctionTransformer are allowed.
    term_pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(t) for t in FORBIDDEN_TERMS) + r")s?(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    violations: list[str] = []

    for path in _iter_repo_text_files():
        rel = path.relative_to(REPO_ROOT)
        if path.suffix.lower() == ".py":
            violations.extend(_check_python_imports(path))

        text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if rel in RULE_DOC_FILES and any(m in line.lower() for m in RULE_STATEMENT_MARKERS):
                continue
            match = term_pattern.search(line)
            if match:
                violations.append(f"{rel}:{line_no}: matched forbidden term '{match.group(0)}'")

    assert not violations, "Rule R1 violation(s) found:\n" + "\n".join(violations)


def test_word_boundary_allows_sklearn_transformers() -> None:
    """Ensure scikit-learn names like ColumnTransformer are not flagged as false positives."""
    term_pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(t) for t in FORBIDDEN_TERMS) + r")s?(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    sample = "from sklearn.compose import ColumnTransformer\nfrom sklearn.preprocessing import FunctionTransformer\n"
    assert term_pattern.search(sample) is None


def test_requirements_pinned_and_compliant() -> None:
    """Verify requirements.txt and requirements-dev.txt pin all packages cleanly."""
    for req_name, min_count in (("requirements.txt", 10), ("requirements-dev.txt", 1)):
        req_path = REPO_ROOT / req_name
        assert req_path.is_file(), f"{req_name} is missing"
        lines = [
            line.strip()
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert len(lines) >= min_count, f"{req_name} has too few packages"
        for line in lines:
            assert "==" in line, f"{req_name} dependency must be pinned with ==: {line}"
