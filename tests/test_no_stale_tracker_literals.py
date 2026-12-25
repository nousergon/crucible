"""No hardcoded tracker issue number in `crucible/` or `tests/`: a literal goes stale when its phase
closes, so failure text must take its pointer from `crucible.gate.PHASES`.

Every string outside a docstring counts, not just those in a `pytest.fail` or `raise`, because
text can reach a message through a helper, a constant or an f-string. Docstrings and comments are
exempt because they never reach one. A file that does not parse is a finding.

This lives outside `tests/acceptance/` because pull requests only collect that directory and
never run it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Production code and every test, `tests/acceptance/` included.
SCAN_ROOTS = (REPO_ROOT / "crucible", REPO_ROOT / "tests")

#: This file must contain the pattern to test it. One path, compared by equality, not a list that
#: could grow.
SELF = Path(__file__).resolve()

_IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"}

#: The full prefix is required so an unrelated `I` plus digits (an S3 key fragment, say) does not
#: match.
_ISSUE_LITERAL = re.compile(r"alpha-engine-config-(I\d{4,})")


def _scanned_py_files() -> list[Path]:
    files: list[Path] = []
    for root in SCAN_ROOTS:
        for path in root.rglob("*.py"):
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if path.resolve() == SELF:
                continue
            files.append(path)
    return sorted(set(files))


def test_the_scan_actually_reads_files() -> None:
    """A guard that walks nothing reports clean — assert it walked something."""
    files = _scanned_py_files()
    assert len(files) >= 50, (
        f"the tracker-literal scan walked only {len(files)} files under "
        f"{SCAN_ROOTS} — it is not reading the package, so a clean result "
        "means nothing."
    )
    assert any(f.parent.name == "crucible" for f in files), (
        "the scan did not reach the package source under crucible/"
    )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """`id()` of every docstring node: a bare string that opens a module, class or function body."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        body = getattr(node, "body", [])
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _display(path: Path) -> str:
    """A path relative to the repo root, or absolute for one outside it
    (a scan target constructed in a test's own `tmp_path`)."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _findings_in_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        # A file this scan cannot parse is a finding, or an unreadable file would look clean.
        return [f"{_display(path)}: does not parse ({exc})"]

    exempt = _docstring_node_ids(tree)
    findings: list[str] = []
    # Every string constant in the module, wherever it sits. This covers constants, assert messages,
    # implicit concatenation and the literal parts of f-strings with one check.
    for node in ast.walk(tree):
        if id(node) in exempt:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            hits = _ISSUE_LITERAL.findall(node.value)
            if hits:
                findings.append(
                    f"{_display(path)}:{node.lineno}: hardcoded tracker "
                    f"literal(s) {hits} — derive from crucible.gate.PHASES, "
                    "or move the reference into a docstring/comment if it "
                    "cites a different (non-phase) issue "
                    "(alpha-engine-config-I9839)"
                )
    return findings


def test_no_hardcoded_tracker_literal_anywhere_in_the_package() -> None:
    findings: list[str] = []
    for path in _scanned_py_files():
        findings.extend(_findings_in_file(path))
    assert not findings, (
        "the package names a hardcoded tracker issue number instead of deriving "
        "it from crucible.gate.PHASES, or citing it only in prose "
        f"(alpha-engine-config-I9839). {len(findings)} finding(s):\n"
        + "\n".join(f"  - {f}" for f in findings)
    )


# ---------------------------------------------------------------------------
# The detector is shown firing on each shape a narrower scan would miss.
# ---------------------------------------------------------------------------


def test_the_scan_fires_on_a_literal_in_a_function_with_no_direct_pytest_fail_call(
    tmp_path: Path,
) -> None:
    """The literal is added in the caller, while only the helper it calls uses `pytest.fail`."""
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n\n"
        "def _unmet(clause, requirement):\n"
        '    pytest.fail(f"UNMET {clause}: {requirement}")\n\n'
        "def test_x() -> None:\n"
        '    requirement = "the real requirement"\n'
        '    requirement = requirement + " (tracked: alpha-engine-config-I9757)"\n'
        '    _unmet("clause", requirement)\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a literal appended in the CALLING function, not _unmet itself"
    assert "I9757" in findings[0]


def test_the_scan_fires_on_a_hardcoded_literal_in_production_code(tmp_path: Path) -> None:
    """A literal can also reach a user through an exception in production code."""
    sample = tmp_path / "cli.py"
    sample.write_text(
        "def handler() -> None:\n"
        '    raise NotImplementedError("not implemented yet (alpha-engine-config-I9757)")\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a hardcoded literal in a production `raise`, no test involved"


def test_the_scan_fires_on_an_aliased_fail_import(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "from pytest import fail\n\n"
        "def test_x() -> None:\n"
        '    fail("UNMET (alpha-engine-config-I9757)")\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a literal reaching an aliased `from pytest import fail`"


def test_the_scan_fires_on_an_assert_message(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        'def test_x() -> None:\n    assert False, "UNMET (alpha-engine-config-I9757)"\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, 'did not catch a literal in an `assert ..., "..."` message'


def test_the_scan_fires_on_implicit_string_concatenation(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n\n"
        "def test_x() -> None:\n"
        '    pytest.fail("UNMET tracked: " "alpha-engine-config-" "I9757")\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a literal split across implicitly concatenated strings"


def test_the_scan_fires_on_a_module_level_constant(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n\n"
        'MSG = "UNMET (alpha-engine-config-I9757)"\n\n'
        "def test_x() -> None:\n"
        "    pytest.fail(MSG)\n",
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a literal defined as a module-level constant"


def test_the_scan_fires_inside_a_nested_def(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n\n"
        "def test_x() -> None:\n"
        "    def _inner():\n"
        '        pytest.fail("UNMET (alpha-engine-config-I9757)")\n'
        "    _inner()\n",
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert findings, "did not catch a literal inside a nested function"


def test_the_scan_fails_closed_on_an_unparseable_file(tmp_path: Path) -> None:
    sample = tmp_path / "test_broken.py"
    sample.write_text("def test_x(:\n    this is not python\n", encoding="utf-8")
    findings = _findings_in_file(sample)
    assert findings, "an unparseable file must be a finding, never a quiet skip"
    assert "does not parse" in findings[0]


def test_the_scan_permits_a_derived_pointer(tmp_path: Path) -> None:
    """The shape `crucible.gate.Phase.tracker` uses: the number is an int joined to the prefix in an
    f-string, so no string constant holds the whole reference.
    """
    sample = tmp_path / "test_sample_ok.py"
    sample.write_text(
        "import pytest\n\n"
        "class _Phase:\n"
        "    def __init__(self, issue: int) -> None:\n"
        "        self.issue = issue\n\n"
        "    @property\n"
        "    def tracker(self) -> str:\n"
        "        return f'alpha-engine-config-I{self.issue}'\n\n"
        "def test_x() -> None:\n"
        "    phase = _Phase(9758)\n"
        '    pytest.fail(f"UNMET — x. Status: not yet satisfied ({phase.tracker}).")\n',
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert not findings, f"a derived pointer was wrongly flagged: {findings}"


def test_the_scan_permits_a_docstring_citation(tmp_path: Path) -> None:
    """A docstring never reaches a raised message or a test failure."""
    sample = tmp_path / "test_sample_ok2.py"
    sample.write_text(
        "def test_x() -> None:\n"
        '    """Landed once alpha-engine-config-I9772 reconciled two tracks."""\n'
        "    assert True\n",
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert not findings, f"a docstring citation was wrongly flagged: {findings}"


def test_the_scan_permits_a_comment_citation(tmp_path: Path) -> None:
    """Comments are not part of the AST, so a citation in one must not be flagged."""
    sample = tmp_path / "test_sample_ok3.py"
    sample.write_text(
        "def test_x() -> None:\n"
        "    # Historical citation: alpha-engine-config-I9772.\n"
        "    assert True\n",
        encoding="utf-8",
    )
    findings = _findings_in_file(sample)
    assert not findings, f"a comment citation was wrongly flagged: {findings}"
