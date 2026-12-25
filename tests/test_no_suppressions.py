"""No suppression collections anywhere in this repository: fix a failing test or cut the feature.

The whole tree is scanned, because a grandfathered list in production code is the same defect.
Only this module (it holds the patterns) and docstrings (rules must name what they forbid) are
exempt. Comments are not:
`# noqa` is a comment, and it is exactly the thing
being counted.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: This file only. A single Path, because an exemption list is the thing being forbidden.
SELF = Path(__file__).resolve()

#: The one other exemption: `_KNOWN_ARCHITECTURAL_EXCEPTIONS` in
#: `test_key_construction_placement.py`. It lists functions that correctly live outside
#: `crucible/keys.py`, never work still to do, and its name starts with `_KNOWN_` so that this scan
#: sees it.
#:
#: The exemption matches the exact identifier. Matching the file or a substring would let in any
#: other `_KNOWN_*` list, such as `_KNOWN_ARCHITECTURAL_EXCEPTIONS_2`. Every other pattern is still
#: scanned in that file.
_SANCTIONED_KNOWN_REGISTRY_FILE = REPO_ROOT / "tests" / "test_key_construction_placement.py"
_SANCTIONED_KNOWN_IDENTIFIERS = frozenset({"_KNOWN_ARCHITECTURAL_EXCEPTIONS"})

_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _line_is_exempt_known_pattern(line: str) -> bool:
    """True if every identifier on ``line`` containing `_KNOWN_` is exactly a sanctioned name.

    A line with no such identifier is also exempt, which is safe: it cannot match the pattern.
    """
    tokens_containing_known = [t for t in _IDENTIFIER_TOKEN_RE.findall(line) if "_KNOWN_" in t]
    if not tokens_containing_known:
        return True
    return all(token in _SANCTIONED_KNOWN_IDENTIFIERS for token in tokens_containing_known)


# Directories that are not source: caches, the virtualenv, git internals.
_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "dist",
    "node_modules",
}

# Markdown is left out because the docs must be able to name what is forbidden.
_SCANNED_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"}
#: Configuration files with no suffix, which the suffix filter would miss.
_SCANNED_NAMES = {".coveragerc"}

#: What a suppression collection looks like, and why each one is refused.
FORBIDDEN: dict[str, str] = {
    r"_KNOWN_": (
        "a `_KNOWN_*` list is a rule the code declines to apply to the cases that "
        "already violate it; it only ever grows"
    ),
    r"_GRANDFATHERED_": (
        "a `_GRANDFATHERED_*` list freezes today's violations into the contract; "
        "fix the violation or change the contract"
    ),
    r"\bxfail\b": (
        "an xfail is a failing test that reports green; a failing test is fixed or "
        "the feature is cut (plan §11.1)"
    ),
    r"pytest\.skip": (
        "a skipped test measures nothing and looks like a passing one on the summary line"
    ),
    r"pytest\.mark\.skip": ("same as pytest.skip, spelled as a marker"),
    r"# *type: *ignore\[.*\] *# *TODO": (
        "a type-ignore with a TODO is a suppression with an intention attached and no expiry"
    ),
    r"# *noqa *$": (
        "a bare `# noqa` suppresses every rule, present and future, on that line; name the code"
    ),
    r"(?i)pragma[:\s]?\s*no\s*cover": (
        "a `pragma: no cover` narrows the coverage ratchet one line at a time, by the "
        "author, with no reviewer and no expiry — the 93% floor `pyproject.toml` "
        "declares is only a floor if nothing can carve lines out from under it "
        "(independent adversarial review of crucible-PR89, 2026-09-04: eight live "
        "sites, none scanned). A line that cannot be reached by a test is restructured "
        "or covered, or counted as missed; `[tool.coverage.report].exclude_lines` is "
        "pinned EMPTY by `test_coverage_has_no_line_exclusions_at_all` below"
    ),
}

#: No coverage line exclusions are allowed. A regex cannot know whether a block runs: even an
#: `if TYPE_CHECKING:` exclusion can be made to hide code that executes. Those lines count as
#: missed.
_COVERAGE_EXCLUSIONS_PERMITTED: frozenset[str] = frozenset()

#: The only keys the two coverage tables may carry. Others, such as `exclude_also` or
#: `partial_branches`, or a wider `omit` or narrower `source`, would shrink what is measured.
_COVERAGE_REPORT_KEYS = frozenset({"fail_under", "show_missing", "exclude_lines"})
_COVERAGE_RUN_KEYS = frozenset({"source", "omit", "core"})
#: `core` sets how lines are recorded, not which ones count. It is pinned so that a change is
#: reviewed.
_COVERAGE_CORE = "sysmon"
_COVERAGE_TABLES = frozenset({"run", "report"})
_COVERAGE_SOURCE = ["crucible"]
_COVERAGE_FLOOR = 93

#: Files coverage.py reads before pyproject.toml. Any of them would replace the whole pinned
#: table, `fail_under` included.
_DISPLACING_COVERAGE_FILES = (".coveragerc", "setup.cfg", "tox.ini")

_PATTERNS = {p: re.compile(p) for p in FORBIDDEN}


def _docstring_lines(source: str) -> set[int]:
    """Line numbers occupied by docstrings in ``source``.

    Parsed with `ast`, because a regex would exempt real code after an unusual literal. The
    caller reports a file that does not parse.
    """
    tree = ast.parse(source)
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        body = getattr(node, "body", [])
        if not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _IGNORED_DIRS for part in path.parts):
            continue
        if path.suffix not in _SCANNED_SUFFIXES and path.name not in _SCANNED_NAMES:
            continue
        if path.resolve() == SELF:
            continue
        files.append(path)
    return files


def test_the_scan_actually_reads_files() -> None:
    """A broken walk would find nothing and report clean, so the file count has a floor."""
    files = _scanned_files()
    assert len(files) >= 12, (
        f"the suppression scan walked only {len(files)} files; it is not reading the "
        "tree, so its clean result means nothing."
    )
    assert any(f.suffix == ".py" and f.parent.name == "crucible" for f in files), (
        "the scan did not reach the package source"
    )


def _findings_for_file(path: Path, text: str) -> list[str]:
    """Every FORBIDDEN match in ``text``, as if read from ``path``.

    Separate from the tree-wide scan so the exemption's limits can be tested directly.
    """
    findings: list[str] = []
    exempt: set[int] = set()
    if path.suffix == ".py":
        try:
            exempt = _docstring_lines(text)
        except SyntaxError as exc:
            # A file that does not parse is a finding, or the scan would report clean over unread
            # code.
            findings.append(f"{path}: does not parse ({exc})")
            return findings
    is_sanctioned_registry_file = path.resolve() == _SANCTIONED_KNOWN_REGISTRY_FILE
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno in exempt:
            continue
        for pattern, compiled in _PATTERNS.items():
            if (
                pattern == r"_KNOWN_"
                and is_sanctioned_registry_file
                and _line_is_exempt_known_pattern(line)
            ):
                # The exemption declared at `_SANCTIONED_KNOWN_REGISTRY_FILE`. Other patterns still
                # apply.
                continue
            if compiled.search(line):
                findings.append(
                    f"{path}:{lineno}: matches {pattern!r} — {FORBIDDEN[pattern]}\n"
                    f"      {line.strip()[:120]}"
                )
    return findings


def test_no_suppression_collections_anywhere_in_the_tree() -> None:
    findings: list[str] = []
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(
            f.replace(str(path), str(path.relative_to(REPO_ROOT)), 1)
            for f in _findings_for_file(path, text)
        )
    assert not findings, (
        "this repository carries no suppression collections (plan §11.1). "
        f"{len(findings)} finding(s):\n" + "\n".join(f"  - {f}" for f in findings)
    )


def test_the_scan_can_actually_find_something(tmp_path: Path) -> None:
    """Every forbidden pattern is matched on a sample, so a broken regex fails here."""
    samples = {
        r"_KNOWN_": "_KNOWN_FAILURES = ['a']",
        r"_GRANDFATHERED_": "_GRANDFATHERED_BARE_FIELDS = {'x'}",
        r"\bxfail\b": "@pytest.mark.xfail(reason='later')",
        r"pytest\.skip": "pytest.skip('not ready')",
        r"pytest\.mark\.skip": "@pytest.mark.skip",
        r"# *type: *ignore\[.*\] *# *TODO": "x = y  # type: ignore[arg-type]  # TODO",
        r"# *noqa *$": "import os  # noqa",
        r"(?i)pragma[:\s]?\s*no\s*cover": "def _client():  # pragma: no cover",
    }
    assert set(samples) == set(FORBIDDEN), (
        "every forbidden pattern needs a sample proving the matcher fires on it; "
        f"missing: {sorted(set(FORBIDDEN) - set(samples))}"
    )
    for pattern, sample in samples.items():
        assert _PATTERNS[pattern].search(sample), (
            f"pattern {pattern!r} no longer matches its own sample {sample!r} — the "
            "detector is broken and would report a clean tree."
        )


class TestTheSanctionedKnownRegistryExemptionIsExactlyAsNarrowAsClaimed:
    """The exemption covers one exact name in one file. Anything wider would let a debt list in."""

    def test_the_sanctioned_identifier_itself_is_exempt(self) -> None:
        text = '_KNOWN_ARCHITECTURAL_EXCEPTIONS: dict[str, dict[str, str]] = {"x": {}}'
        assert _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text) == []

    def test_an_unsanctioned_known_collection_in_the_sanctioned_file_is_still_reported(
        self,
    ) -> None:
        """The exact mutation the review measured passing clean: appending an
        arbitrarily named `_KNOWN_*` collection to the sanctioned file."""
        text = '_KNOWN_ANYTHING_GOES: dict[str, str] = {"a": "b"}'
        findings = _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text)
        assert findings, (
            "an unsanctioned _KNOWN_* collection in the sanctioned file must still be "
            "reported — the exemption is gated on the identifier, not the file."
        )

    def test_a_line_naming_both_a_sanctioned_and_unsanctioned_identifier_is_reported(
        self,
    ) -> None:
        """A sanctioned identifier's presence on a line must not launder an
        unsanctioned one riding along on the same line."""
        text = "_KNOWN_ANYTHING_GOES = _KNOWN_ARCHITECTURAL_EXCEPTIONS"
        findings = _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text)
        assert findings, (
            "a line naming an unsanctioned _KNOWN_* identifier is reported even when a "
            "sanctioned identifier also appears on it."
        )

    def test_a_different_forbidden_pattern_in_the_sanctioned_file_is_still_reported(
        self,
    ) -> None:
        text = "_GRANDFATHERED_THING = 1"
        findings = _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text)
        assert findings, (
            "the sanctioned file's exemption covers only the _KNOWN_ pattern; "
            "_GRANDFATHERED_ (and every other FORBIDDEN pattern) is still scanned there."
        )

    def test_a_known_collection_in_an_unsanctioned_file_is_still_reported(self) -> None:
        text = "_KNOWN_ARCHITECTURAL_EXCEPTIONS = {}"
        other_path = _SANCTIONED_KNOWN_REGISTRY_FILE.parent / "test_some_other_module.py"
        assert other_path.resolve() != _SANCTIONED_KNOWN_REGISTRY_FILE
        findings = _findings_for_file(other_path, text)
        assert findings, (
            "the exemption is scoped to one specific file; the same sanctioned "
            "identifier text in any other file is still reported."
        )

    def test_a_sanctioned_name_plus_a_suffix_is_still_reported(self) -> None:
        """A longer name that starts with the sanctioned one is a different identifier."""
        text = '_KNOWN_ARCHITECTURAL_EXCEPTIONS_2: dict[str, str] = {"track_a": "not moved yet"}'
        findings = _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text)
        assert findings, (
            "_KNOWN_ARCHITECTURAL_EXCEPTIONS_2 CONTAINS the sanctioned identifier as a "
            "prefix but is not equal to it, and must still be reported."
        )

    def test_a_sanctioned_name_embedded_in_a_longer_identifier_is_still_reported(self) -> None:
        """A longer name that contains the sanctioned one is a different identifier."""
        text = "X_KNOWN_ARCHITECTURAL_EXCEPTIONS_EXTRA = {}"
        findings = _findings_for_file(_SANCTIONED_KNOWN_REGISTRY_FILE, text)
        assert findings, (
            "X_KNOWN_ARCHITECTURAL_EXCEPTIONS_EXTRA is one identifier token containing "
            "the sanctioned name as a substring, not equal to it, and must still be "
            "reported."
        )


def test_coverage_has_no_line_exclusions_at_all() -> None:
    """`exclude_lines` must be present and empty, so nothing can be carved out of the coverage
    floor.

    Setting the key also replaces coverage.py's default exclusion of `pragma: no cover`.
    """
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = config["tool"]["coverage"]["report"]["exclude_lines"]
    assert declared == sorted(_COVERAGE_EXCLUSIONS_PERMITTED) == [], (
        f"pyproject.toml exclude_lines is {declared}; no line exclusion is permitted. A "
        "line a test cannot reach is restructured, covered, or counted as missed."
    )


def test_the_pragma_is_inert_under_this_config(tmp_path: Path) -> None:
    """Run against coverage.py itself: with this configuration a
    `# pragma: no cover` line is NOT excluded (the empty list replaces the
    engine's default), and neither is an `if TYPE_CHECKING:` block.
    """
    import subprocess
    import sys
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = config["tool"]["coverage"]["report"]["exclude_lines"]
    (tmp_path / "pyproject.toml").write_text(
        "[tool.coverage.report]\nexclude_lines = " + repr(list(declared)) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "m.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "def unused():  # pragma: no cover\n"
        "    return 1\n"
        "if TYPE_CHECKING:\n"
        "    import os\n"
        "x = 2\n",
        encoding="utf-8",
    )
    subenv = {"PATH": "/usr/bin:/bin", "COVERAGE_RCFILE": str(tmp_path / "pyproject.toml")}
    subprocess.run(
        [sys.executable, "-m", "coverage", "run", "--include=m.py", "m.py"],
        cwd=tmp_path,
        env=subenv,
        check=True,
        capture_output=True,
    )
    report = subprocess.run(
        [sys.executable, "-m", "coverage", "report", "-m"],
        cwd=tmp_path,
        env=subenv,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    line = next(ln for ln in report.splitlines() if ln.startswith("m.py"))
    statements = int(line.split()[1])
    assert statements == 6, report + " -- every statement counts; none was excluded"


def test_no_other_coverage_narrowing_knob_is_set() -> None:
    """The two coverage tables hold exactly these keys, and `source` and `omit` cover the whole
    tree.
    """
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    report = config["tool"]["coverage"]["report"]
    run = config["tool"]["coverage"]["run"]
    assert set(report) == set(_COVERAGE_REPORT_KEYS), (
        f"[tool.coverage.report] carries {sorted(set(report) - _COVERAGE_REPORT_KEYS)}; "
        "exclude_also / partial_branches / any new key narrows the ratchet without review"
    )
    assert set(run) == set(_COVERAGE_RUN_KEYS), (
        f"[tool.coverage.run] carries {sorted(set(run) ^ _COVERAGE_RUN_KEYS)}"
    )
    # The set of tables is closed too: `[tool.coverage.paths]` could remap the tree onto a small
    # stub and report 100%.
    extra_tables = sorted(set(config["tool"]["coverage"]) - _COVERAGE_TABLES)
    assert set(config["tool"]["coverage"]) == set(_COVERAGE_TABLES), (
        f"[tool.coverage] carries tables {extra_tables}; "
        "`paths` remaps the measured tree, `html`/`xml`/`json` are unused here, and any new "
        "table is a rule change reviewed as one"
    )
    assert run["source"] == _COVERAGE_SOURCE, "the denominator is the whole package"
    assert run["omit"] == [], "omit stays empty so the scope cannot be narrowed file-by-file"
    assert run["core"] == _COVERAGE_CORE, (
        f"[tool.coverage.run] core is {run['core']!r}; only {_COVERAGE_CORE!r} is pinned"
    )
    assert report["fail_under"] >= _COVERAGE_FLOOR, (
        "lowering the floor is a policy amendment, visible here as well as in the diff"
    )


def test_no_file_displaces_the_pinned_coverage_config() -> None:
    """A `.coveragerc`, `setup.cfg` or `tox.ini` with coverage settings would replace the pinned
    table.
    """
    assert not (REPO_ROOT / ".coveragerc").exists(), ".coveragerc displaces pyproject.toml"
    # pytest reads pytest.ini before pyproject.toml, so one with `addopts = --no-cov` would switch
    # coverage off.
    assert not (REPO_ROOT / "pytest.ini").exists(), "pytest.ini displaces pyproject.toml"
    for name in ("setup.cfg", "tox.ini"):
        path = REPO_ROOT / name
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for section in ("[coverage:", "[pytest]", "[tool:pytest]"):
                assert section not in text, (
                    f"{name} carries {section}, which displaces pyproject.toml"
                )
    assert ".coveragerc" in _SCANNED_NAMES


def test_ci_pins_the_coverage_config_file() -> None:
    """CI names the config file for pytest (`-c`) and coverage (`--cov-config`), so a planted file
    is not used.

    Each flag must appear exactly once, because both tools obey the last one. Coverage
    environment variables are refused, because they override the config file.
    """
    import shlex

    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    cov_lines = [ln for ln in text.splitlines() if "--cov=crucible" in ln and "pytest" in ln]
    assert cov_lines, "ci.yml no longer runs the coverage step"
    for line in cov_lines:
        tokens = shlex.split(line.split("run:", 1)[1])
        assert tokens.count("--cov=crucible") == 1, tokens
        assert tokens.count("--cov-config=pyproject.toml") == 1, tokens
        assert not [
            t for t in tokens if t.startswith("--cov-config") and t != "--cov-config=pyproject.toml"
        ], tokens
        c_positions = [i for i, t in enumerate(tokens) if t == "-c"]
        assert len(c_positions) == 1 and tokens[c_positions[0] + 1] == "pyproject.toml", tokens
        assert not [
            t for t in tokens if t.startswith("-c") and t != "-c" and not t.startswith("--")
        ], tokens
        assert "--no-cov" not in tokens, tokens
        assert not [t for t in tokens if t.startswith("--cov-fail-under")], tokens
    for var in ("COVERAGE_RCFILE", "COVERAGE_PROCESS_START", "COVERAGE_CORE", "COVERAGE_FILE"):
        assert var not in text, (
            f"ci.yml sets {var}, which overrides the pinned config from outside the command line"
        )


def test_the_pragma_pattern_catches_every_spelling_coverage_honours() -> None:
    r"""coverage.py's own default is `#\s*(pragma|PRAGMA)[:\s]?\s*(no|NO)\s*(cover|COVER)`;
    the scanner must fire on at least everything that default would honour."""
    pattern = next(p for p in FORBIDDEN if "pragma" in p)
    compiled = _PATTERNS[pattern]
    for line in (
        "x = 1  # pragma: no cover",
        "x = 1  # pragma:NO COVER",
        "x = 1  # PRAGMA: no cover",
        "x = 1  # pragma: no\tcover",
        "x = 1  # pragma no cover",
        "x = 1  #pragma:nocover",
    ):
        assert compiled.search(line), line


def test_pytest_addopts_cannot_switch_coverage_off() -> None:
    """`--no-cov` in `addopts` would disable coverage even with `--cov=crucible` in CI."""
    import tomllib

    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = config["tool"]["pytest"]["ini_options"].get("addopts", "")
    for forbidden in ("--no-cov", "--cov-fail-under", "--cov-config", "--cov-report", "--cov="):
        assert forbidden not in addopts, (
            f"pytest addopts carries {forbidden!r}; coverage flags belong on ci.yml's "
            "command line and in [tool.coverage.*], where the tests above pin them"
        )
