"""Every path that writes the production store is a registered job, so it files a manifest.

Two ways around the CLI are scanned: a workflow step that writes with the AWS CLI, and a
`crucible/` module whose own `__main__` reaches a write. Not caught: a module without `__main__`
that outside code imports and calls.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from crucible.models import WORKFLOW_JOB_VALUES

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "crucible"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

#: The store's raw write methods, which need no `RunContext`. `RunContext.record_output` and
#: `record_output_cas` are left out because they exist only inside a `run_job` body.
WRITE_ATTRS = ("put_bytes", "compare_and_swap")

#: AWS CLI forms that can write. `aws s3 cp` writes only when the store is the destination.
_AWS_WRITE_FORMS = ("aws s3 cp", "aws s3 sync", "aws s3api put-object")

#: How a workflow names the store.
_STORE_REFERENCES = ("STORE_URI", "CRUCIBLE_STORE_URI")


def _module_entry_points() -> list[Path]:
    """Every `crucible/**.py` that can be run as a program."""
    return sorted(p for p in PACKAGE.rglob("*.py") if '__name__ == "__main__"' in p.read_text())


def _admitted_entry_points() -> set[Path]:
    """The entry points that may write: `cli.py`, and modules named for a declared workflow job.

    Derived from the job tables, never a file list.
    """
    admitted = {PACKAGE / "cli.py"}
    admitted |= {PACKAGE / f"{job.split('.')[0]}.py" for job in WORKFLOW_JOB_VALUES}
    return admitted


def _writes_only_into_the_dispatch_namespace(source: str) -> bool:
    """Does every write in ``source`` key off `crucible.keys.dispatch_exit_key`?

    `runs/_dispatch/` records a dispatch, including one that died before any job or manifest
    existed, so its writer cannot be a job. A module that also writes anywhere else still fails.
    """
    tree = ast.parse(source)
    key_arguments = [
        node.args[0] if node.args else None
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in WRITE_ATTRS
    ]
    if not key_arguments:
        return False
    return all(
        isinstance(argument, ast.Call)
        and isinstance(argument.func, ast.Name)
        and argument.func.id == "dispatch_exit_key"
        for argument in key_arguments
    )


def _writes_in(source: str) -> set[str]:
    return {
        node.func.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in WRITE_ATTRS
    }


def _write_lines(body: str) -> list[str]:
    """Lines of a workflow `run:` body that write to the store with the CLI."""
    hits = []
    for raw in body.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        if not any(form in line for form in _AWS_WRITE_FORMS):
            continue
        if not any(name in line for name in _STORE_REFERENCES):
            continue
        if "aws s3 cp" in line:
            # Directional: `cp SOURCE DEST`. A read names the store first.
            after = line.split("aws s3 cp", 1)[1]
            arguments = [a for a in after.split() if not a.startswith("-")]
            if arguments and any(name in arguments[0] for name in _STORE_REFERENCES):
                continue
        hits.append(line)
    return hits


def _run_bodies(text: str) -> list[str]:
    """Every `run:` block body, read with a regex.

    A YAML load of a templated workflow could drop a step, and a dropped step reads as a pass.
    """
    return re.findall(r"run:\s*\|[^\n]*\n((?:[ \t]+.*\n|\n)+)", text)


def test_the_scan_finds_something_to_scan() -> None:
    """An empty derivation would pass every assertion below vacuously."""
    assert _module_entry_points(), "no runnable module under crucible/ — the scan is inert"
    assert list(WORKFLOWS.glob("*.yml")), "no workflows — the scan is inert"


@pytest.mark.parametrize("workflow", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_no_workflow_writes_to_the_store_behind_the_cli(workflow: Path) -> None:
    text = workflow.read_text(encoding="utf-8")
    offenders = [line for body in _run_bodies(text) for line in _write_lines(body)]
    assert not offenders, (
        f"{workflow.name} writes to the store with the AWS CLI: {offenders}. A store "
        "write is a job — it goes through `crucible <job>` so that `crucible.runner."
        "run_job` files its manifest, its lineage, its spend and its code sha. Reads "
        "are unaffected."
    )


@pytest.mark.parametrize(
    "module", _module_entry_points(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_no_second_entry_point_reaches_a_store_write(module: Path) -> None:
    if module in _admitted_entry_points():
        return
    source = module.read_text(encoding="utf-8")
    if _writes_only_into_the_dispatch_namespace(source):
        return
    writes = _writes_in(source)
    assert not writes, (
        f"{module.relative_to(REPO_ROOT)} can be run as a program and reaches "
        f"{sorted(writes)}. That is a store writer beside the CLI, and it files no run "
        "manifest: register it in `crucible.cli.JOBS` with a `crucible/components.yaml` "
        "row, or move the write behind one."
    )


def test_the_guard_fires_on_the_shape_it_was_built_for() -> None:
    """Both scans flag a write from a module's `__main__` and a workflow's `aws s3 cp`."""
    old_review_main = (
        "def record(store, *, document):\n"
        "    store.put_bytes('reviews/x.json', b'{}')\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(0)\n"
    )
    assert _writes_in(old_review_main) == {"put_bytes"}

    old_publish_step = (
        '          aws s3 cp acceptance-reading.json "${STORE_URI}/${KEY}" --only-show-errors\n'
    )
    assert _write_lines(old_publish_step), "the workflow half of the guard measures nothing"


def test_the_dispatch_namespace_admission_does_not_admit_a_second_write() -> None:
    """An entry point that writes the exit record and anything else must still fail."""
    exit_record_only = (
        "def write(store, document):\n"
        "    store.put_bytes(dispatch_exit_key(document.job, document.dispatch_id), b'{}')\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(0)\n"
    )
    assert _writes_only_into_the_dispatch_namespace(exit_record_only)

    also_writes_a_verdict = exit_record_only.replace(
        "    raise SystemExit(0)\n",
        "    store.put_bytes('reviews/x.json', b'{}')\n",
    )
    assert not _writes_only_into_the_dispatch_namespace(also_writes_a_verdict)

    writes_nothing = 'if __name__ == "__main__":\n    raise SystemExit(0)\n'
    assert not _writes_only_into_the_dispatch_namespace(writes_nothing), (
        "a module with no writes must not be ADMITTED by this predicate — it has "
        "nothing to admit, and a vacuous true here would admit the next one that does"
    )

    # ...and the reads that must stay legal.
    legal_read = '          aws s3 cp "${STORE_URI}/board/current.json" board.json\n'
    assert not _write_lines(legal_read)
