"""Every action and reusable workflow this repository calls is pinned by a full commit SHA.

Whoever can move a ref such as `@main` can run code in this CI with its secrets. Every `uses:` in
every workflow is graded, at step and job level.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOW_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"

#: A full 40-character commit sha. An abbreviated one could later match a different commit.
_PINNED = re.compile(r"^[^@]+@[0-9a-f]{40}$")

#: A local path is part of the diff under review and needs no pin.
_LOCAL = re.compile(r"^\./")


def _workflows() -> list[Path]:
    """Every workflow file in the directory. GitHub reads both `.yml` and `.yaml`."""
    return sorted([*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")])


def _uses_in(document: dict[str, Any]) -> list[tuple[str, str]]:
    """Every `uses:` in the document, as `(where, value)`.

    The job-level form calls reusable workflows and carries `secrets: inherit`.
    """
    found: list[tuple[str, str]] = []
    for job_name, job in (document.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        job_uses = job.get("uses")
        if isinstance(job_uses, str):
            found.append((f"{job_name} (job-level `uses:`)", job_uses))
        for index, step in enumerate(job.get("steps") or []):
            if isinstance(step, dict) and isinstance(step.get("uses"), str):
                found.append((f"{job_name} step {index}", step["uses"]))
    return found


@pytest.mark.parametrize("path", _workflows(), ids=lambda p: p.name)
def test_every_uses_in_every_workflow_is_pinned_by_full_sha(path: Path) -> None:
    document = yaml.safe_load(path.read_text())
    assert isinstance(document, dict), f"{path.name} did not parse to a mapping"
    for where, value in _uses_in(document):
        if _LOCAL.match(value):
            continue
        assert _PINNED.match(value), (
            f"{path.name}: {where} uses {value!r}, which is not pinned to a full "
            "40-character commit sha. A moving ref is a supply-chain hole: whoever can "
            "push to it runs code here as this repository's identities."
        )


def test_the_scan_found_workflows_and_uses_at_all() -> None:
    """An empty scan would let every parametrised case pass over nothing."""
    paths = _workflows()
    assert len(paths) >= 3, f"scanned only {len(paths)} workflow file(s)"
    total = 0
    for path in paths:
        document = yaml.safe_load(path.read_text())
        if isinstance(document, dict):
            total += len(_uses_in(document))
    assert total >= 5, f"found only {total} `uses:` across {len(paths)} workflow(s)"


def test_a_job_level_uses_is_seen_by_the_scanner() -> None:
    """A reusable-workflow call must be scanned, whatever event triggers its workflow."""
    document = {
        "jobs": {
            "notify": {"uses": "owner/repo/.github/workflows/w.yml@main", "secrets": "inherit"}
        }
    }
    assert _uses_in(document) == [
        ("notify (job-level `uses:`)", "owner/repo/.github/workflows/w.yml@main")
    ]


def test_a_moving_ref_is_rejected_and_a_full_sha_is_accepted() -> None:
    """A check that accepted everything would pass every case above."""
    assert not _PINNED.match("actions/checkout@main")
    assert not _PINNED.match("actions/checkout@v4")
    assert not _PINNED.match("actions/checkout@3d3c42e")  # abbreviated
    assert _PINNED.match("actions/checkout@" + "3" * 40)
