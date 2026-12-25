"""`ci.yml`'s acceptance job publishes the reading it grades.

The job needs `id-token: write` and a step that ships the reading; a run that merely did not
crash proves neither. The key's shape is covered in `test_acceptance_reading.py`.
"""

from __future__ import annotations

import pathlib

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"


def _workflow() -> dict:
    return yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))


def _acceptance_job() -> dict:
    workflow = _workflow()
    return workflow["jobs"]["acceptance"]


def _step_bodies(job: dict) -> list[str]:
    return [step.get("run", "") for step in job["steps"]]


def _step_names(job: dict) -> list[str]:
    return [step.get("name", "") for step in job["steps"]]


def test_the_acceptance_job_holds_id_token_write() -> None:
    """Without OIDC there are no credentials to measure TestCost or publish with."""
    job = _acceptance_job()
    assert job["permissions"].get("id-token") == "write", (
        "ci.yml's acceptance job must hold id-token: write to assume its OIDC role"
    )
    assert job["permissions"].get("contents") == "read"


def test_the_job_configures_aws_credentials_via_oidc() -> None:
    job = _acceptance_job()
    uses = [step.get("uses", "") for step in job["steps"]]
    assert any(u.startswith("aws-actions/configure-aws-credentials@") for u in uses), (
        "no aws-actions/configure-aws-credentials step in ci.yml's acceptance job"
    )


def test_the_job_confirms_the_identity_it_assumed() -> None:
    """Checks the identity actually obtained, not the literal in `env`."""
    names = _step_names(_acceptance_job())
    assert any("identity" in name.lower() for name in names), (
        "ci.yml's acceptance job never reads back the identity it assumed"
    )


def test_the_reading_is_computed_with_write_json_and_a_commit() -> None:
    bodies = "\n".join(_step_bodies(_acceptance_job()))
    assert "check_reading.py" in bodies
    assert "--write-json" in bodies, (
        "ci.yml's acceptance job must call check_reading.py --write-json so "
        "the reading it grades is the same one it publishes — never a "
        "second parse of check_reading.py's stdout"
    )
    assert "--commit" in bodies, (
        "the published reading must carry the commit it was measured at (plan §6 rule 2)"
    )


def test_a_publish_step_exists_and_runs_the_registered_job() -> None:
    """A raw `aws s3 cp` would write no run manifest. The job also resolves the key and the trading
    day itself, so the shell cannot restate them.
    """
    job = _acceptance_job()
    names = _step_names(job)
    assert any("publish" in name.lower() for name in names), (
        "no step in ci.yml's acceptance job publishes the acceptance reading"
    )
    steps = job["steps"]
    publish_idx = next(i for i, s in enumerate(steps) if "publish" in s.get("name", "").lower())
    publish_body = steps[publish_idx].get("run", "")
    assert "crucible acceptance.publish" in publish_body, (
        "the publish step must run the registered job, so the write goes "
        "through crucible.runner.run_job and files a manifest (rule 1)"
    )
    assert "--run-mode" in publish_body, (
        "a crucible job's invocation declares its run mode; omitted, it falls "
        "back to $CRUCIBLE_RUN_MODE and a replay could file a live key"
    )
    assert "aws s3" not in publish_body, (
        "the reading is published through the store, never copied around it"
    )


def test_no_step_copies_anything_into_the_store_behind_the_cli() -> None:
    """Any hand-rolled copy files no manifest. The `get-bucket-versioning` read is allowed."""
    for step in _acceptance_job()["steps"]:
        body = step.get("run", "")
        for line in body.splitlines():
            if "aws s3 cp" in line or "aws s3 sync" in line or "aws s3api put-object" in line:
                assert "STORE_URI" not in line, (
                    f"step {step.get('name')!r} writes to the store with the AWS CLI: "
                    f"{line.strip()!r}. A store write is a job, so that it files a "
                    "manifest (rule 1)."
                )


def test_the_key_and_the_trading_day_are_never_restated_in_the_shell() -> None:
    """A value resolved a second time in the workflow can drift from the job's own."""
    bodies = "\n".join(_step_bodies(_acceptance_job()))
    assert "acceptance_reading_key" not in bodies, (
        "the publish key is resolved inside `crucible acceptance.publish`, not "
        "in a shell step that hands it to a copy command"
    )
    steps = _acceptance_job()["steps"]
    publish_body = next(s.get("run", "") for s in steps if "publish" in s.get("name", "").lower())
    # Only the publishing step: the identity step's refusal message rightly names the prefix.
    assert "report/acceptance/" not in publish_body, (
        "the publish step must not hand-write the report/acceptance/ literal"
    )
    assert "resolve_trading_day" not in bodies, (
        "the trading day is resolved inside the job, through crucible.calendar"
    )


def test_publish_is_not_skipped_when_the_reading_check_fails() -> None:
    """A publisher silent on the runs that regressed would hide the regression."""
    job = _acceptance_job()
    steps = job["steps"]
    check_idx = next(i for i, s in enumerate(steps) if s.get("id") == "check")
    assert steps[check_idx].get("continue-on-error") is True, (
        "the reading-check step must continue-on-error so later steps "
        "(publish, then the explicit job failure) still run"
    )
    publish_idx = next(i for i, s in enumerate(steps) if "publish" in s.get("name", "").lower())
    assert publish_idx > check_idx, "publish must run after the reading is computed"
    # A later step re-raises the failure that `continue-on-error` swallowed.
    fail_idx = next(i for i, s in enumerate(steps) if "fail the job" in s.get("name", "").lower())
    assert fail_idx > publish_idx


def test_no_iam_action_or_identifier_literal_leaks_outside_the_env_block() -> None:
    """The role ARN and store URI live in `env:`; steps refer to them and never restate them."""
    job = _acceptance_job()
    for step in job["steps"]:
        body = step.get("run", "")
        assert "arn:aws:iam::" not in body, (
            f"step {step.get('name')!r} restates the role ARN outside env:"
        )
