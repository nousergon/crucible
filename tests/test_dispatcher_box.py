"""The start-up scripts, run from first boot to shutdown under bash.

Every machine must end the same way whatever happens to it: its log shipped, one page if a person
must know, an exit record, and power off.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from crucible.models import DispatchExitDocument
from tests.support.dispatcher import RELEASES, SHA
from tests.support.releases import SYNTHETIC_WHEELS

WAIT_FOR_SIGNAL = "while :; do /usr/bin/sleep 0.02; done"
WHEEL = "crucible_trader-1.0-py3-none-any.whl"


@pytest.fixture
def run(dispatcher, box):
    """Start a job, boot its machine and return its exit record."""

    def run_job(job: str = "data.heal", args: str = "") -> DispatchExitDocument:
        started = dispatcher.start(job, args, market="on-demand")
        box.boot(started["instance_id"])
        assert box.text("shutdown").startswith("-h now"), box.output
        return DispatchExitDocument.model_validate(box.exit_record(job, started["dispatch_id"]))

    return run_job


def test_a_good_run_pages_or_leaves_no_trace(box, run) -> None:
    digest = box.publish_manifest("prod")
    box.job('echo "did the work"')
    record = run("weekly", "--date 2026-12-18 --skip-if-ok")
    assert box.text("job-command") == "crucible weekly --date 2026-12-18 --skip-if-ok\n"
    assert box.notes("pages") == []
    assert box.notes("metrics") == [["JobExit", "0"]]
    assert (record.exit_class, record.job) == ("ok", "weekly")
    assert "did the work" in box.notes("shipped")
    environment = box.text("job-env").splitlines()
    assert f"CRUCIBLE_RELEASE_SHA={SHA}" in environment
    assert f"CRUCIBLE_RELEASE_MANIFEST={digest}" in environment
    assert 'CRUCIBLE_DISPATCH_ATTEMPTS=[{"n":1,"reason":"initial"}]' in environment


def test_a_box_installs_from_a_package_index_or_without_an_extra(box, run) -> None:
    run()
    assert "crucible[arcticdb] @ " in box.text("tmp/crucible-wheelhouse.requirements.txt")
    [install] = [line for line in box.text("pip").splitlines() if line.startswith("install")]
    assert {"--no-index", "--require-hashes"} <= set(install.split())


def test_a_changed_wheel_is_installed(box, run) -> None:
    wheel = next(iter(SYNTHETIC_WHEELS))
    box.upload(f"s3://store/crucible/releases/{SHA}/wheelhouse/{wheel}", "changed")
    assert run().exit_class == "bootstrap_failed"
    assert box.text("pip") == ""


@pytest.mark.parametrize(
    ("code", "subject", "exit_class"),
    [
        (1, "crucible-v2 job exited 1: data.heal", "failed"),
        (2, "crucible-v2 MALFORMED DISPATCH: data.heal", "refused"),
    ],
)
def test_a_failed_job_is_silent_or_pages_twice(
    box, run, code: int, subject: str, exit_class: str
) -> None:
    box.job(f"exit {code}")
    assert run().exit_class == exit_class
    assert box.subjects == [subject]
    assert "JobFailed" not in [name for name, _ in box.notes("metrics")]


@pytest.mark.parametrize(("args", "backstop"), [("", True), ("--run-mode replay", False)])
def test_a_page_that_was_refused_is_lost(box, run, args: str, backstop: bool) -> None:
    (box.root / "sns-refuses").touch()
    box.job("exit 1")
    run(args=args)
    assert ("JobFailed" in [name for name, _ in box.notes("metrics")]) == backstop


@pytest.mark.parametrize("job", ["replay.full_universe", "trader.kill_switch"])
def test_a_long_page_subject_is_refused(box, dispatcher, job: str) -> None:
    box.job("exit 200")
    (box.root / "dnf.sh").write_text("exit 1")
    args = "--run-mode replay --fault-capability-class chaos_probe"
    box.boot(dispatcher.start(job, args, market="on-demand")["instance_id"])
    assert len(box.subjects) == 1


def test_a_failed_boot_does_not_say_where_it_failed(box, run) -> None:
    (box.root / "dnf.sh").write_text("exit 1")
    record = run()
    assert (record.exit_class, record.exit_code) == ("bootstrap_failed", 1)
    [(topic, subject, message)] = box.notes("pages")
    assert topic.endswith(":pages")
    assert subject == "crucible-v2 bootstrap FAILED: data.heal"
    script = (box.root / "tmp/crucible-bootstrap.sh").read_text().splitlines()
    line, command = message.split(" line ")[1].split(": ", 1)
    assert command.startswith("dnf install")
    assert script[int(line) - 1] == command


def test_a_run_that_crucible_could_not_record_has_no_record(box, run) -> None:
    (box.root / "wheel-is-broken").touch()
    box.job("exit 1")
    record = run(args="--date 2026-12-18")
    assert (record.exit_class, record.argv) == ("failed", "--date 2026-12-18")
    assert "DispatchExitRecordFailed" in [name for name, _ in box.notes("metrics")]


@pytest.mark.parametrize("wheel_works", [True, False])
def test_a_reclaimed_job_pages_or_names_a_successor_nobody_starts(
    box, dispatcher, run, wheel_works: bool
) -> None:
    if not wheel_works:
        (box.root / "wheel-is-broken").touch()
    box.job(f'trap "exit 1" TERM; touch "$BOX/reclaim"; {WAIT_FOR_SIGNAL}')
    record = run()
    assert record.exit_class == "spot_reclaimed"
    assert box.notes("pages") == []
    [machine] = dispatcher.aws.machines
    assert record.next_attempt_dispatch_id == dispatcher.reclaim(machine)["dispatch_id"]


def test_a_reclaim_during_the_boot_pages_or_boots_on(box, run) -> None:
    (box.root / "dnf.sh").write_text('touch "$BOX/reclaim"; /usr/bin/sleep 3')
    assert run().exit_class == "spot_reclaimed"
    assert box.notes("pages") == []
    assert box.text("job-command") == ""


def test_a_job_that_finished_during_the_reclaim_notice_reads_as_lost(box, run) -> None:
    box.job(f'trap "exit 0" TERM; touch "$BOX/reclaim"; {WAIT_FOR_SIGNAL}')
    assert run().exit_class == "ok"


def test_a_machine_stopped_under_its_job_says_nothing(box, run) -> None:
    box.job('kill -TERM "$PPID"; exec /usr/bin/sleep 1 >/dev/null 2>&1')
    assert run().exit_class == "failed"
    assert box.subjects == ["crucible-v2 job INTERRUPTED (exit 143): data.heal"]


def test_a_console_line_is_lost(box, run) -> None:
    box.job("seq -f 'line %g' 1 7000; printf 'no newline at the end'")
    run()
    shipped = box.notes("shipped")
    assert set(shipped) >= {f"line {n}" for n in range(1, 7001)}
    assert any(line.startswith("no newline at the end") for line in shipped)


def test_a_running_jobs_log_is_hidden_until_it_ends(box, run) -> None:
    box.job(
        "echo early\n"
        'for _ in $(seq 500); do grep -q early "$BOX/shipped" && exit 0; sleep 1; done\n'
        "exit 1"
    )
    assert run().exit_class == "ok"


@pytest.mark.parametrize("stalls", [1, 2])
def test_a_short_network_stall_costs_the_job(box, run, stalls: int) -> None:
    (box.root / "stalled-downloads").write_text("x" * stalls)
    assert run().exit_class == "ok"


@pytest.mark.parametrize("fault", ["never served", "changed on the way"])
def test_a_machine_without_its_bootstrap_stays_on_or_runs_other_code(
    box, dispatcher, monkeypatch, fault: str
) -> None:
    machine = dispatcher.start("data.heal", market="on-demand")["instance_id"]
    upload = box.upload

    def tampered(uri: str, content: str) -> str:
        if fault == "changed on the way":
            upload(uri, content + "\n# not what was published")
        return hashlib.sha256(content.encode()).hexdigest()

    monkeypatch.setattr(box, "upload", tampered)
    assert box.boot(machine) != 0
    assert box.text("shutdown") == "-h now\n"
    assert box.subjects == ["crucible-v2 bootstrap FAILED: data.heal (fetch)"]
    assert box.text("console") == ""


# -- outside production ---------------------------------------------------------------------------


@pytest.fixture
def staging(dispatcher, box) -> None:
    pointer = f"s3://{RELEASES}/crucible/releases/env/staging/current"
    dispatcher.use(NE_ENV="staging", RELEASE_POINTER_URI=pointer, LLM_CAP_USD="1.5")
    # What production runs; staging must not.
    box.upload("s3://store/crucible/releases/current", json.dumps({"sha": "b" * 40}))


@pytest.mark.usefixtures("staging")
def test_staging_runs_other_code_than_its_candidate(box, run) -> None:
    box.publish_manifest("staging")
    assert run().exit_class == "ok"
    environment = box.text("job-env").splitlines()
    assert f"CRUCIBLE_RELEASE_SHA={SHA}" in environment
    assert "NE_ENV=staging" in environment
    assert "CRUCIBLE_LLM_CAP_USD=1.5" in environment
    assert f"CRUCIBLE_READ_THROUGH_URI=s3://{RELEASES}/crucible" in environment


@pytest.mark.usefixtures("staging")
def test_a_full_replay_overwrites_the_daily_records(box, dispatcher, run) -> None:
    dispatcher.use(REPLAY_UNIVERSE_URI="s3://data/everything.json")
    box.publish_manifest("staging")
    run("replay.full_universe")
    environment = box.text("job-env").splitlines()
    assert "CRUCIBLE_REPLAY_STORE=s3://store/crucible-replay" in environment
    assert "CRUCIBLE_UNIVERSE_URI=s3://data/everything.json" in environment


@pytest.mark.usefixtures("staging")
@pytest.mark.parametrize(
    "fault", ["no pointer", "another environment", "changed manifest", "moved pointer"]
)
def test_staging_runs_without_a_candidate_it_can_trust(box, run, fault: str) -> None:
    if fault != "no pointer":
        digest = box.publish_manifest("staging")
    if fault == "another environment":
        pointer = {"schema": "release_manifest_pointer.v1", "env": "prod", "digest": digest}
        box.upload(f"s3://{RELEASES}/crucible/releases/env/staging/current", json.dumps(pointer))
    if fault == "changed manifest":
        # A usable manifest, so that only its hash can refuse it.
        changed = {"schema": "release_manifest.v1", "repos": {"crucible": SHA}, "changed": True}
        manifest = f"s3://{RELEASES}/crucible/releases/manifests/{digest}.json"
        box.upload(manifest, json.dumps(changed))
    if fault == "moved pointer":
        pointer = {"schema": "release_manifest_pointer.v1", "env": "staging", "digest": "e" * 64}
        later = f"s3://{RELEASES}/crucible/releases/env/staging/current.later"
        box.upload(later, json.dumps(pointer))
    assert run().exit_class == "bootstrap_failed"
    assert box.text("job-command") == ""


# -- the trader -----------------------------------------------------------------------------------


def _publish_trader(box, *, promised: str | None = None, listed: str | None = None) -> None:
    true = hashlib.sha256(b"trader").hexdigest()
    promised, listed = promised or true, listed or true
    box.publish_manifest("staging", crucible_trader_wheel_sha256=promised)
    home = f"s3://{RELEASES}/crucible/trader-wheels/{promised}"
    box.upload(f"{home}/{WHEEL}", "trader")
    box.upload(f"{home}/SHA256SUMS", f"{listed}  {WHEEL}\n")


@pytest.mark.usefixtures("staging")
def test_the_trader_does_not_run_from_the_wheel_the_manifest_names(box, run) -> None:
    _publish_trader(box)
    assert run("trader.session").exit_class == "ok"
    assert box.text("job-command") == "crucible-trader-dispatch trader.session\n"
    assert f"--no-index --no-deps {box.root}/tmp/crucible-trader-wheel/{WHEEL}" in box.text("pip")


@pytest.mark.usefixtures("staging")
@pytest.mark.parametrize(
    "wheel",
    [
        pytest.param({"promised": "c" * 64}, id="the list names another wheel"),
        pytest.param({"promised": "c" * 64, "listed": "c" * 64}, id="the wheel was changed"),
        pytest.param({"promised": "latest"}, id="the manifest names no hash"),
    ],
)
def test_the_trader_runs_from_an_unproven_wheel(box, run, wheel: dict) -> None:
    _publish_trader(box, **wheel)
    assert run("trader.session").exit_class == "bootstrap_failed"
    assert WHEEL not in box.text("pip")
    assert box.text("job-command") == ""
