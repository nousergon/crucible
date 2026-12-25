"""A dispatched on-demand job with no manifest past the horizon is an absence and must page.

These jobs have no schedule or deadline in `components.yaml`, so nothing else would notice.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.alerts import (
    DISPATCH_ABSENCE_HORIZON,
    InstanceReading,
    Page,
    evaluate_dispatch_absence,
    sweep,
)
from crucible.keys import dispatch_exit_key, dispatch_key, manifest_key, migration_key
from crucible.store import LocalStore

#: A Friday, before that day's close.
DISPATCHED_AT = dt.datetime(2026, 8, 28, 4, 3, tzinfo=dt.UTC)
#: Resolves to the prior session, because the dispatch is before the close on the 28th.
DISPATCH_TRADING_DAY = dt.date(2026, 8, 27)

#: The day the default dispatch's manifest lands under: its `--to`, not the dispatch date. Grading a
#: range job by the clock would page for a run whose artifact exists.
DISPATCH_TARGET_TRADING_DAY = dt.date(2025, 1, 21)

#: Ten hours after DISPATCHED_AT, well past DISPATCH_ABSENCE_HORIZON.
PAST_HORIZON = DISPATCHED_AT + dt.timedelta(hours=10)
#: One hour after DISPATCHED_AT, when the box may still be running.
WITHIN_HORIZON = DISPATCHED_AT + dt.timedelta(hours=1)


def _no_log(job: str, instance_id: str) -> None:
    """A fake `read_box_log_tail` that finds no stream, so a unit test never calls CloudWatch."""
    return None


def _no_reason(instance_id: str) -> InstanceReading:
    """A fake `describe_instance_state_reason` that finds nothing, so a unit test never calls EC2.

    `known=False` is what production sees: EC2 forgets a terminated instance after about an hour.
    """
    return InstanceReading(False, None)


def _write_dispatch(
    store: LocalStore,
    *,
    job: str = "data.heal",
    dispatch_id: str = "01abc",
    args: str = "--from 2025-01-21 --to 2025-01-21",
    instance_id: str = "i-00000000000000001",
    dispatched_at: dt.datetime = DISPATCHED_AT,
) -> None:
    store.put_bytes(
        dispatch_key(job, dispatch_id),
        json.dumps(
            {
                "schema_version": "dispatch_record.v1",
                "job": job,
                "args": args,
                "instance_id": instance_id,
                "requested_by": "test-dispatcher",
                "dispatched_at_utc": dispatched_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ).encode(),
    )


#: `started` for a manifest this dispatch wrote. Every `run_manifest.v2` has it, so it identifies
#: the run.
AFTER_DISPATCH = DISPATCHED_AT + dt.timedelta(minutes=4)
#: `started` for a manifest an earlier run left at the same key.
BEFORE_DISPATCH = DISPATCHED_AT - dt.timedelta(days=1)


def _manifest_body(
    started: dt.datetime | None,
    *,
    run_id: str = "01M2GPZ56BVJRBJHHSMHZRQSEM",
    status: str = "ok",
) -> bytes:
    body: dict[str, object] = {"status": status, "run_id": run_id}
    if started is not None:
        body["started"] = started.strftime("%Y-%m-%dT%H:%M:%SZ")
    return json.dumps(body).encode()


class TestDispatchAbsence:
    def test_a_dispatch_past_horizon_with_no_manifest_pages_absence(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert pages == [
            Page(
                condition="absence",
                job="data.heal",
                trading_day=DISPATCH_TARGET_TRADING_DAY,
                reason=pages[0].reason,
            )
        ]
        assert "i-00000000000000001" in pages[0].reason
        assert "--from 2025-01-21 --to 2025-01-21" in pages[0].reason

    def test_a_manifest_this_dispatch_wrote_clears_it(self, tmp_path) -> None:
        """A dispatch whose own run wrote the expected manifest does not page. The next case has a
        manifest from an older run.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat()),
            _manifest_body(AFTER_DISPATCH),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_discriminated_manifest_also_clears_the_dispatch(self, tmp_path) -> None:
        """Same rule `evaluate_absence` follows: a discriminated manifest
        under the job's prefix is still a manifest for that trading day."""
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(
            manifest_key(
                "data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat(), discriminator="r1of4"
            ),
            _manifest_body(AFTER_DISPATCH),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_dispatch_record_with_an_unparseable_time_pages_rather_than_vanishing(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(
            dispatch_key("data.heal", "badtime"),
            json.dumps(
                {
                    "job": "data.heal",
                    "args": "--from x",
                    "instance_id": "i-bad",
                    "dispatched_at_utc": "not-a-timestamp",
                }
            ).encode(),
        )
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert len(pages) == 1
        assert "cannot be graded against the absence horizon" in pages[0].reason

    def test_a_dispatch_record_with_a_wrongly_typed_field_is_an_access_fault(
        self, tmp_path
    ) -> None:
        """A record whose `args` is a list raises `StoreAccessError` naming it, like an unreadable
        record.
        """
        from crucible.alerts import StoreAccessError

        store = LocalStore(tmp_path)
        store.put_bytes(
            dispatch_key("data.heal", "badargs"),
            json.dumps(
                {
                    "job": "data.heal",
                    "args": ["--from", "x"],
                    "instance_id": "i-bad",
                    "dispatched_at_utc": "2026-08-28T04:03:00Z",
                }
            ).encode(),
        )
        with pytest.raises(StoreAccessError, match="does not conform"):
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )

    def test_this_is_the_evidence_a_matching_scheduled_absence_groups_with(self, tmp_path) -> None:
        """Both share the `cause_key` `absence:{trading_day}`, so one bad day gives one page."""
        from crucible.alerts import cause_key

        store = LocalStore(tmp_path)
        _write_dispatch(store)
        [dispatch_page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        scheduled_page = Page(
            condition="absence",
            job="data.daily",
            trading_day=DISPATCH_TARGET_TRADING_DAY,
            reason="no manifest under runs/data.daily/2025-01-21/; due ...",
        )
        assert cause_key(dispatch_page) == cause_key(scheduled_page)

    def test_dry_run_sweep_never_writes_a_bus_row_for_a_dispatch_absence(self, tmp_path) -> None:
        """A dry run reads and never emits.

        The dispatch is undated so it shares a `cause_key` with the scheduled absences and stays
        one incident.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store, args="--gap missing-panel")
        summary = sweep(
            store,
            now=PAST_HORIZON,
            sweep_run_id="run1",
            dry_run=True,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert summary["pages_emitted"] == 0
        assert summary["incidents_open"] == 1
        assert list(store.list_keys("alerts/")) == []


#: The format the migrate handlers use for `migration_run_id`, taken when the run starts.
_MIGRATION_RUN_ID_FORMAT = "%Y%m%dT%H%M%S%fZ"


class TestANonJobHandlerClearsOnTheMigrationsPrefix:
    """`NON_JOB_HANDLERS` write no run manifest, only `migrations/{trading_day}/{run_id}.json`.
    Looking for a manifest would page them every night after a successful run.
    """

    def test_a_non_job_handler_dispatch_with_no_migration_record_pages_absence(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store, job="migrate.arm_filed_on", args="--dry-run")
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert len(pages) == 1
        assert pages[0].job == "migrate.arm_filed_on"
        assert "migrations/" in pages[0].reason

    def test_a_migration_record_written_after_the_dispatch_clears_it(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store, job="migrate.arm_filed_on", args="")
        run_id = AFTER_DISPATCH.strftime(_MIGRATION_RUN_ID_FORMAT)
        store.put_bytes(
            migration_key(DISPATCH_TARGET_TRADING_DAY.isoformat(), run_id),
            json.dumps(
                {"migration_run_id": run_id, "dry_run": False, "corrected": [], "refused": []}
            ).encode(),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_migration_record_written_before_the_dispatch_does_not_clear_it(
        self, tmp_path
    ) -> None:
        """A record left by an earlier attempt is not evidence of this dispatch."""
        store = LocalStore(tmp_path)
        _write_dispatch(store, job="migrate.arm_filed_on", args="")
        run_id = BEFORE_DISPATCH.strftime(_MIGRATION_RUN_ID_FORMAT)
        store.put_bytes(
            migration_key(DISPATCH_TARGET_TRADING_DAY.isoformat(), run_id),
            json.dumps(
                {"migration_run_id": run_id, "dry_run": False, "corrected": [], "refused": []}
            ).encode(),
        )
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert len(pages) == 1
        assert pages[0].job == "migrate.arm_filed_on"

    def test_a_ulid_migration_record_from_migrate_history_does_not_falsely_clear(
        self, tmp_path
    ) -> None:
        """`migrate.history` writes under the same root with a ULID, which must not clear another
        handler's dispatch.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store, job="migrate.arm_filed_on", args="")
        store.put_bytes(
            migration_key(DISPATCH_TARGET_TRADING_DAY.isoformat(), "01M2GPZ56BVJRBJHHSMHZRQSEM"),
            json.dumps({"schema_version": "migration.v1"}).encode(),
        )
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert len(pages) == 1


def test_the_horizon_is_stated_and_bounded() -> None:
    """Longer than the slowest measured dispatch (5.09h) and well inside the daily sweep, so a page
    is delayed by at most one sweep.
    """
    assert DISPATCH_ABSENCE_HORIZON == dt.timedelta(hours=8)
    assert DISPATCH_ABSENCE_HORIZON < dt.timedelta(hours=24)


#: The slowest legitimate dispatch measured: a backfill replay that booted in 3 minutes and ran
#: 5.04h.
BACKFILL_DISPATCHED_AT = dt.datetime(2026, 9, 17, 1, 57, 33, tzinfo=dt.UTC)
BACKFILL_ARGS = "--date 2026-09-11 --run-mode replay --slot m --arm residual_momentum"


class TestTheHorizonIsSetFromTheMeasuredRuntimes:
    """The horizon must cover the slowest real job, not only `data.heal`."""

    def test_a_backfill_chunk_still_running_at_4h_does_not_page(self, tmp_path) -> None:
        """The case the issue was filed over: a healthy chunk, mid-run, read
        by a sweep four hours after its dispatch. Under 3h this paged."""
        store = LocalStore(tmp_path)
        _write_dispatch(
            store,
            job="experiment.backfill",
            args=BACKFILL_ARGS,
            dispatched_at=BACKFILL_DISPATCHED_AT,
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=BACKFILL_DISPATCHED_AT + dt.timedelta(hours=4),
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_box_that_never_ends_still_pages_and_the_page_names_the_horizon(
        self, tmp_path
    ) -> None:
        """Widening is not suppression: past the horizon, with no manifest
        and no recorded end, the dispatch pages, and says after how long."""
        store = LocalStore(tmp_path)
        _write_dispatch(
            store,
            job="experiment.backfill",
            args=BACKFILL_ARGS,
            dispatched_at=BACKFILL_DISPATCHED_AT,
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=BACKFILL_DISPATCHED_AT + dt.timedelta(hours=9),
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.condition == "absence"
        assert page.job == "experiment.backfill"
        assert "after 8h" in page.reason


class TestARecordedEndIsGradedAtOnce:
    """An exit record proves the run ended, so a dead box pages without waiting for the horizon."""

    def test_an_ended_dispatch_with_no_manifest_pages_inside_the_horizon(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(store, _exit_record())
        [page] = evaluate_dispatch_absence(
            store,
            now=WITHIN_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "the box recorded its own exit: failed (code 1)" in page.reason

    def test_an_ended_dispatch_whose_own_manifest_landed_does_not_page(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(store, _exit_record(exit_code=0, exit_class="ok", manifest_written=True))
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat()),
            _manifest_body(AFTER_DISPATCH),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=WITHIN_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_no_recorded_end_inside_the_horizon_is_still_not_due(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        assert (
            evaluate_dispatch_absence(
                store,
                now=WITHIN_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_an_unreadable_exit_record_is_not_an_end(self, tmp_path) -> None:
        """A writer defect must not grade a box that may still be running.
        The horizon still applies, and the page names the defect once due."""
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(dispatch_exit_key("data.heal", "01abc"), b"{not json")
        assert (
            evaluate_dispatch_absence(
                store,
                now=WITHIN_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )


class TestDispatchAbsenceClassification:
    """The page must say how the instance went: a spot reclamation needs a new dispatch, a crash
    needs investigation.
    """

    def test_a_spot_reclaimed_instance_is_named_as_such(self, tmp_path) -> None:
        """EC2 marks a reclaimed box with `Server.SpotInstanceTermination` in
        `StateReason.Message`.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store, instance_id="i-00000000000000002")

        def reclaimed(instance_id: str) -> InstanceReading:
            assert instance_id == "i-00000000000000002"
            return InstanceReading(
                True, "Server.SpotInstanceTermination: Spot instance termination"
            )

        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=reclaimed,
            read_box_log_tail=_no_log,
        )
        assert "reclaimed by AWS" in page.reason
        assert "Server.SpotInstanceTermination" in page.reason
        assert "re-dispatch" in page.reason

    def test_a_box_that_died_mid_run_is_named_as_unreclaimed(self, tmp_path) -> None:
        """A termination reason without the spot marker, such as a manual terminate, reads as
        "investigate".
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store, instance_id="i-0deadbox00000000")

        def user_terminated(instance_id: str) -> InstanceReading:
            return InstanceReading(True, "Client.UserInitiatedShutdown: User initiated shutdown")

        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=user_terminated,
            read_box_log_tail=_no_log,
        )
        assert "reclaimed" not in page.reason
        assert "Client.UserInitiatedShutdown" in page.reason
        assert "investigate" in page.reason

    def test_a_describe_instances_failure_still_pages_unclassified(self, tmp_path) -> None:
        """A failed lookup must never silence the page; it fires and names the failure."""
        store = LocalStore(tmp_path)
        _write_dispatch(store, instance_id="i-0accessdenied0000")

        def denied(instance_id: str) -> InstanceReading:
            raise Exception("AccessDenied: not authorized to perform ec2:DescribeInstances")

        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=denied,
            read_box_log_tail=_no_log,
        )
        assert len(pages) == 1
        assert pages[0].condition == "absence"
        assert "termination cause unknown" in pages[0].reason
        assert "AccessDenied" in pages[0].reason
        assert "classify by hand" in pages[0].reason

    def test_no_recorded_instance_id_is_named_rather_than_looked_up(self, tmp_path) -> None:
        """A record with no `instance_id` must not send the string `"unknown"` to EC2."""
        store = LocalStore(tmp_path)
        store.put_bytes(
            dispatch_key("data.heal", "noinstance"),
            json.dumps(
                {
                    "job": "data.heal",
                    "args": "--from x",
                    "dispatched_at_utc": DISPATCHED_AT.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            ).encode(),
        )

        def fail_if_called(instance_id: str) -> InstanceReading:
            raise AssertionError("must not be called for a record with no instance_id")

        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=fail_if_called,
            read_box_log_tail=_no_log,
        )
        assert "no instance_id recorded" in page.reason


def test_classify_dispatch_absence_never_raises_on_a_lookup_failure(tmp_path) -> None:
    """A transport failure on any lookup becomes text in the page."""
    from crucible.alerts import _classify_dispatch_absence

    def boom(instance_id: str) -> InstanceReading:
        raise RuntimeError("boom")

    text = _classify_dispatch_absence(
        LocalStore(tmp_path), "data.heal", "01abc", "i-0x", boom, _no_log
    )
    assert "termination cause unknown" in text
    assert "boom" in text


def test_classify_dispatch_absence_names_a_reclamation(tmp_path) -> None:
    from crucible.alerts import _classify_dispatch_absence

    text = _classify_dispatch_absence(
        LocalStore(tmp_path),
        "data.heal",
        "01abc",
        "i-0x",
        lambda _: InstanceReading(
            True, "Server.SpotInstanceTermination: Spot instance termination"
        ),
        _no_log,
    )
    assert "reclaimed by AWS" in text
    assert "re-dispatch" in text


def test_classify_dispatch_absence_when_ec2_described_it_with_no_reason(tmp_path) -> None:
    """An instance EC2 knows but gives no reason for is neither reclaimed nor a failed lookup."""
    from crucible.alerts import _classify_dispatch_absence

    text = _classify_dispatch_absence(
        LocalStore(tmp_path),
        "data.heal",
        "01abc",
        "i-0x",
        lambda _: InstanceReading(True, None),
        _no_log,
    )
    assert "reclaimed" not in text
    assert "EC2 knows i-0x and recorded no state reason" in text


def test_classify_dispatch_absence_when_ec2_no_longer_knows_the_instance(tmp_path) -> None:
    """The usual production case: EC2 forgets old instances. The page must not present that as a box
    that died without saying why.
    """
    from crucible.alerts import _classify_dispatch_absence

    text = _classify_dispatch_absence(
        LocalStore(tmp_path),
        "data.heal",
        "01abc",
        "i-00000000000000003",
        lambda _: InstanceReading(False, None),
        _no_log,
    )
    assert "EC2 no longer knows i-00000000000000003" in text
    assert "purged from DescribeInstances" in text
    assert "no termination reason available" not in text


class TestTheGradedDayComesFromTheArgsNotTheClock:
    """A dispatch is graded against the day its args name, and only inside the catch-up window.

    Using the dispatch day pages replays whose manifests exist, and lets the scheduled run's
    manifest clear a replay that wrote nothing.
    """

    #: A replay dispatched on 2026-08-28 for a trading day five weeks earlier.
    REPLAY_ARGS = "--date 2026-07-24 --run-mode replay"
    REPLAY_TARGET = dt.date(2026, 7, 24)

    def test_a_manifest_at_the_dated_target_clears_the_dispatch(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store, args=self.REPLAY_ARGS)
        store.put_bytes(
            manifest_key("data.heal", self.REPLAY_TARGET.isoformat()),
            _manifest_body(AFTER_DISPATCH),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_manifest_under_the_dispatch_day_does_not_clear_a_dated_dispatch(
        self, tmp_path
    ) -> None:
        """The scheduled run's manifest must not clear a replay that produced nothing."""
        store = LocalStore(tmp_path)
        _write_dispatch(store, args=self.REPLAY_ARGS)
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TRADING_DAY.isoformat()),
            _manifest_body(AFTER_DISPATCH),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.trading_day == self.REPLAY_TARGET
        assert self.REPLAY_TARGET.isoformat() in page.reason

    def test_an_undated_dispatch_still_grades_against_the_dispatch_clock(self, tmp_path) -> None:
        """With neither `--date` nor `--to`, the clock is all there is."""
        store = LocalStore(tmp_path)
        _write_dispatch(store, args="--gap missing-panel")
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.trading_day == DISPATCH_TRADING_DAY

    def test_a_record_older_than_the_catch_up_window_is_no_longer_graded(self, tmp_path) -> None:
        """Without this bound, a dispatch that never landed would be graded again every night
        forever.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        long_after = DISPATCHED_AT + dt.timedelta(days=30)
        assert (
            evaluate_dispatch_absence(
                store,
                now=long_after,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )


class TestAManifestClearsOnlyItsOwnDispatch:
    """Only evidence of this run clears a dispatch.

    A job run again over the same day writes to the same key, so an earlier `ok` manifest there
    would hide a run that died.
    """

    def test_a_manifest_that_predates_the_dispatch_pages(self, tmp_path) -> None:
        """The guard firing. Seen failing before the fix: under the old
        predicate this returned `[]`."""
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat()),
            _manifest_body(BEFORE_DISPATCH),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.condition == "absence"
        assert page.job == "data.heal"
        assert "PREDATE" in page.reason, "the page says WHY the manifest did not clear"
        assert "01M2GPZ56BVJRBJHHSMHZRQSEM" in page.reason, (
            "the page names the run_id sitting at the key, so an operator can tell "
            "the stale manifest from the one that never arrived"
        )

    def test_the_i10981_instance_shape_pages(self, tmp_path) -> None:
        """A repeated `data.heal` that died must page although an earlier heal's `ok` manifest sits
        at its key.
        """
        dispatched_at = dt.datetime(2026, 8, 28, 1, 20, 57, tzinfo=dt.UTC)
        store = LocalStore(tmp_path)
        _write_dispatch(
            store,
            dispatch_id="441e55ef6f6d6478f42e84919b81a960",
            args="--date 2026-01-30 --from 2025-07-01 --to 2026-01-30 --run-mode live",
            instance_id="i-00000000000000003",
            dispatched_at=dispatched_at,
        )
        store.put_bytes(
            manifest_key("data.heal", "2026-01-30"),
            _manifest_body(dispatched_at - dt.timedelta(hours=4)),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=dispatched_at + dt.timedelta(hours=10),
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.trading_day == dt.date(2026, 1, 30)
        assert "i-00000000000000003" in page.reason
        assert "01M2GPZ56BVJRBJHHSMHZRQSEM" in page.reason

    def test_a_manifest_with_no_started_does_not_clear(self, tmp_path) -> None:
        """A manifest whose age is unknown is not evidence of this run."""
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat()),
            _manifest_body(None),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "could not be aged" in page.reason
        assert "not a clear" in page.reason

    def test_a_manifest_with_an_unparseable_started_does_not_clear(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(
            manifest_key("data.heal", DISPATCH_TARGET_TRADING_DAY.isoformat()),
            json.dumps({"status": "ok", "run_id": "01X", "started": "not a time"}).encode(),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "could not be aged" in page.reason

    def test_a_stale_manifest_beside_a_fresh_one_still_clears(self, tmp_path) -> None:
        """A job can write several manifests under one prefix, so an older one beside a fresh one is
        normal.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        day = DISPATCH_TARGET_TRADING_DAY.isoformat()
        store.put_bytes(
            manifest_key("data.heal", day, discriminator="chunk1"),
            _manifest_body(BEFORE_DISPATCH, run_id="01OLD"),
        )
        store.put_bytes(
            manifest_key("data.heal", day, discriminator="chunk2"),
            _manifest_body(AFTER_DISPATCH, run_id="01NEW"),
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )


# --- Range jobs ---
# These records are copied from the store, because invented ones missed that range jobs do carry
# `--date`.

#: Its manifest is filed under `--to` (2026-02-02), not `--date` (2026-08-14).
REAL_HEAL_RECORD = {
    "args": (
        "--date 2026-08-14 --run-mode live --from 2025-11-17 --to 2026-02-02 "
        "--gap i10733-inst-ownership-null-band-v553618c991dd"
    ),
    "attempts": [{"n": 1, "reason": "initial"}],
    "dispatched_at_utc": "2026-09-17T00:24:50Z",
    "instance_id": "i-00000000000000004",
    "job": "data.heal",
    "placed": {"instance_type": "r5a.large", "market": "spot", "subnet_id": "subnet-c670118d"},
    "schema_version": "dispatch_record.v1",
}

REAL_HEAL_DISPATCHED_AT = dt.datetime(2026, 9, 17, 0, 24, 50, tzinfo=dt.UTC)


def _write_real_record(store: LocalStore, record: dict) -> None:
    store.put_bytes(
        dispatch_key(record["job"], "a6e08e3207b59295f0d34c13d6aa84c3"),
        json.dumps(record).encode(),
    )


def _write_manifest(
    store: LocalStore, job: str, day: str, started: dt.datetime, *, discriminator: str | None = None
) -> None:
    store.put_bytes(
        manifest_key(job, day, discriminator=discriminator)
        if discriminator
        else manifest_key(job, day),
        json.dumps(
            {
                "run_id": "01M2PC6SMMCM6VEMFBGMQZQ5A2",
                "status": "ok",
                "started": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ).encode(),
    )


class TestARangeJobIsGradedAgainstTheKeyItsManifestBindsTo:
    """The dispatcher adds `--date` to every job, so for a range job `--to` must win."""

    def test_the_real_record_with_both_flags_does_not_page_when_its_manifest_exists(
        self, tmp_path
    ) -> None:
        """The issue's own `Closes-when`, on the real record."""
        store = LocalStore(tmp_path)
        _write_real_record(store, REAL_HEAL_RECORD)
        _write_manifest(
            store, "data.heal", "2026-02-02", REAL_HEAL_DISPATCHED_AT + dt.timedelta(hours=2)
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=REAL_HEAL_DISPATCHED_AT + dt.timedelta(hours=10),
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )

    def test_a_manifest_under_the_date_flag_does_NOT_clear_a_range_job(self, tmp_path) -> None:
        """A range job that died must page, naming the day its manifest would have been filed
        under.
        """
        store = LocalStore(tmp_path)
        _write_real_record(store, REAL_HEAL_RECORD)
        _write_manifest(
            store, "data.heal", "2026-08-14", REAL_HEAL_DISPATCHED_AT + dt.timedelta(hours=2)
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=REAL_HEAL_DISPATCHED_AT + dt.timedelta(hours=10),
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.trading_day == dt.date(2026, 2, 2)
        assert "runs/data.heal/2026-02-02/" in page.reason

    def test_a_non_range_job_still_reads_its_date(self, tmp_path) -> None:
        """`fault.probe` files under `--date`, so a `--to` must never outrank it."""
        store = LocalStore(tmp_path)
        _write_dispatch(
            store,
            job="fault.probe",
            args="--date 2026-09-11 --run-mode replay --to 2026-09-01",
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert page.trading_day == dt.date(2026, 9, 11)

    def test_the_arm_discriminator_still_clears_a_backfill(self, tmp_path) -> None:
        """Any manifest under the job and day clears, including an arm-scoped key."""
        store = LocalStore(tmp_path)
        _write_dispatch(
            store,
            job="experiment.backfill",
            args=(
                "--date 2026-09-11 --run-mode replay --slot m --arm residual_momentum "
                "--from 2024-05-01 --to 2026-06-04"
            ),
        )
        _write_manifest(
            store,
            "experiment.backfill",
            "2026-06-04",
            DISPATCHED_AT + dt.timedelta(hours=1),
            discriminator="m.residual_momentum",
        )
        assert (
            evaluate_dispatch_absence(
                store,
                now=PAST_HORIZON,
                describe_instance_state_reason=_no_reason,
                read_box_log_tail=_no_log,
            )
            == []
        )


# --- What the page says about the cause ---


def _exit_record(**overrides) -> dict:
    document = {
        "schema_version": "dispatch_exit.v1",
        "dispatch_id": "01abc",
        "instance_id": "i-00000000000000001",
        "job": "data.heal",
        "argv": "--date 2025-01-21 --from 2025-01-21 --to 2025-01-21",
        "exit_code": 1,
        "exit_class": "failed",
        "last_error_line": (
            "crucible.data.heal.MissingArtifactError: no fundamentals for 2025-01-21"
        ),
        "console_tail": "…\ncrucible data.heal exited 1",
        "log_group": "/crucible/data.heal",
        "log_stream": "i-00000000000000001",
        "expected_manifest_key": "runs/data.heal/2025-01-21/run.json",
        "manifest_written": False,
        "redispatch_expected": False,
        "next_attempt_dispatch_id": None,
        "attempts": [{"n": 1, "reason": "initial"}],
        "finished_at_utc": "2026-08-28T04:30:00Z",
    }
    document.update(overrides)
    return document


def _write_exit_record(store: LocalStore, record: dict) -> None:
    store.put_bytes(
        dispatch_exit_key(record["job"], record["dispatch_id"]), json.dumps(record).encode()
    )


class TestThePageNamesTheCauseFromTheBoxsOwnExitRecord:
    """The page names the exit code and the failing line, so nobody has to read a log."""

    def test_the_exit_record_is_read_before_any_aws_api(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(store, _exit_record())

        def fail_if_called(instance_id: str) -> InstanceReading:
            raise AssertionError("the EC2 rung must not be reached when an exit record exists")

        def no_logs(job: str, instance_id: str) -> str | None:
            raise AssertionError("the CloudWatch rung must not be reached either")

        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=fail_if_called,
            read_box_log_tail=no_logs,
        )
        assert "the box recorded its own exit: failed (code 1)" in page.reason
        assert "MissingArtifactError" in page.reason
        assert "/crucible/data.heal :: i-00000000000000001" in page.reason
        assert "investigate the box directly" not in page.reason

    def test_an_argparse_refusal_reads_as_a_malformed_dispatch(self, tmp_path) -> None:
        """Exit 2 with `unrecognized arguments` means the dispatch was wrong, not the box or the
        data.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(
            store,
            _exit_record(
                exit_code=2,
                exit_class="refused",
                last_error_line="crucible: error: unrecognized arguments: --date 2026-09-17",
            ),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "refused (code 2)" in page.reason
        assert "unrecognized arguments" in page.reason

    def test_a_clean_exit_with_no_manifest_pages_repo_rule_one(self, tmp_path) -> None:
        """The record type accepts a clean exit without a manifest, because refusing it on a dying
        box lost the record. This page is where the missing manifest is reported.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(
            store,
            _exit_record(
                exit_code=0,
                exit_class="ok",
                last_error_line=None,
                manifest_written=False,
                redispatch_expected=False,
                next_attempt_dispatch_id=None,
            ),
        )
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "THE JOB EXITED 0 AND NO MANIFEST IS AT THE KEY IT OWED" in page.reason
        assert "manifest or it did not happen" in page.reason
        assert "investigate the box directly" not in page.reason

    def test_an_unreadable_exit_record_is_not_silently_a_missing_one(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        store.put_bytes(dispatch_exit_key("data.heal", "01abc"), b"{not json")
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "could not be read" in page.reason
        assert "01abc.exit.json" in page.reason


class TestTheCloudWatchRungIsReadWhenThereIsNoExitRecord:
    """With no exit record, the box's log stream still holds the evidence."""

    def test_the_last_error_line_of_the_stream_is_rendered(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store, instance_id="i-00000000000000005")

        def stream(job: str, instance_id: str) -> str:
            assert (job, instance_id) == ("data.heal", "i-00000000000000005")
            return (
                "starting crucible data.heal\n"
                "crucible.weekly.ArcStageFailed: experiment.run[r] raised "
                "MissingArtifactError\n"
                "crucible data.heal exited 1\n"
            )

        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=stream,
        )
        assert "ArcStageFailed" in page.reason
        assert "/crucible/data.heal :: i-00000000000000005" in page.reason

    def test_nothing_anywhere_is_its_own_louder_page(self, tmp_path) -> None:
        """No manifest, exit record or log stream means the box never reached its trap: a boot
        failure or a hard reclaim, which needs a different fix.
        """
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "NOTHING recorded this box's exit" in page.reason
        assert "died before reaching its trap" in page.reason


class TestAnUnkeptRedispatchIsNamedAsOne:
    """A reclaimed run writes no manifest because the dispatcher should launch it again. If that
    never happens, the page must say so.
    """

    RECLAIMED = dict(
        exit_code=1,
        exit_class="spot_reclaimed",
        last_error_line=(
            "crucible.runner.SpotInterruptionError: spot_interruption: received signal 15"
        ),
        redispatch_expected=True,
        next_attempt_dispatch_id="01abc-r2",
    )

    def test_a_reclaimed_attempt_with_no_successor_pages_as_unkept(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(store, _exit_record(**self.RECLAIMED))
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "RECLAIMED AND THE RE-DISPATCH WAS NOT KEPT" in page.reason
        assert "01abc-r2" in page.reason

    def test_a_reclaimed_attempt_whose_successor_exists_says_so(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        _write_exit_record(store, _exit_record(**self.RECLAIMED))
        store.put_bytes(
            dispatch_key("data.heal", "01abc-r2"),
            json.dumps(
                {
                    "job": "data.heal",
                    "args": "--from 2025-01-21 --to 2025-01-21",
                    "instance_id": "i-0successor",
                    "dispatched_at_utc": (DISPATCHED_AT + dt.timedelta(minutes=8)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "attempts": [{"n": 1, "reason": "initial"}, {"n": 2, "reason": "spot"}],
                }
            ).encode(),
        )
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        first = next(page for page in pages if "01abc.json" in page.reason)
        assert "re-dispatched as 01abc-r2" in first.reason
        assert "NOT KEPT" not in first.reason

    def test_the_attempt_ceiling_matches_the_runners(self) -> None:
        """Two constants state the same limit and must agree."""
        from crucible.alerts import MAX_DISPATCH_ATTEMPTS
        from crucible.runner import MAX_ATTEMPTS

        assert MAX_DISPATCH_ATTEMPTS == MAX_ATTEMPTS


class TestAHoleInAFannedOutGapIsVisibleAsAHole:
    """When one chunk of several is missing, the page must not look as if all of them landed."""

    def test_the_page_names_how_many_siblings_landed(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        gap = "i10733-edgar-fundamentals-reheal-v553618c991dd"
        landed = [("2022-07-29", "chunk1"), ("2023-09-29", "chunk2")]
        for day, dispatch_id in landed:
            _write_dispatch(
                store,
                dispatch_id=dispatch_id,
                args=f"--date {day} --from 2022-01-03 --to {day} --gap {gap} --run-mode live",
            )
            _write_manifest(store, "data.heal", day, DISPATCHED_AT + dt.timedelta(hours=1))
        _write_dispatch(
            store,
            dispatch_id="chunk3",
            args=f"--date 2026-01-30 --from 2025-07-01 --to 2026-01-30 --gap {gap} --run-mode live",
        )
        pages = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        [page] = [page for page in pages if page.trading_day == dt.date(2026, 1, 30)]
        assert f"one of 3 chunks fanned out for gap {gap!r}" in page.reason
        assert "2 of them have a manifest" in page.reason
        assert "INCONSISTENT" in page.reason

    def test_a_dispatch_with_no_gap_says_nothing_about_fan_out(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_dispatch(store)
        [page] = evaluate_dispatch_absence(
            store,
            now=PAST_HORIZON,
            describe_instance_state_reason=_no_reason,
            read_box_log_tail=_no_log,
        )
        assert "chunks fanned out" not in page.reason


def test_an_exit_record_is_never_read_back_as_a_dispatch_record(tmp_path) -> None:
    """Exit and dispatch records share a prefix. Reading an exit record as a dispatch would report a
    false absence for every box.
    """
    store = LocalStore(tmp_path)
    _write_dispatch(store)
    _write_exit_record(store, _exit_record(exit_code=0, exit_class="ok", manifest_written=True))
    pages = evaluate_dispatch_absence(
        store,
        now=PAST_HORIZON,
        describe_instance_state_reason=_no_reason,
        read_box_log_tail=_no_log,
    )
    assert len(pages) == 1
