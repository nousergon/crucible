"""Alerts: grouping by cause, the alert bus, the monthly page ceiling and the heartbeat."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.alerts import (
    ALERT_BUS_SCHEMA_VERSION,
    CEILING_WINDOW_TRADING_DAYS,
    MUTED_TOPIC_ARN_VAR,
    MUTED_TOPIC_VAR,
    PAGES_PER_MONTH_CEILING,
    PAGES_TOPIC_ARN_VAR,
    PAGES_TOPIC_VAR,
    Page,
    PageGroup,
    TopicUnresolvedError,
    _week_summary,
    cause_key,
    ceiling_metric,
    days_to_evaluate,
    emit,
    evaluate_failure,
    group_pages,
    heartbeat,
    incident_key,
    muted_topic,
    pages_in_window,
    pages_topic,
    sweep,
    topic_arn,
)
from crucible.manifest import manifest_key
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
SATURDAY_NIGHT = dt.datetime(2026, 8, 29, 23, 30, tzinfo=dt.UTC)

#: The five sessions before FRIDAY, most recent first. The catch-up window.
THURSDAY = dt.date(2026, 8, 27)
WEDNESDAY = dt.date(2026, 8, 26)
TUESDAY = dt.date(2026, 8, 25)
MONDAY = dt.date(2026, 8, 24)

#: The topic names come from the environment, set per test by the `declared_topics` fixture, so the
#: ARNs are built inside each test and never at import.


def _failed(job: str, reason: str, run_id: str = "01JG0000000000000000000001") -> Page:
    return Page(condition="failure", job=job, trading_day=FRIDAY, reason=reason, run_id=run_id)


def _write_manifest(
    store,
    job: str,
    *,
    status: str,
    reason: str = "",
    cost: float = 0.0,
    trading_day: dt.date = FRIDAY,
    calendar_date: dt.date | None = None,
    discriminator: str | None = None,
):
    payload = {
        "schema_version": "run_manifest.v1",
        "run_id": "01JG000000000000000000000" + job[0].upper(),
        "job": job,
        "trading_day": trading_day.isoformat(),
        "calendar_date": (calendar_date or trading_day).isoformat(),
        "status": status,
        "reason": reason,
        "cost_usd": cost,
        "attempts": [{"n": 1, "reason": "initial"}],
    }
    if discriminator is not None:
        payload["discriminator"] = discriminator
    store.put_bytes(
        manifest_key(job, trading_day.isoformat(), discriminator=discriminator),
        json.dumps(payload).encode(),
    )
    return payload


class TestCausalGrouping:
    def test_five_arms_failing_on_one_data_outage_is_one_page(self) -> None:
        """One cause is one page that names all five members."""
        pages = [
            _failed(job, "RuntimeError: data source yfinance returned nothing")
            for job in ("data.daily", "experiment.run", "experiment.grade", "report", "drift")
        ]
        groups = group_pages(pages)
        assert len(groups) == 1
        assert len(groups[0].members) == 5
        assert "5 members" in groups[0].render()

    def test_unrelated_failures_are_not_collapsed_into_one_page(self) -> None:
        """One page for unrelated failures hides all but one, so a reason matching no cause groups
        by job.
        """
        groups = group_pages(
            [
                _failed("data.daily", "ValueError: schema drift in the fundamentals frame"),
                _failed("report", "KeyError: missing attribution row"),
            ]
        )
        assert len(groups) == 2

    def test_every_absence_on_one_day_is_one_page(self) -> None:
        """Six absent manifests on a morning the scheduler was down is one
        operator action, not six pages."""
        pages = [
            Page(condition="absence", job=job, trading_day=FRIDAY, reason="no manifest; due …")
            for job in ("data.weekly", "experiment.run", "experiment.grade")
        ]
        assert len(group_pages(pages)) == 1

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            ("RuntimeError: spot_interruption: signal 15", "spot_interruption"),
            ("HTTPError: provider_5xx 503 from the router", "router_unavailable"),
            ("StaleReleasePointerError: releases/current names …", "stale_release_pointer"),
            ("ClientError: s3_throttling SlowDown", "s3_unavailable"),
        ],
    )
    def test_the_declared_causes_claim_their_failures(self, reason: str, expected: str) -> None:
        assert cause_key(_failed("data.daily", reason)).startswith(expected)

    def test_an_arc_stage_failure_and_the_arcs_own_failure_are_one_incident(self) -> None:
        """The arc's reason names the stage that stopped it, so counting both would charge one cause
        twice against the ceiling.
        """
        stage = _failed(
            "experiment.grade", "ValueError: need ≥ 8 observations for 6 factors, got 1"
        )
        arc = _failed(
            "weekly",
            "ArcStageFailed: weekly arc stage experiment.grade[s] raised for 2026-08-28: "
            "ValueError: need ≥ 8 observations for 6 factors, got 1",
        )
        groups = group_pages([stage, arc])
        assert len(groups) == 1
        assert {m.job for m in groups[0].members} == {"experiment.grade", "weekly"}
        assert cause_key(arc) == cause_key(stage) == "experiment.grade:2026-08-28"

    def test_an_arc_failure_that_names_no_stage_keeps_its_own_key(self) -> None:
        """The pre-stage-1 refusal is the arc's own incident, not a stage's."""
        arc = _failed("weekly", "MissingArtifactError: refused before stage 1")
        assert cause_key(arc) == "weekly:2026-08-28"

    def test_a_non_arc_job_quoting_the_phrase_is_not_regrouped(self) -> None:
        """Only the arc's own page is re-keyed; another job's reason that
        happens to quote the arc's wording groups on its own job."""
        page = _failed("report", "KeyError: last week's weekly arc stage drift raised for x")
        assert cause_key(page) == "report:2026-08-28"

    def test_a_group_with_no_members_is_not_a_page(self) -> None:
        with pytest.raises(ValueError, match="no members"):
            PageGroup("x", ())


class TestFailureCondition:
    def test_the_page_reason_is_the_manifest_reason_verbatim(self, tmp_path) -> None:
        """A page and its artifact disagreeing is worse than either alone."""
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="failed", reason="RuntimeError: boom at x.py:3")
        pages = evaluate_failure(store, now=SATURDAY_NIGHT)
        assert [p.reason for p in pages] == ["RuntimeError: boom at x.py:3"]

    def test_an_ok_manifest_pages_for_nothing(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="ok")
        assert evaluate_failure(store, now=SATURDAY_NIGHT) == []

    def test_an_unreadable_manifest_is_itself_a_failure_page(self, tmp_path) -> None:
        """Reading past it would drop the run most likely to be broken."""
        store = LocalStore(tmp_path)
        store.put_bytes(manifest_key("data.daily", FRIDAY.isoformat()), b"{not json")
        pages = evaluate_failure(store, now=SATURDAY_NIGHT)
        assert len(pages) == 1
        assert "unreadable" in pages[0].reason


class TestDiscriminatedManifests:
    """The sweep fires every calendar day, and a weekend's firings all resolve to Friday. Each
    writes its own manifest, and the sweep's reader must see all of them.
    """

    def test_evaluate_failure_sees_every_discriminated_manifest_not_just_one(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        _write_manifest(
            store,
            "alerts.sweep",
            status="ok",
            trading_day=FRIDAY,
            calendar_date=FRIDAY,
            discriminator="2026-08-28",
        )
        _write_manifest(
            store,
            "alerts.sweep",
            status="failed",
            reason="RuntimeError: SNS publish timed out",
            trading_day=FRIDAY,
            calendar_date=dt.date(2026, 8, 29),
            discriminator="2026-08-29",
        )
        _write_manifest(
            store,
            "alerts.sweep",
            status="ok",
            trading_day=FRIDAY,
            calendar_date=dt.date(2026, 8, 30),
            discriminator="2026-08-30",
        )
        pages = evaluate_failure(store, now=SATURDAY_NIGHT)
        assert [p.reason for p in pages] == ["RuntimeError: SNS publish timed out"]

    def test_days_to_evaluate_treats_any_discriminated_firing_as_the_sweep_having_run(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)
        _write_manifest(
            store,
            "alerts.sweep",
            status="ok",
            trading_day=FRIDAY,
            calendar_date=dt.date(2026, 8, 30),
            discriminator="2026-08-30",
        )
        # Only Sunday's manifest exists, which still counts as the sweep having run for Friday.
        assert days_to_evaluate(store, SATURDAY_NIGHT) == [FRIDAY]

    def test_a_bare_and_a_discriminated_manifest_for_the_same_job_both_read(self, tmp_path) -> None:
        """A manifest without a discriminator must still page."""
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="failed", reason="boom")
        pages = evaluate_failure(store, now=SATURDAY_NIGHT)
        assert [p.reason for p in pages] == ["boom"]


class TestBus:
    def test_every_page_is_also_a_machine_readable_row(self, tmp_path, transport) -> None:
        """The response plane cannot see an alert that only people receive."""
        store = LocalStore(tmp_path)
        group = group_pages([_failed("data.daily", "RuntimeError: boom")])[0]
        keys = emit(store, [group], sweep_run_id="0" * 26, transport=transport)
        row = json.loads(store.get_bytes(keys[0]))
        assert row["schema_version"] == ALERT_BUS_SCHEMA_VERSION
        assert row["sent"] is True
        assert row["members"][0]["job"] == "data.daily"
        assert keys[0].startswith(f"alerts/{FRIDAY.isoformat()}/")

    def test_a_failure_rows_alert_id_is_the_failed_runs_id(self, tmp_path, transport) -> None:
        """That is what makes the bus row joinable to the manifest."""
        store = LocalStore(tmp_path)
        group = group_pages([_failed("data.daily", "boom", run_id="01JG00000000000000000000ZZ")])[0]
        keys = emit(store, [group], sweep_run_id="0" * 26, transport=transport)
        row = json.loads(store.get_bytes(keys[0]))
        assert row["alert_id"] == "01JG00000000000000000000ZZ"
        assert row["alert_id_is_run_id"] is True
        assert row["members"][0]["run_id"] == "01JG00000000000000000000ZZ"

    def test_an_absence_row_says_its_id_is_not_a_run_id(self, tmp_path, transport) -> None:
        """There was no run, so there is no run id. The field a machine joins
        on is never silently empty."""
        store = LocalStore(tmp_path)
        page = Page(condition="absence", job="data.weekly", trading_day=FRIDAY, reason="late")
        keys = emit(store, group_pages([page]), sweep_run_id="0" * 26, transport=transport)
        assert json.loads(store.get_bytes(keys[0]))["alert_id_is_run_id"] is False

    def test_an_unjoinable_id_is_not_claimed_as_a_run_id(self, tmp_path, transport) -> None:
        """A manifest that will not parse yields an all-zeros id; the row must not claim it joins to
        a run, because the response plane uses this field to decide whether to look.
        """
        store = LocalStore(tmp_path)
        store.put_bytes(manifest_key("data.daily", FRIDAY.isoformat()), b"{not json")
        result = sweep(store, now=SATURDAY_NIGHT, transport=transport, sweep_run_id="Z" * 26)
        rows = [json.loads(store.get_bytes(k)) for k in result["bus_keys"]]
        failures = [r for r in rows if r["condition"] == "failure"]
        assert len(failures) == 1
        assert failures[0]["alert_id_is_run_id"] is False, (
            "the sentinel run_id joins to nothing; a row claiming it does sends the "
            "response plane after a manifest that does not exist"
        )
        assert failures[0]["alert_id"] == "Z" * 26, (
            "with no joinable run id the row names the sweep that saw it, rather than "
            "a plausible-looking id that resolves to nothing"
        )

    def test_the_row_records_what_the_transport_actually_did(self, tmp_path, transport) -> None:
        store = LocalStore(tmp_path)
        group = group_pages([_failed("data.daily", "boom")])[0]
        emit(store, [group], sweep_run_id="0" * 26, transport=transport)
        assert transport.pages == 1
        assert transport.calls[0].kwargs["dedup_window_min"] is None


class TestDeliveryHonesty:
    """C10. `sent` is what happened on the transport, never what was asked."""

    def test_a_dedup_suppressed_publish_is_not_recorded_as_delivered(self, tmp_path) -> None:
        """krepis sets `any_ok=True` on a publish it suppressed as a duplicate, so copying that into
        `sent` would claim delivery of a page that never left.
        """
        store = LocalStore(tmp_path)

        class Suppressed:
            any_ok = True
            dedup_skipped = True
            muted = False
            telegram_destination = None

        keys = emit(
            store,
            group_pages([_failed("data.daily", "boom")]),
            sweep_run_id="0" * 26,
            transport=lambda *a, **k: Suppressed(),
        )
        assert json.loads(store.get_bytes(keys[0]))["sent"] is False

    def test_a_muted_publish_is_not_recorded_as_delivered(self, tmp_path) -> None:
        store = LocalStore(tmp_path)

        class Muted:
            any_ok = True
            dedup_skipped = False
            muted = True
            telegram_destination = None

        keys = emit(
            store,
            group_pages([_failed("data.daily", "boom")]),
            sweep_run_id="0" * 26,
            transport=lambda *a, **k: Muted(),
        )
        assert json.loads(store.get_bytes(keys[0]))["sent"] is False

    def test_a_result_that_cannot_answer_is_not_read_as_delivered(self, tmp_path) -> None:
        """A result without `any_ok` must raise; a default of True would record an unknown as a
        delivery.
        """
        store = LocalStore(tmp_path)
        with pytest.raises(TypeError, match="cannot say whether"):
            emit(
                store,
                group_pages([_failed("data.daily", "boom")]),
                sweep_run_id="0" * 26,
                transport=lambda *a, **k: object(),
            )

    def test_the_destination_is_read_from_the_field_krepis_actually_sets(self, tmp_path) -> None:
        """The field is `telegram_destination`; reading `destination` records a default string every
        time.
        """
        store = LocalStore(tmp_path)

        class Delivered:
            any_ok = True
            dedup_skipped = False
            muted = False
            telegram_destination = "operator_incident_chat"

        keys = emit(
            store,
            group_pages([_failed("data.daily", "boom")]),
            sweep_run_id="0" * 26,
            transport=lambda *a, **k: Delivered(),
        )
        assert json.loads(store.get_bytes(keys[0]))["destination"] == "operator_incident_chat"


class TestIncidentIdentity:
    """C2. One incident pages once, however many sweeps observe it."""

    def test_the_key_does_not_move_when_the_membership_does(self) -> None:
        """If the key depended on the members, an unchanged absence would get a new key when another
        job joined it, and dedup would never apply.
        """
        friday = group_pages(
            [Page(condition="absence", job="data.daily", trading_day=FRIDAY, reason="late")]
        )[0]
        saturday = group_pages(
            [
                Page(condition="absence", job=job, trading_day=FRIDAY, reason="late")
                for job in ("console", "data.daily")
            ]
        )[0]
        assert friday.members[0].job != saturday.members[0].job
        assert incident_key(friday) == incident_key(saturday)

    def test_a_persistent_absence_pages_once_and_writes_one_row(self, tmp_path, transport):
        """On a long weekend the Saturday, Sunday and Monday sweeps all resolve to Friday, so one
        absent artifact must not page three times. A holiday weekend is used because Friday's own
        21:00 sweep runs before `data.daily`'s 22:00 deadline and sees nothing due.
        """
        store = LocalStore(tmp_path)
        nights = [
            dt.datetime(2026, 9, 6, 1, 0, tzinfo=dt.UTC),  # Sat 2026-09-05 21:00 EDT
            dt.datetime(2026, 9, 7, 1, 0, tzinfo=dt.UTC),  # Sun 2026-09-06 21:00 EDT
            dt.datetime(2026, 9, 8, 1, 0, tzinfo=dt.UTC),  # Mon 2026-09-07 (Labor Day) 21:00 EDT
        ]
        for index, night in enumerate(nights):
            result = sweep(store, now=night, transport=transport, sweep_run_id=f"{index}" * 26)
        assert transport.pages == 1, "one incident, one page"
        rows = sorted(store.list_keys("alerts/"))
        assert len(rows) == 1, "one incident, one bus row"
        assert result["metric"]["status"] == "OK", (
            "the ceiling metric counted bus rows, so it counted SWEEP CADENCE: a single "
            "absence read as a BREACH by its third night"
        )
        row = json.loads(store.get_bytes(rows[0]))
        assert row["observations"] == 3
        assert row["last_observed_utc"] > row["first_observed_utc"]

    def test_a_reobservation_records_the_membership_it_saw(self, tmp_path, transport) -> None:
        """The suppressed page still updates the row: it keeps the page sent and adds the current
        members.
        """
        store = LocalStore(tmp_path)
        first = group_pages([_failed("data.daily", "yfinance is down")])[0]
        emit(store, [first], sweep_run_id="0" * 26, transport=transport)
        second = group_pages(
            [_failed(job, "yfinance is down") for job in ("data.daily", "report")]
        )[0]
        keys = emit(store, [second], sweep_run_id="1" * 26, transport=transport)
        row = json.loads(store.get_bytes(keys[0]))
        assert transport.pages == 1
        assert [m["job"] for m in row["members"]] == ["data.daily"]
        assert [m["job"] for m in row["members_now"]] == ["data.daily", "report"]


class TestMutedRouting:
    def test_legacy_pages_go_to_the_muted_topics_arn(self, tmp_path, transport, monkeypatch):
        """Old-system alerts are muted at the destination, because silence would look like a dead
        producer. It must be the full ARN: krepis passes the value through and SNS refuses a bare
        topic name.
        """
        muted_arn = f"arn:aws:sns:us-east-1:123456789012:{muted_topic()}"
        monkeypatch.setenv(MUTED_TOPIC_ARN_VAR, muted_arn)
        store = LocalStore(tmp_path)
        group = group_pages([_failed("data.daily", "boom")])[0]
        emit(store, [group], sweep_run_id="0" * 26, legacy=True, transport=transport)
        arn = transport.calls[0].kwargs["sns_topic_arn"]
        assert arn == muted_arn
        assert arn.startswith("arn:aws:sns:"), "SNS refuses a bare topic name"


class TestTopicResolution:
    """C8. One adapter, and it names the topic the stack grants."""

    def test_pages_resolve_to_the_topic_the_stack_grants(self, monkeypatch) -> None:
        """The stack grants `sns:Publish` only on the pages and muted topics. Passing None would use
        krepis' default topic and be denied, while Telegram success kept `any_ok` True.
        """
        pages_arn = f"arn:aws:sns:us-east-1:123456789012:{pages_topic()}"
        monkeypatch.setenv(PAGES_TOPIC_ARN_VAR, pages_arn)
        assert topic_arn() == pages_arn
        assert topic_arn().rsplit(":", 1)[-1] == pages_topic()

    def test_a_bare_topic_name_is_refused(self, monkeypatch) -> None:
        monkeypatch.setenv(PAGES_TOPIC_ARN_VAR, pages_topic())
        with pytest.raises(TopicUnresolvedError, match="not an SNS topic ARN"):
            topic_arn()

    def test_a_topic_the_role_is_not_granted_is_refused(self, monkeypatch) -> None:
        monkeypatch.setenv(
            PAGES_TOPIC_ARN_VAR, "arn:aws:sns:us-east-1:123456789012:test-unwatched-topic"
        )
        with pytest.raises(TopicUnresolvedError, match="test-unwatched-topic"):
            topic_arn()

    def test_the_real_transport_refuses_to_publish_with_no_topic(self, monkeypatch) -> None:
        """Falling through to krepis' default would succeed on Telegram, so nothing would
        surface.
        """
        from crucible.alerts import _krepis_publish

        monkeypatch.delenv(PAGES_TOPIC_ARN_VAR, raising=False)
        with pytest.raises(TopicUnresolvedError, match="has no grant"):
            _krepis_publish("body", sns_topic_arn=topic_arn())


class TestCatchUp:
    """C18. The sweep's own downtime was a permanent blind spot."""

    def test_a_day_the_sweep_did_not_run_is_evaluated(self, tmp_path) -> None:
        """Without catch-up, a failure on a day the sweep was down would never page once the trading
        day moved on.
        """
        store = LocalStore(tmp_path)
        for day in (MONDAY, TUESDAY):
            _write_manifest(store, "alerts.sweep", status="ok", trading_day=day)
        _write_manifest(
            store, "data.daily", status="failed", reason="RuntimeError: boom", trading_day=WEDNESDAY
        )
        friday_night = dt.datetime(2026, 8, 28, 23, 30, tzinfo=dt.UTC)
        days = days_to_evaluate(store, friday_night)
        assert WEDNESDAY in days and THURSDAY in days
        pages = evaluate_failure(store, now=friday_night)
        assert [(p.job, p.trading_day) for p in pages] == [("data.daily", WEDNESDAY)]

    def test_a_caught_up_day_does_not_page_an_incident_already_paged(
        self, tmp_path, transport
    ) -> None:
        """A caught-up day resolves to the same incident key the missed sweep would have used."""
        store = LocalStore(tmp_path)
        for day in (MONDAY, TUESDAY):
            _write_manifest(store, "alerts.sweep", status="ok", trading_day=day)
        _write_manifest(
            store, "data.daily", status="failed", reason="RuntimeError: boom", trading_day=WEDNESDAY
        )
        friday_night = dt.datetime(2026, 8, 28, 23, 30, tzinfo=dt.UTC)
        sweep(store, now=friday_night, transport=transport, sweep_run_id="0" * 26)
        before = transport.pages
        sweep(store, now=friday_night, transport=transport, sweep_run_id="1" * 26)
        assert transport.pages == before

    def test_the_sweep_is_not_blind_for_days_before_it_first_ran(self, tmp_path) -> None:
        """A cold start has no missed days; claiming a week of them would breach the page ceiling at
        once.
        """
        store = LocalStore(tmp_path)
        assert days_to_evaluate(store, SATURDAY_NIGHT) == [FRIDAY]


class TestSweepIsWatched:
    """C11. `components.yaml` declares `alerts.sweep: absence_watched_by:
    heartbeat`. That was a claim, not a mechanism."""

    def test_the_heartbeat_pages_when_the_sweep_did_not_run(self, tmp_path, transport) -> None:
        """The sweep cannot watch itself, and a stopped sweep hides every other failure."""
        store = LocalStore(tmp_path)
        summary = heartbeat(store, now=SATURDAY_NIGHT, transport=transport, run_id="H" * 26)
        assert summary["watched_absences"] == ["alerts.sweep"]
        assert summary["bus_keys"], "§7.3: a human-only alert is invisible"
        row = json.loads(store.get_bytes(summary["bus_keys"][0]))
        assert row["condition"] == "absence"
        assert [m["job"] for m in row["members"]] == ["alerts.sweep"]
        severities = [c.kwargs["severity"] for c in transport.calls]
        assert "error" in severities, "a dead alerting path is not an info-severity footnote"

    def test_a_sweep_that_ran_raises_nothing(self, tmp_path, transport) -> None:
        store = LocalStore(tmp_path)
        _write_manifest(store, "alerts.sweep", status="ok")
        summary = heartbeat(store, now=SATURDAY_NIGHT, transport=transport, run_id="H" * 26)
        assert summary["watched_absences"] == []
        assert summary["bus_keys"] == []
        assert [c.kwargs["severity"] for c in transport.calls] == ["info"]

    def test_the_sweep_still_never_pages_for_itself(self, tmp_path) -> None:
        """The registry refuses a row that watches itself; so does this. A
        sweep that never ran cannot report itself missing."""
        from crucible.alerts import evaluate_absence

        store = LocalStore(tmp_path)
        jobs = {p.job for p in evaluate_absence(store, now=SATURDAY_NIGHT)}
        assert "alerts.sweep" not in jobs
        assert "heartbeat" not in jobs, "its declared watcher is the operator"


class TestCeiling:
    def test_the_ceiling_is_a_metric_with_a_breach_status(self) -> None:
        assert ceiling_metric(0, now=SATURDAY_NIGHT)["status"] == "OK"
        breached = ceiling_metric(PAGES_PER_MONTH_CEILING + 1, now=SATURDAY_NIGHT)
        assert breached["status"] == "BREACH"
        assert "never a reason to add a suppression" in breached["status_reason"]
        assert breached["horizon_trading_days"] == CEILING_WINDOW_TRADING_DAYS

    def test_pages_are_counted_in_groups_not_members(self, tmp_path, transport) -> None:
        """One outage is one page. Counting members would make a single bad
        Saturday read as five incidents against a two-a-month target."""
        store = LocalStore(tmp_path)
        pages = [
            _failed(job, "RuntimeError: data source yfinance is down")
            for job in ("data.daily", "report", "drift")
        ]
        emit(store, group_pages(pages), sweep_run_id="0" * 26, transport=transport)
        assert pages_in_window(store, now=SATURDAY_NIGHT) == 1

    def test_pages_are_counted_in_incidents_not_observations(self, tmp_path, transport) -> None:
        """Three nightly sweeps over one unchanged failure are one page, not three."""
        store = LocalStore(tmp_path)
        groups = group_pages([_failed("data.daily", "RuntimeError: yfinance is down")])
        for index in range(3):
            emit(store, groups, sweep_run_id=f"{index}" * 26, transport=transport)
        assert pages_in_window(store, now=SATURDAY_NIGHT) == 1
        assert (
            ceiling_metric(pages_in_window(store, now=SATURDAY_NIGHT), now=SATURDAY_NIGHT)["status"]
            == "OK"
        )


class TestHeartbeat:
    def test_it_reports_the_week_and_goes_out_on_the_pages_channel(
        self, tmp_path, transport
    ) -> None:
        """The heartbeat uses the pages' own channel; on another channel it would prove nothing
        about pages.
        """
        store = LocalStore(tmp_path)
        _write_manifest(store, "alerts.sweep", status="ok")
        _write_manifest(store, "data.daily", status="ok", cost=0.25)
        _write_manifest(store, "report", status="failed", reason="boom")
        summary = heartbeat(store, now=SATURDAY_NIGHT, transport=transport)
        assert summary["runs_ok"] == 2
        assert summary["runs_failed"] == 1
        assert summary["cost_usd"] == 0.25
        assert transport.pages == 1
        assert "alive" in transport.calls[0].message

    def test_an_info_heartbeat_goes_to_the_console_not_to_telegram(
        self, tmp_path, transport
    ) -> None:
        """The info heartbeat is console-only and names this run's manifest, the durable surface
        krepis requires before it will skip Telegram.
        """
        from krepis.alerts import DESTINATION_CONSOLE_ONLY

        store = LocalStore(tmp_path)
        _write_manifest(store, "alerts.sweep", status="ok")
        heartbeat(store, now=SATURDAY_NIGHT, transport=transport)
        kwargs = transport.calls[0].kwargs
        assert kwargs["severity"] == "info"
        assert kwargs["destination"] == DESTINATION_CONSOLE_ONLY
        assert kwargs["console_artifact"].endswith("/run.json")
        assert "/runs/heartbeat/" in kwargs["console_artifact"]

    def test_an_error_heartbeat_still_reaches_the_operator_chat(self, tmp_path, transport) -> None:
        """Each cause of the error form is a real finding, so it pages."""
        from krepis.alerts import DESTINATION_OPERATOR_CHAT

        store = LocalStore(tmp_path)
        summary = heartbeat(store, now=SATURDAY_NIGHT, transport=transport, run_id="H" * 26)
        heartbeat_call = next(c for c in transport.calls if "alive" in c.message)
        assert summary["watched_absences"], "fixture no longer makes the sweep absent"
        assert heartbeat_call.kwargs["severity"] == "error"
        assert heartbeat_call.kwargs["destination"] == DESTINATION_OPERATOR_CHAT

    def test_an_unreadable_manifest_counts_as_failed_not_as_absent(
        self, tmp_path, transport
    ) -> None:
        """Dropping it would make the heartbeat read healthier the worse
        things got."""
        store = LocalStore(tmp_path)
        store.put_bytes(manifest_key("data.daily", FRIDAY.isoformat()), b"{oops")
        assert heartbeat(store, now=SATURDAY_NIGHT, transport=transport)["runs_failed"] == 1

    def test_discriminated_manifests_are_counted_not_dropped(self, tmp_path, transport) -> None:
        """Manifests with a discriminator have five key segments, not four; the weekly counts and
        spend must include both shapes.
        """
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="ok", cost=0.25)
        _write_manifest(store, "experiment.run", status="ok", cost=1.5, discriminator="r")
        _write_manifest(
            store, "experiment.run", status="failed", reason="boom", cost=0.75, discriminator="m"
        )
        ok, failed, spend = _week_summary(store, FRIDAY)
        assert ok == 2
        assert failed == 1
        assert spend == pytest.approx(2.5)


class TestSweep:
    def test_it_evaluates_both_conditions_and_pages_once_per_cause(
        self, tmp_path, transport
    ) -> None:
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="failed", reason="RuntimeError: boom")
        result = sweep(store, now=SATURDAY_NIGHT, transport=transport, sweep_run_id="0" * 26)
        # One group for every job with no manifest, plus the data.daily failure.
        assert result["pages_emitted"] == 2
        assert result["members"] > 2
        assert transport.pages == 2

    def test_pages_emitted_counts_what_was_sent_not_what_was_seen(
        self, tmp_path, transport
    ) -> None:
        """A second sweep over the same open incidents sends nothing and must report zero."""
        store = LocalStore(tmp_path)
        _write_manifest(store, "data.daily", status="failed", reason="RuntimeError: boom")
        sweep(store, now=SATURDAY_NIGHT, transport=transport, sweep_run_id="0" * 26)
        again = sweep(store, now=SATURDAY_NIGHT, transport=transport, sweep_run_id="1" * 26)
        assert again["pages_emitted"] == 0
        assert again["incidents_open"] == 2
        assert transport.pages == 2


class TestTopicNamesRaiseOnUnset:
    """An unset topic name must raise, or a page would silently go nowhere."""

    def test_muted_topic_raises_when_unset(self, monkeypatch) -> None:
        monkeypatch.delenv(MUTED_TOPIC_VAR, raising=False)
        with pytest.raises(RuntimeError, match=MUTED_TOPIC_VAR):
            muted_topic()

    def test_muted_topic_raises_when_empty(self, monkeypatch) -> None:
        monkeypatch.setenv(MUTED_TOPIC_VAR, "")
        with pytest.raises(RuntimeError, match=MUTED_TOPIC_VAR):
            muted_topic()

    def test_pages_topic_raises_when_unset(self, monkeypatch) -> None:
        monkeypatch.delenv(PAGES_TOPIC_VAR, raising=False)
        with pytest.raises(RuntimeError, match=PAGES_TOPIC_VAR):
            pages_topic()

    def test_pages_topic_raises_when_empty(self, monkeypatch) -> None:
        monkeypatch.setenv(PAGES_TOPIC_VAR, "")
        with pytest.raises(RuntimeError, match=PAGES_TOPIC_VAR):
            pages_topic()
