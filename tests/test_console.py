"""The console's component-state classifier and the page it renders. The classifier must never
render missing evidence as green, so most tests give it little or nothing to read.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.components import Component, Deadline, load_registry
from crucible.console import STATES, build_page, classify, render_html
from crucible.console.render import (
    ATTRIBUTION_STATUSES,
    STATUS_COLORS,
    _read_representative_manifest,
    _state_class,
    classify_registry,
    write_page,
)
from crucible.keys import attribution_key, champion_key, morning_report_key
from crucible.manifest import manifest_key
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 8, 28)
SATURDAY_NIGHT = dt.datetime(2026, 8, 29, 23, 30, tzinfo=dt.UTC)
DURING_SESSION = dt.datetime(2026, 8, 28, 20, 30, tzinfo=dt.UTC)  # 16:30 ET Friday


def _component(**over) -> Component:
    base = dict(
        name="data.daily",
        description="d",
        lifecycle="ACTIVE",
        signals={k: None for k in ("execution", "cost", "resource", "lineage", "outcome")},
        log_location="/crucible/data.daily",
        log_retention_days=90,
        alert_channel="telegram:crucible-pages",
        console_surface="crucible/runs",
        artifact_retention="forever",
        schedule="weekdays after close",
        deadline=Deadline(anchor="close_plus", cadence="daily", offset_hours=3),
    )
    base.update(over)
    return Component(**base)


def _manifest(status="ok", reason="", attempts=1, metrics=None):
    return {
        "run_id": "01JG0000000000000000000001",
        "trading_day": FRIDAY.isoformat(),
        "status": status,
        "reason": reason,
        "cost_usd": 0.5,
        "attempts": [{"n": i + 1, "reason": "initial"} for i in range(attempts)],
        "metrics": metrics or [],
    }


def _metric(name: str, status: str) -> dict:
    return {"name": name, "status": status, "value": None, "unit": "ratio"}


class TestVocabulary:
    def test_there_are_exactly_fourteen(self) -> None:
        assert len(STATES) == 14
        assert len(set(STATES)) == 14

    def test_the_fifteenth_state_escape_hatches_are_absent(self) -> None:
        """UNKNOWN, OTHER, PENDING and N/A are the fall-through the
        vocabulary exists to remove."""
        assert not ({"UNKNOWN", "OTHER", "PENDING", "N/A"} & set(STATES))

    def test_a_state_outside_the_vocabulary_is_refused(self) -> None:
        from crucible.console.classify import Classification

        with pytest.raises(ValueError, match="closed vocabulary"):
            Classification("x", "PROBABLY_FINE", "because")

    def test_a_classification_without_a_reason_is_refused(self) -> None:
        """A dot that cannot say how it knows is not trustworthy."""
        from crucible.console.classify import Classification

        with pytest.raises(ValueError, match="no reason"):
            Classification("x", "HEALTHY", "  ")


class TestClassifier:
    def test_an_ok_manifest_is_healthy(self) -> None:
        c = classify(_component(), _manifest(), now=SATURDAY_NIGHT)
        assert c.state == "HEALTHY"

    def test_a_retried_success_says_so(self) -> None:
        c = classify(_component(), _manifest(attempts=2), now=SATURDAY_NIGHT)
        assert c.state == "HEALTHY"
        assert "retry" in c.reason

    def test_a_failed_manifest_is_failed_and_carries_its_cause(self) -> None:
        c = classify(_component(), _manifest("failed", "RuntimeError: boom"), now=SATURDAY_NIGHT)
        assert c.state == "FAILED"
        assert "boom" in c.reason

    def test_a_status_outside_the_closed_set_is_unreported_not_a_guess(self) -> None:
        """An unreadable outcome is neither green nor a failure."""
        c = classify(_component(), _manifest("degraded"), now=SATURDAY_NIGHT)
        assert c.state == "UNREPORTED"

    def test_a_scheduled_job_past_its_deadline_with_no_run_is_missed(self) -> None:
        c = classify(_component(), None, now=SATURDAY_NIGHT, history=True)
        assert c.state == "MISSED"
        assert "upstream of the component" in c.reason

    def test_a_job_that_has_never_run_is_never_ran_not_missed(self) -> None:
        """Collapsing them reports a defect as a decision, or the reverse."""
        c = classify(_component(), None, now=SATURDAY_NIGHT, history=False)
        assert c.state == "NEVER_RAN"

    def test_before_the_deadline_it_is_running_not_missed(self) -> None:
        c = classify(_component(), None, now=DURING_SESSION, history=True)
        assert c.state == "RUNNING"

    def test_an_on_demand_job_is_armed_not_missed(self) -> None:
        """An on-demand job has no deadline, so its silence says nothing."""
        c = classify(
            _component(name="explain", schedule=None, deadline=None), None, now=SATURDAY_NIGHT
        )
        assert c.state == "ARMED"

    def test_disabled_is_declared_never_inferred(self) -> None:
        c = classify(_component(lifecycle="DISABLED"), None, now=SATURDAY_NIGHT)
        assert c.state == "DISABLED"
        assert "not a defect" in c.reason

    def test_retired_is_declared_and_the_row_persists(self) -> None:
        c = classify(_component(lifecycle="RETIRED"), None, now=SATURDAY_NIGHT)
        assert c.state == "RETIRED"

    def test_a_disabled_component_is_not_evaluated_against_its_deadline(self) -> None:
        """Declared lifecycle is read first, or a component turned off on purpose would page."""
        state = classify(_component(lifecycle="DISABLED"), None, now=SATURDAY_NIGHT).state
        assert state != "MISSED"

    def test_an_ok_run_with_every_metric_unreported_is_not_healthy(self) -> None:
        """A `status: ok` manifest whose metrics all lack a value must not render green. This backs
        up any producer that does not refuse to write one.
        """
        manifest = _manifest(
            metrics=[
                _metric("feature_psi_max_ratio", "UNREPORTED"),
                _metric("ic_decay_ratio", "UNREPORTED"),
            ]
        )
        c = classify(_component(), manifest, now=SATURDAY_NIGHT)
        assert c.state == "UNREPORTED"
        assert "feature_psi_max_ratio" in c.reason and "ic_decay_ratio" in c.reason

    def test_an_ok_run_with_some_metrics_unreported_is_degraded_not_healthy(self) -> None:
        """Two of three metrics have no value: the run measured something, but HEALTHY would hide
        the gap.
        """
        manifest = _manifest(
            metrics=[
                _metric("feature_psi_max_ratio", "UNREPORTED"),
                _metric("prediction_psi_ratio", "OK"),
                _metric("ic_decay_ratio", "UNREPORTED"),
            ]
        )
        c = classify(_component(), manifest, now=SATURDAY_NIGHT)
        assert c.state == "DEGRADED"
        assert "feature_psi_max_ratio" in c.reason and "ic_decay_ratio" in c.reason
        assert "prediction_psi_ratio" not in c.reason

    def test_an_ok_run_with_no_unreported_metrics_is_still_healthy(self) -> None:
        """The new branches must not fire when there is nothing to flag."""
        manifest = _manifest(metrics=[_metric("prediction_psi_ratio", "OK")])
        assert classify(_component(), manifest, now=SATURDAY_NIGHT).state == "HEALTHY"

    def test_an_ok_run_with_a_breach_metric_is_not_healthy(self) -> None:
        """A run can exit `ok` while one of its metrics is in BREACH; the metric must win."""
        manifest = _manifest(
            metrics=[
                _metric("pages_per_20_trading_days", "OK"),
                _metric("release_objects_unlocked", "BREACH"),
            ]
        )
        c = classify(_component(), manifest, now=SATURDAY_NIGHT)
        assert c.state != "HEALTHY"
        assert c.state == "DEGRADED"
        assert "release_objects_unlocked" in c.reason
        assert "pages_per_20_trading_days" not in c.reason

    def test_a_breach_and_an_unreported_metric_together_name_both(self) -> None:
        manifest = _manifest(
            metrics=[
                _metric("release_objects_unlocked", "BREACH"),
                _metric("some_other_metric", "UNREPORTED"),
            ]
        )
        c = classify(_component(), manifest, now=SATURDAY_NIGHT)
        assert c.state == "DEGRADED"
        assert "release_objects_unlocked" in c.reason
        assert "some_other_metric" in c.reason

    def test_the_real_alerts_sweep_component_with_a_breach_metric_is_not_healthy(self) -> None:
        """The same rule against the real `alerts.sweep` registry row, not a stand-in."""
        component = load_registry()["alerts.sweep"]
        manifest = _manifest(
            metrics=[
                _metric("pages_emitted", "OK"),
                _metric("release_objects_unlocked", "BREACH"),
            ]
        )
        c = classify(component, manifest, now=SATURDAY_NIGHT)
        assert c.state != "HEALTHY"
        assert "release_objects_unlocked" in c.reason


class TestPage:
    def test_the_population_is_the_whole_registry_with_discriminated_writers_expanded(
        self, tmp_path
    ) -> None:
        """`experiment.run` and `experiment.grade` each add one row per dispatchable slot, not one
        per job.
        """
        from crucible.console.render import _discriminated_slots
        from crucible.weekly import ARC_SLOT_JOBS

        store = LocalStore(tmp_path)
        page = build_page(store, now=SATURDAY_NIGHT)
        registry = load_registry()
        slots = _discriminated_slots()
        expected_population = len(registry) + len(ARC_SLOT_JOBS) * (len(slots) - 1)
        assert page.population == expected_population
        expected_components = (set(registry) - ARC_SLOT_JOBS) | {
            f"{job}[{slot}]" for job in ARC_SLOT_JOBS for slot in slots
        }
        assert {r["component"] for r in page.rows} == expected_components

    def test_every_row_resolves_to_a_member_of_the_vocabulary(self, tmp_path) -> None:
        """The totality invariant: no default branch, no `else: HEALTHY`."""
        page = build_page(LocalStore(tmp_path), now=SATURDAY_NIGHT)
        assert all(r["state"] in STATES for r in page.rows)

    def test_an_empty_store_reports_no_healthy_rows(self, tmp_path) -> None:
        """The single most important property: nothing ran, so nothing is
        green."""
        page = build_page(LocalStore(tmp_path), now=SATURDAY_NIGHT)
        assert not [r for r in page.rows if r["state"] == "HEALTHY"]

    def test_the_transparency_gap_count_is_published(self, tmp_path) -> None:
        """Without this number, a page could report no gaps only because it never counted them."""
        page = build_page(LocalStore(tmp_path), now=SATURDAY_NIGHT)
        assert page.unreported == 0
        assert "transparency gap" in render_html(page)

    def test_the_collapse_reader_still_prefers_a_failed_manifest_over_a_healthy_sibling(
        self, tmp_path
    ) -> None:
        """Jobs without slots, and `alerts.sweep`, still collapse to one manifest, where `failed`
        must beat `ok`. Called directly because `build_page` no longer uses it for the slot jobs.
        """
        store = LocalStore(tmp_path)
        for slot, status, reason in (("u", "ok", ""), ("r", "failed", "boom"), ("s", "ok", "")):
            store.put_bytes(
                manifest_key("experiment.run", FRIDAY.isoformat(), discriminator=slot),
                json.dumps(
                    {
                        "job": "experiment.run",
                        "trading_day": FRIDAY.isoformat(),
                        "status": status,
                        "reason": reason,
                        "cost_usd": 0.0,
                        "run_id": "01JG0000000000000000000001",
                        "discriminator": slot,
                    }
                ).encode(),
            )
        read = _read_representative_manifest(store, "experiment.run", FRIDAY.isoformat())
        assert read.problem is None
        assert read.manifest["status"] == "failed"
        assert read.manifest["discriminator"] == "r"

    def test_deploys_appear_beside_runs(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("deploy", FRIDAY.isoformat()),
            json.dumps(
                {
                    "job": "deploy",
                    "trading_day": FRIDAY.isoformat(),
                    "status": "ok",
                    "reason": "",
                    "release_sha": "a" * 40,
                    "run_id": "01JG0000000000000000000009",
                    "cost_usd": 0.0,
                }
            ).encode(),
        )
        page = build_page(store, now=SATURDAY_NIGHT)
        assert [d["status"] for d in page.deploys] == ["ok"]

    def test_the_weeks_cost_is_summed_from_the_manifests(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        for job, cost in (("data.daily", 0.25), ("report", 1.5)):
            store.put_bytes(
                manifest_key(job, FRIDAY.isoformat()),
                json.dumps(
                    {
                        "job": job,
                        "trading_day": FRIDAY.isoformat(),
                        "status": "ok",
                        "reason": "",
                        "cost_usd": cost,
                        "run_id": "01JG0000000000000000000001",
                    }
                ).encode(),
            )
        assert build_page(store, now=SATURDAY_NIGHT).week_cost_usd == 1.75

    def test_the_weeks_cost_includes_discriminated_manifests(self, tmp_path) -> None:
        """Manifests with a discriminator have five key segments, not four; the cost roll-up must
        count both shapes.
        """
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("data.daily", FRIDAY.isoformat()),
            json.dumps(
                {
                    "job": "data.daily",
                    "trading_day": FRIDAY.isoformat(),
                    "status": "ok",
                    "reason": "",
                    "cost_usd": 0.25,
                    "run_id": "01JG0000000000000000000001",
                }
            ).encode(),
        )
        store.put_bytes(
            manifest_key("experiment.run", FRIDAY.isoformat(), discriminator="r"),
            json.dumps(
                {
                    "job": "experiment.run",
                    "trading_day": FRIDAY.isoformat(),
                    "status": "ok",
                    "reason": "",
                    "cost_usd": 1.5,
                    "run_id": "01JG0000000000000000000002",
                }
            ).encode(),
        )
        assert build_page(store, now=SATURDAY_NIGHT).week_cost_usd == 1.75

    def test_a_missing_attribution_artifact_says_so_rather_than_showing_zeros(
        self, tmp_path
    ) -> None:
        html = render_html(build_page(LocalStore(tmp_path), now=SATURDAY_NIGHT))
        assert "No attribution artifact" in html

    def test_the_page_serves_json_beside_the_html(self, tmp_path) -> None:
        """Without the JSON, the next automated reader would scrape numbers out of the HTML."""
        store = LocalStore(tmp_path)
        # Take every key `write_page` returns, since the phase ladder is written beside the page and
        # JSON.
        page = build_page(store, now=SATURDAY_NIGHT)
        keys = write_page(store, page)
        json_key = keys[1]
        assert all(store.exists(k) for k in keys)
        assert json.loads(store.get_bytes(json_key))["population"] == page.population

    def test_the_transparency_gap_count_sees_metric_statuses_not_only_component_states(
        self, tmp_path
    ) -> None:
        """A DEGRADED component can hold unmeasured metrics, so counting only UNREPORTED components
        could read 0 while metrics are missing.
        """
        store = LocalStore(tmp_path)
        registry = load_registry()
        name = next(iter(registry))
        store.put_bytes(
            manifest_key(name, FRIDAY.isoformat()),
            json.dumps(
                {
                    "job": name,
                    "trading_day": FRIDAY.isoformat(),
                    "status": "ok",
                    "reason": "",
                    "cost_usd": 0.0,
                    "run_id": "01JG0000000000000000000001",
                    "metrics": [
                        {"name": "a_ratio", "status": "UNREPORTED", "value": None, "unit": "ratio"},
                        {"name": "b_ratio", "status": "OK", "value": 0.01, "unit": "ratio"},
                        {"name": "c_ratio", "status": "UNREPORTED", "value": None, "unit": "ratio"},
                    ],
                }
            ).encode(),
        )
        page = build_page(store, registry=registry, now=SATURDAY_NIGHT)
        row = next(r for r in page.rows if r["component"] == name)
        assert row["state"] == "DEGRADED"  # not counted as UNREPORTED itself
        assert page.unreported == 2  # the two blind metrics are counted anyway

    def test_the_render_escapes_what_it_puts_in_the_page(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("data.daily", FRIDAY.isoformat()),
            json.dumps(
                {
                    "job": "data.daily",
                    "trading_day": FRIDAY.isoformat(),
                    "status": "failed",
                    "reason": "<script>alert(1)</script>",
                    "run_id": "01JG0000000000000000000001",
                    "cost_usd": 0.0,
                }
            ).encode(),
        )
        html = render_html(build_page(store, now=SATURDAY_NIGHT))
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_the_attribution_tables_own_statuses_render_with_a_stylesheet_rule(
        self, tmp_path
    ) -> None:
        """Attribution statuses differ from component states; without their own CSS rules an
        unmeasured report card looks the same as a green one.
        """
        store = LocalStore(tmp_path)
        store.put_bytes(
            f"report/{FRIDAY.isoformat()}/attribution.json",
            json.dumps(
                {
                    "rows": [
                        {
                            "name": "data_freshness",
                            "value": None,
                            "unit": None,
                            "status": "N/A-NOT-RUN",
                            "status_reason": "not run this week",
                        },
                        {
                            "name": "signal_ic",
                            "value": None,
                            "unit": None,
                            "status": "N/A-NOT-IMPL",
                            "status_reason": "track A not built",
                        },
                        {
                            "name": "prediction_ic",
                            "value": 0.04,
                            "unit": "ratio",
                            "status": "OK",
                            "status_reason": "within band",
                        },
                        {
                            "name": "portfolio_alpha",
                            "value": 0.30,
                            "unit": "ratio",
                            "status": "BREACH",
                            "status_reason": "over band",
                        },
                        {
                            "name": "execution_shortfall",
                            "value": None,
                            "unit": None,
                            "status": "RED",
                            "status_reason": "critical",
                        },
                        {
                            "name": "contamination_attestation",
                            "value": 1.0,
                            "unit": "ratio",
                            "status": "GREEN",
                            "status_reason": "clean",
                        },
                        # Statuses `krepis.metrics.derive_status` can return and `crucible.report`
                        # therefore writes; one missing from `ATTRIBUTION_STATUSES` would make
                        # `_state_class` raise and take the console down.
                        {
                            "name": "signal_ic",
                            "value": 0.02,
                            "unit": "ratio",
                            "status": "WATCH",
                            "status_reason": "between the floor and half of it",
                        },
                        {
                            "name": "prediction_ic",
                            "value": None,
                            "unit": None,
                            "status": "N/A-LOW-N",
                            "status_reason": "2 of 6 sessions settled",
                        },
                        {
                            "name": "universe_coverage",
                            "value": None,
                            "unit": None,
                            "status": "N/A-MISSING-INPUT",
                            "status_reason": "features/v3/2026-08-28.parquet is absent",
                        },
                    ]
                }
            ).encode(),
        )
        html = render_html(build_page(store, now=SATURDAY_NIGHT))
        for status in ATTRIBUTION_STATUSES:
            assert f".s-{status} {{" in html, f"no stylesheet rule rendered for {status!r}"
            assert f'class="state s-{status}"' in html, f"{status!r} did not render at all"

    def test_status_colors_covers_every_declared_status(self) -> None:
        """The same check `render.py` makes at import: every component state and attribution status
        needs a color, or it renders with none.
        """
        assert set(STATES) <= set(STATUS_COLORS)
        assert set(ATTRIBUTION_STATUSES) <= set(STATUS_COLORS)

    def test_a_status_with_no_registered_color_is_refused_not_rendered_plain(self) -> None:
        """A status missing from `STATUS_COLORS` raises instead of rendering without a CSS rule."""
        with pytest.raises(KeyError, match="no entry in STATUS_COLORS"):
            _state_class("SOMETHING_NOBODY_REGISTERED")


class TestPerWriterRows:
    """One console row per slot, so a failed slot and a healthy one never read as one status."""

    def _experiment_run_component(self) -> Component:
        return load_registry()["experiment.run"]

    def _manifest_for(self, status: str, run_id: str, reason: str = "") -> dict:
        return {
            "job": "experiment.run",
            "trading_day": FRIDAY.isoformat(),
            "status": status,
            "reason": reason,
            "cost_usd": 0.1,
            "run_id": run_id,
        }

    def test_a_failed_slot_is_visible_when_its_siblings_are_ok(self, tmp_path) -> None:
        """A failed slot gets its own row instead of being masked by a healthy sibling."""
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("experiment.run", FRIDAY.isoformat(), discriminator="u"),
            json.dumps(self._manifest_for("ok", "01JG000000000000000000000U")).encode(),
        )
        store.put_bytes(
            manifest_key("experiment.run", FRIDAY.isoformat(), discriminator="r"),
            json.dumps(self._manifest_for("failed", "01JG000000000000000000000R", "boom")).encode(),
        )
        page = build_page(store, now=SATURDAY_NIGHT)
        rows_by_component = {r["component"]: r for r in page.rows}
        # Two DISTINCT rows, not one collapsed row.
        assert "experiment.run[u]" in rows_by_component
        assert "experiment.run[r]" in rows_by_component
        assert "experiment.run" not in rows_by_component
        # The healthy slot reads HEALTHY on its OWN row...
        assert rows_by_component["experiment.run[u]"]["state"] == "HEALTHY"
        assert rows_by_component["experiment.run[u]"]["run_id"] == "01JG000000000000000000000U"
        # ...and is not masked by, nor does it mask, the failed sibling.
        assert rows_by_component["experiment.run[r]"]["state"] == "FAILED"
        assert rows_by_component["experiment.run[r]"]["run_id"] == "01JG000000000000000000000R"
        assert "boom" in rows_by_component["experiment.run[r]"]["reason"]

    def test_a_job_with_no_discriminator_still_renders_exactly_one_row(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("data.daily", FRIDAY.isoformat()), json.dumps(_manifest()).encode()
        )
        page = build_page(store, now=SATURDAY_NIGHT)
        matches = [r for r in page.rows if r["component"] == "data.daily"]
        assert len(matches) == 1
        assert matches[0]["state"] == "HEALTHY"

    def test_an_empty_prefix_renders_one_row_per_expected_slot_never_healthy(
        self, tmp_path
    ) -> None:
        """With no manifest at all, every expected slot still gets a row, and none is HEALTHY."""
        from crucible.console.render import _discriminated_slots

        store = LocalStore(tmp_path)
        page = build_page(store, now=SATURDAY_NIGHT)
        slots = _discriminated_slots()
        run_rows = {
            r["component"]: r for r in page.rows if r["component"].startswith("experiment.run[")
        }
        assert set(run_rows) == {f"experiment.run[{slot}]" for slot in slots}
        assert all(row["state"] != "HEALTHY" for row in run_rows.values())

    def test_the_row_count_is_not_hand_listed_it_grows_with_dispatchable_slots(
        self, tmp_path, monkeypatch
    ) -> None:
        """Rows come from `dispatchable_slots()`, not a list kept in the renderer."""
        import crucible.console.render as render_mod
        from crucible.slots import SLOTS

        monkeypatch.setattr(
            render_mod, "dispatchable_slots", lambda: dict.fromkeys(SLOTS, object())
        )
        store = LocalStore(tmp_path)
        for slot in SLOTS:
            store.put_bytes(
                manifest_key("experiment.run", FRIDAY.isoformat(), discriminator=slot),
                json.dumps(
                    self._manifest_for("ok", f"01JG00000000000000000000{slot.upper()}")
                ).encode(),
            )
        page = build_page(store, now=SATURDAY_NIGHT)
        run_rows = {
            r["component"] for r in page.rows if r["component"].startswith("experiment.run[")
        }
        assert run_rows == {f"experiment.run[{slot}]" for slot in SLOTS}

    def test_a_failed_slot_manifest_is_masked_by_a_healthy_sibling_before_the_fix(
        self, tmp_path
    ) -> None:
        """Shows what the collapse reader loses: over a whole `experiment.run` prefix it returns one
        manifest and drops the healthy slot. That is why slot jobs do not render through it.
        """
        from crucible.console.render import _read_representative_manifest

        store = LocalStore(tmp_path)
        store.put_bytes(
            manifest_key("experiment.run", FRIDAY.isoformat(), discriminator="u"),
            json.dumps(self._manifest_for("ok", "01JG000000000000000000000U")).encode(),
        )
        store.put_bytes(
            manifest_key("experiment.run", FRIDAY.isoformat(), discriminator="r"),
            json.dumps(self._manifest_for("failed", "01JG000000000000000000000R", "boom")).encode(),
        )
        read = _read_representative_manifest(store, "experiment.run", FRIDAY.isoformat())
        # One manifest speaks for the whole job; the healthy slot's run_id is lost.
        assert read.manifest["run_id"] == "01JG000000000000000000000R"
        assert read.manifest["run_id"] != "01JG000000000000000000000U"


class TestUnreadableArtifacts:
    """A manifest prefix also holds other files, such as a delivered `message.txt`, and no single
    unreadable artifact may cost the whole page.
    """

    CALENDAR_DATE = "2026-08-29"
    MANIFEST_KEY = manifest_key("report.morning", FRIDAY.isoformat())

    def _registry(self) -> dict:
        return {
            "report.morning": _component(name="report.morning"),
            "data.daily": _component(name="data.daily"),
        }

    def _classify(self, store) -> dict:
        classifications, _ = classify_registry(
            store, self._registry(), now=SATURDAY_NIGHT, trading_day=FRIDAY
        )
        return classifications

    def test_evidence_filed_beside_a_manifest_is_not_read_as_a_manifest(self, tmp_path) -> None:
        """The reproduction. `message.txt` sits under the same prefix as
        `run.json` and is not JSON; the row classifies from `run.json`."""
        store = LocalStore(tmp_path)
        store.put_bytes(self.MANIFEST_KEY, json.dumps(_manifest()).encode())
        store.put_bytes(
            morning_report_key(FRIDAY.isoformat(), self.CALENDAR_DATE),
            b"Good morning. Board: 14 of 23 clauses met.\n",
        )
        read = _read_representative_manifest(store, "report.morning", FRIDAY.isoformat())
        assert read.problem is None
        assert read.manifest["status"] == "ok"
        assert self._classify(store)["report.morning"].state == "HEALTHY"

    def test_a_zero_byte_manifest_is_unreadable_and_names_its_key(self, tmp_path) -> None:
        """An interrupted write reads UNREPORTED. MISSED would send an operator to the trigger."""
        store = LocalStore(tmp_path)
        store.put_bytes(self.MANIFEST_KEY, b"")
        read = _read_representative_manifest(store, "report.morning", FRIDAY.isoformat())
        assert read.manifest is None
        assert self.MANIFEST_KEY in read.problem
        classification = self._classify(store)["report.morning"]
        assert classification.state == "UNREPORTED"
        assert self.MANIFEST_KEY in classification.reason

    def test_a_manifest_that_is_a_list_is_unreadable_not_an_empty_object(self, tmp_path) -> None:
        """`[]` is valid JSON but has no `.get`, so the reader must refuse it."""
        store = LocalStore(tmp_path)
        store.put_bytes(self.MANIFEST_KEY, b"[]")
        read = _read_representative_manifest(store, "report.morning", FRIDAY.isoformat())
        assert read.manifest is None
        assert "not an object with fields" in read.problem
        classification = self._classify(store)["report.morning"]
        assert classification.state == "UNREPORTED"
        assert self.MANIFEST_KEY in classification.reason

    def test_one_unreadable_manifest_does_not_cost_the_other_rows(self, tmp_path) -> None:
        """The page still renders, every other component still classifies, and the fault is on the
        page.
        """
        store = LocalStore(tmp_path)
        store.put_bytes(self.MANIFEST_KEY, b"")
        store.put_bytes(
            manifest_key("data.daily", FRIDAY.isoformat()), json.dumps(_manifest()).encode()
        )
        # The real registry, so the phase ladder is exercised too.
        page = build_page(store, now=SATURDAY_NIGHT)
        states = {row["component"]: row["state"] for row in page.rows}
        assert len(states) > 2
        assert states["report.morning"] == "UNREPORTED"
        assert states["data.daily"] == "HEALTHY"
        # Once, not twice: the component's prefix and the week-cost listing both reach the same
        # object.
        assert [entry["key"] for entry in page.unreadable] == [self.MANIFEST_KEY]
        html = render_html(page)
        assert "Unreadable artifacts" in html
        assert self.MANIFEST_KEY in html

    def test_an_unreadable_champion_pointer_is_not_an_absent_one(self, tmp_path) -> None:
        """Rendering a corrupt pointer as `no pointer written` would say the slot never promoted."""
        store = LocalStore(tmp_path)
        store.put_bytes(champion_key("u"), b"{not json")
        page = build_page(store, now=SATURDAY_NIGHT)
        # The fault has its own field; the pointer slot is None, never a document holding reader
        # state.
        assert page.champions["u"] is None
        assert page.champion_faults["u"]
        assert "r" not in page.champion_faults
        assert page.champions["r"] is None
        assert champion_key("u") in {entry["key"] for entry in page.unreadable}
        assert "unreadable" in render_html(page)

    def test_a_champion_pointer_that_parses_but_does_not_conform_is_unreadable(
        self, tmp_path
    ) -> None:
        """A pointer missing a required field must be reported as unreadable, not shown as a
        champion with no `arm_id`.
        """
        store = LocalStore(tmp_path)
        store.put_bytes(
            champion_key("u"),
            json.dumps({"schema_version": "champion_pointer.v1", "slot": "u"}).encode(),
        )
        page = build_page(store, now=SATURDAY_NIGHT)
        assert page.champions["u"] is None
        assert "does not conform to a champion pointer" in page.champion_faults["u"]
        assert champion_key("u") in {entry["key"] for entry in page.unreadable}

    def test_an_attribution_artifact_with_a_wrong_typed_rows_field(self, tmp_path) -> None:
        """It parses, but `rows` is a string, which must not crash the renderer."""
        store = LocalStore(tmp_path)
        store.put_bytes(
            attribution_key(FRIDAY.isoformat()), json.dumps({"rows": "five rows"}).encode()
        )
        page = build_page(store, now=SATURDAY_NIGHT)
        assert page.attribution == []
        fault = next(e for e in page.unreadable if e["key"] == attribution_key(FRIDAY.isoformat()))
        assert "not list" in fault["fault"]
        assert "corrupt artifact, not an absent one" in render_html(page)

    def test_an_unreadable_manifest_in_the_week_window_is_not_silently_free(self, tmp_path) -> None:
        """The week-cost roll-up reads the same manifests. A hole nobody
        publishes reads as $0 spent, which is principle 7 exactly."""
        store = LocalStore(tmp_path)
        store.put_bytes(manifest_key("deploy", FRIDAY.isoformat()), b"{truncated")
        page = build_page(store, now=SATURDAY_NIGHT)
        assert page.week_cost_usd == 0.0
        assert manifest_key("deploy", FRIDAY.isoformat()) in {e["key"] for e in page.unreadable}
