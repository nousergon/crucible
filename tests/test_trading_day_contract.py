"""Every artifact key and date field binds to a trading day, not a calendar day."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from crucible.calendar import (
    NonTradingDayKeyError,
    assert_trading_day,
    is_trading_day,
    resolve_trading_day,
)
from crucible.store import LocalStore

# A full NYSE session and the weekend after it, fixed so the subject does not move with the clock.
FRIDAY = dt.date(2026, 8, 28)
SATURDAY = dt.date(2026, 8, 29)
SUNDAY = dt.date(2026, 8, 30)

# Independence Day 2026 is a Saturday, observed on Friday 2026-07-03: a weekday that is not a
# trading day, which a `weekday() < 5` check gets wrong.
OBSERVED_HOLIDAY = dt.date(2026, 7, 3)
DAY_BEFORE_OBSERVED_HOLIDAY = dt.date(2026, 7, 2)


class TestResolution:
    def test_a_saturday_resolves_to_friday(self) -> None:
        """A Saturday weekly run is keyed to Friday's close."""
        saturday_10am = dt.datetime(2026, 8, 29, 10, 0)
        assert resolve_trading_day(saturday_10am) == FRIDAY

    def test_a_sunday_also_resolves_to_friday(self) -> None:
        assert resolve_trading_day(dt.datetime(2026, 8, 30, 10, 0)) == FRIDAY

    def test_a_weekday_holiday_resolves_backward_past_it(self) -> None:
        """A run on the closed Friday binds to Thursday 07-02."""
        assert not is_trading_day(OBSERVED_HOLIDAY)
        assert resolve_trading_day(dt.datetime(2026, 7, 3, 10, 0)) == DAY_BEFORE_OBSERVED_HOLIDAY

    def test_before_the_close_resolves_to_the_prior_session(self) -> None:
        """At 09:00 today's session has no data yet, so a morning job binds to the previous one."""
        assert resolve_trading_day(dt.datetime(2026, 8, 28, 9, 0)) == dt.date(2026, 8, 27)

    def test_after_the_close_resolves_to_the_same_session(self) -> None:
        assert resolve_trading_day(dt.datetime(2026, 8, 28, 16, 30)) == FRIDAY

    def test_resolution_is_idempotent(self) -> None:
        """Resolving at several stages must not step back one session each time."""
        once = resolve_trading_day(dt.datetime(2026, 8, 29, 10, 0))
        twice = resolve_trading_day(dt.datetime.combine(once, dt.time(16, 30)))
        assert once == twice


class TestKeyEnforcement:
    def test_assert_trading_day_accepts_a_session(self) -> None:
        assert_trading_day(FRIDAY, context="signals/2026-08-28/signals.json")

    @pytest.mark.parametrize("bad", [SATURDAY, SUNDAY, OBSERVED_HOLIDAY])
    def test_assert_trading_day_refuses_a_non_session(self, bad: dt.date) -> None:
        with pytest.raises(NonTradingDayKeyError) as exc:
            assert_trading_day(bad, context=f"signals/{bad}/signals.json")
        # The error names the key, or an operator cannot find the writer.
        assert str(bad) in str(exc.value)
        assert "signals/" in str(exc.value)


class TestManifestFieldEnforcement:
    """`registered_at` and `created_date` must be trading days.

    They start an arm's out-of-sample clock, so a Saturday would skew every eligibility figure.
    """

    def test_a_recipe_registered_on_a_saturday_is_refused_at_load(self, tmp_path: Path) -> None:
        """A recipe with a Saturday `registered_at` does not load."""
        from crucible.slots.arms import load_arm_specs

        arms = tmp_path / "strategy" / "arms" / "u"
        arms.mkdir(parents=True)
        (arms / "momentum_sleeve.yaml").write_text(
            "name: momentum_sleeve\nslot: u\nranker: momentum_sleeve\n"
            f"registered_at: '{SATURDAY}'\nparams:\n  top_n: 8\n",
            encoding="utf-8",
        )
        with pytest.raises(NonTradingDayKeyError) as exc:
            load_arm_specs("u", strategy_dir=tmp_path / "strategy")
        assert str(SATURDAY) in str(exc.value)
        assert "registered_at" in str(exc.value), (
            "the error must name the FIELD, or an operator cannot find the writer"
        )

    @pytest.mark.parametrize("bad", [SATURDAY, SUNDAY, OBSERVED_HOLIDAY])
    def test_an_arm_built_in_code_carries_the_same_contract(self, bad: dt.date) -> None:
        """The check is on the spec, not the YAML parser, so the migration importer cannot bypass
        it.
        """
        from crucible.slots.arms import ArmSpec

        with pytest.raises(NonTradingDayKeyError):
            ArmSpec(
                name="momentum_sleeve",
                slot="u",
                ranker="momentum_sleeve",
                params={"top_n": 8},
                registered_at=bad.isoformat(),
            )

    def test_a_session_registration_is_accepted(self) -> None:
        """2026-06-01 is a Monday and a full session, so it must load."""
        from crucible.slots.arms import ArmSpec

        spec = ArmSpec(
            name="momentum_sleeve",
            slot="u",
            ranker="momentum_sleeve",
            params={"top_n": 8},
            registered_at="2026-06-01",
        )
        assert spec.registered_at == "2026-06-01"

    def test_the_generated_control_arms_register_on_a_session(self) -> None:
        """The controls' date is a constant nothing else checks. It must be a real session, and
        early, because the library refuses a future `created_date`, which would break replays.
        """
        from crucible.slots import get_slot
        from crucible.slots.arms import CONTROL_REGISTERED_AT, control_specs

        assert_trading_day(CONTROL_REGISTERED_AT, context="CONTROL_REGISTERED_AT")
        for spec in control_specs(get_slot("u")):
            assert_trading_day(spec.registered_at, context=f"control {spec.name}")


class TestStoreWalk:
    """The key walk, over the local store. It is written against `Store`, so every backend inherits
    it.
    """

    def test_a_clean_store_passes_the_walk(self, tmp_path: Path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes("runs/data.daily/2026-08-27/run.json", b"{}")
        store.put_bytes("runs/data.daily/2026-08-28/run.json", b"{}")
        store.put_bytes("signals/2026-08-28/signals.json", b"{}")
        store.assert_keys_bind_to_trading_days()

    def test_run_calendar_date_discriminators_are_provenance(self, tmp_path: Path) -> None:
        """Weekend firing dates distinguish runs; only the trading-day
        segment makes a session claim, including for manifest siblings."""
        store = LocalStore(tmp_path)
        prefix = "runs/report.morning/2026-08-28/2026-08-29"
        for filename in (
            "run.json",
            "message.txt",
            "update.md",
            "history_row.json",
            "trigger.preopen.json",
        ):
            store.put_bytes(f"{prefix}/{filename}", b"{}")
        store.assert_keys_bind_to_trading_days()

    @pytest.mark.parametrize("bad", ["2026-08-29", "2026-8-29"])
    def test_manifest_bad_trading_day_is_not_hidden_by_discriminator(
        self, tmp_path: Path, bad: str
    ) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes(f"runs/alerts.sweep/{bad}/2026-08-29/run.json", b"{}")
        with pytest.raises(NonTradingDayKeyError) as exc:
            store.assert_keys_bind_to_trading_days()
        assert bad in str(exc.value)

    def test_the_walk_rejects_a_saturday_key(self, tmp_path: Path) -> None:
        """A job that keyed by the wall clock would silently drop out of every later pairing."""
        store = LocalStore(tmp_path)
        store.put_bytes("runs/data.weekly/2026-08-28/run.json", b"{}")
        store.put_bytes("runs/data.weekly/2026-08-29/run.json", b"{}")
        with pytest.raises(NonTradingDayKeyError) as exc:
            store.assert_keys_bind_to_trading_days()
        assert "2026-08-29" in str(exc.value)

    def test_the_walk_rejects_a_weekday_holiday_key(self, tmp_path: Path) -> None:
        store = LocalStore(tmp_path)
        store.put_bytes("runs/data.daily/2026-07-03/run.json", b"{}")
        with pytest.raises(NonTradingDayKeyError):
            store.assert_keys_bind_to_trading_days()

    def test_the_walk_reports_every_offender_not_only_the_first(self, tmp_path: Path) -> None:
        """All bad keys are listed at once, so they can be fixed together."""
        store = LocalStore(tmp_path)
        for bad in ("2026-08-29", "2026-08-30", "2026-07-03"):
            store.put_bytes(f"runs/data.daily/{bad}/run.json", b"{}")
        with pytest.raises(NonTradingDayKeyError) as exc:
            store.assert_keys_bind_to_trading_days()
        for bad in ("2026-08-29", "2026-08-30", "2026-07-03"):
            assert bad in str(exc.value)

    def test_a_key_with_no_date_component_is_not_silently_passed_over(self, tmp_path: Path) -> None:
        """A dateless key is legal but must be recognised as one; otherwise a malformed date like
        `2026-8-29` would escape the walk.
        """
        store = LocalStore(tmp_path)
        store.put_bytes("champions/r/current.json", b"{}")
        store.put_bytes("releases/current", b"{}")
        store.assert_keys_bind_to_trading_days()

        store.put_bytes("runs/data.daily/2026-8-29/run.json", b"{}")
        with pytest.raises(NonTradingDayKeyError) as exc:
            store.assert_keys_bind_to_trading_days()
        assert "2026-8-29" in str(exc.value)
