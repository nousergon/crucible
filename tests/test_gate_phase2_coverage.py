"""The four phase-2 clauses that grade pages, retries, fault injection and the runbook.

Each clause is shown refusing a store that lacks its artifact before it is shown accepting, so
none can return MET over an empty listing.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import re
from pathlib import Path

import pytest

import crucible.gate as gate_module
from crucible.alerts import (
    DESTINATION_MUTED,
    DESTINATION_SNS_ONLY,
    NON_OPERATOR_DESTINATIONS,
    PAGE_CONDITIONS,
)
from crucible.components import load_registry
from crucible.gate import (
    FAULT_RECORD_BUS_FIELD,
    FAULT_RECORD_MANIFEST_FIELD,
    MANIFEST_ATTEMPT_INITIAL,
    PHASE2_SCRIPTED_FAULTS,
    RUNBOOK_PROCEDURES,
    UNSEAL_RESERVATION_ISSUE,
    ReservedMechanism,
)
from crucible.holdout import HOLDOUT_JOB, UnsealRulingRequiredError
from crucible.keys import (
    FAULT_INJECTION_ROOT,
    fault_injection_key,
    manifest_key,
)
from crucible.runner import TRANSIENT_CLASSIFIERS
from crucible.store import LocalStore

FRIDAY = dt.date(2026, 9, 4)
DAY = FRIDAY.isoformat()
OPERATOR_CHANNEL = "operator_chat"

#: The suite that exercises the four scripted faults. Parsed, never imported: importing it would
#: run its fixtures.
FAULT_SUITE = Path(__file__).resolve().parent / "faults" / "test_four_scripted_faults.py"


@pytest.fixture
def store(tmp_path) -> LocalStore:
    return LocalStore(tmp_path)


def _put(store: LocalStore, key: str, document: dict) -> None:
    store.put_bytes(key, json.dumps(document).encode("utf-8"))


def _bus_key(condition: str, discriminator: str) -> str:
    return f"alerts/{DAY}/{condition}.{discriminator}.json"


def _row(
    store: LocalStore,
    condition: str,
    *,
    sent: bool = True,
    destination: str | None = OPERATOR_CHANNEL,
    discriminator: str = "one",
) -> str:
    key = _bus_key(condition, discriminator)
    document: dict = {
        "schema_version": "alert_bus.v2",
        "condition": condition,
        "sent": sent,
        "trading_day": DAY,
        "members": [{"job": "weekly", "run_id": None, "reason": "x"}],
    }
    if destination is not None:
        document["destination"] = destination
    _put(store, key, document)
    return key


def _manifest(
    store: LocalStore, job: str, *, attempts: list[dict] | None = None, day: str = DAY
) -> str:
    key = manifest_key(job, day)
    _put(
        store,
        key,
        {
            "status": "ok",
            "reason": "",
            "attempts": attempts or [{"n": 1, "reason": MANIFEST_ATTEMPT_INITIAL}],
        },
    )
    return key


# ── deliverable 2: both conditions route to the real channel ───────────────


class TestTwoPageConditionsOnRealChannel:
    """The clause reads `destination`, which nothing else reads."""

    def test_an_empty_bus_is_unmeasurable_not_unmet(self, store: LocalStore) -> None:
        """A condition that never fired left no delivery record, which does not mean it cannot
        deliver.
        """
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert clause.unmeasurable and not clause.met
        for condition in PAGE_CONDITIONS:
            assert f"{condition}: no bus row exists" in clause.detail

    def test_met_when_every_condition_reached_an_operator_channel(self, store: LocalStore) -> None:
        for condition in PAGE_CONDITIONS:
            _row(store, condition)
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert clause.met and not clause.unmeasurable, clause.detail
        assert OPERATOR_CHANNEL in clause.detail

    def test_the_sns_leg_alone_is_a_real_channel(self, store: LocalStore) -> None:
        """`sns_only` reached the pages topic but not Telegram: one declared leg did deliver."""
        for condition in PAGE_CONDITIONS:
            _row(store, condition, destination=DESTINATION_SNS_ONLY)
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert clause.met, clause.detail

    def test_a_page_routed_to_the_muted_topic_is_unmet(self, store: LocalStore) -> None:
        """A `legacy=True` send records `sent: true` but lands on a topic no operator hears."""
        assert DESTINATION_MUTED in NON_OPERATOR_DESTINATIONS
        for condition in PAGE_CONDITIONS:
            _row(store, condition, destination=DESTINATION_MUTED)
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert not clause.met and not clause.unmeasurable
        assert "non-operator-destined" in clause.detail

    def test_a_row_that_never_left_is_unmet(self, store: LocalStore) -> None:
        for condition in PAGE_CONDITIONS:
            _row(store, condition, sent=False)
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert not clause.met and not clause.unmeasurable

    def test_one_condition_short_is_not_met(self, store: LocalStore) -> None:
        _row(store, PAGE_CONDITIONS[0])
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert not clause.met
        assert f"{PAGE_CONDITIONS[1]}: no bus row exists" in clause.detail

    def test_a_row_with_no_destination_is_a_named_fault_not_a_pass(self, store: LocalStore) -> None:
        for condition in PAGE_CONDITIONS:
            _row(store, condition, destination=None)
        clause = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert not clause.met
        assert "malformed bus row" in clause.detail

    def test_this_clause_and_pages_commissioned_come_apart(self, store: LocalStore) -> None:
        """Every condition is commissioned and every page went to the muted topic, so the two
        clauses differ.
        """
        _manifest(store, "alerts.sweep")
        _manifest(store, "weekly")
        for condition in PAGE_CONDITIONS:
            _row(store, condition, destination=DESTINATION_MUTED)
        commissioned = gate_module._clause_pages_commissioned(store)
        channel = gate_module._clause_two_page_conditions_on_real_channel(store)
        assert commissioned.met, commissioned.detail
        assert not channel.met, channel.detail


# ── deliverable 3: the transient-retry class, read from a manifest ──────────


class TestTransientRetryClassInRunner:
    def test_the_schema_can_record_every_class_the_runner_declares(self) -> None:
        """The clause checks this first; it is what separates its two negative readings."""
        declared = {reason for reason, _types, _needles in TRANSIENT_CLASSIFIERS}
        assert declared == set(gate_module._manifest_retry_reasons())

    def test_no_retry_anywhere_is_unmeasurable_and_says_which_reading_it_is(
        self, store: LocalStore
    ) -> None:
        """A store with no retries must not read the same as "retry is not implemented"."""
        _manifest(store, "weekly")
        clause = gate_module._clause_transient_retry_class_in_runner(store, load_registry())
        assert clause.unmeasurable and not clause.met
        assert "nothing transient has occurred" in clause.detail
        assert "retry is not implemented" in clause.detail

    def test_met_when_a_manifest_records_a_declared_retry(self, store: LocalStore) -> None:
        reason = TRANSIENT_CLASSIFIERS[0][0]
        key = _manifest(
            store,
            "weekly",
            attempts=[{"n": 1, "reason": MANIFEST_ATTEMPT_INITIAL}, {"n": 2, "reason": reason}],
        )
        clause = gate_module._clause_transient_retry_class_in_runner(store, load_registry())
        assert clause.met and not clause.unmeasurable, clause.detail
        assert key in clause.evidence
        assert reason in clause.detail

    def test_a_retry_outside_the_declared_class_is_unmet(self, store: LocalStore) -> None:
        """A retry for a reason the runner does not declare is a finding, never a pass."""
        _manifest(
            store,
            "weekly",
            attempts=[
                {"n": 1, "reason": MANIFEST_ATTEMPT_INITIAL},
                {"n": 2, "reason": "because_it_felt_transient"},
            ],
        )
        clause = gate_module._clause_transient_retry_class_in_runner(store, load_registry())
        assert not clause.met and not clause.unmeasurable
        assert "outside the declared class" in clause.detail

    def test_an_unrecordable_class_is_unmeasurable_naming_it(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A class the schema cannot record leaves no artifact, so its absence proves nothing."""
        monkeypatch.setattr(
            gate_module, "_manifest_retry_reasons", frozenset({"provider_5xx"}).copy
        )
        _manifest(store, "weekly")
        clause = gate_module._clause_transient_retry_class_in_runner(store, load_registry())
        assert clause.unmeasurable and not clause.met
        assert "cannot record" in clause.detail

    def test_no_retry_vocabulary_at_all_is_unmeasurable(
        self, store: LocalStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gate_module, "_manifest_retry_reasons", frozenset().copy)
        clause = gate_module._clause_transient_retry_class_in_runner(store, load_registry())
        assert clause.unmeasurable and not clause.met
        assert "no retry vocabulary" in clause.detail


# ── deliverable 4: fault injection against the scheduled path ───────────────


#: A valid `fault_record.v1` body per outcome. The reader validates every record, so a partial
#: document would only exercise that refusal.
_RUN_ID = "01M23BQV1C6EPDR8DEA5WS59M4"


def _record_body(fault: str, outcome: str, **overrides: object) -> dict:
    body: dict = {
        "schema_version": "fault_record.v1",
        "fault_id": fault,
        "outcome": outcome,
        "trading_day": DAY,
        "run_id": _RUN_ID if outcome != "unreachable" else None,
        FAULT_RECORD_MANIFEST_FIELD: None,
        FAULT_RECORD_BUS_FIELD: None,
        "attempt": {"n": 2, "reason": "spot_interruption"} if outcome == "absorbed" else None,
        "closed_paths": (
            [
                {
                    "path": "the pointer comes to name an unpublished sha",
                    "mechanism": "crucible.release.pin",
                    "probe": "pin_refuses_an_unpublished_sha",
                    "expected": "StaleReleasePointerError, raised before any write",
                    "observed": "StaleReleasePointerError: was never published",
                    "checked_at_utc": "2026-09-09T12:00:00Z",
                }
            ]
            if outcome == "unreachable"
            else None
        ),
        "recorded_at_utc": "2026-09-09T12:00:00Z",
    }
    body.update(overrides)
    return body


def _fault_record(store: LocalStore, fault: str, *, outcome: str = "induced", **overrides) -> str:
    key = fault_injection_key(fault, DAY)
    _put(store, key, _record_body(fault, outcome, **overrides))
    return key


def _induced(store: LocalStore, fault: str, discriminator: str) -> str:
    manifest = _manifest(store, "weekly")
    bus = _row(store, "failure", discriminator=discriminator)
    return _fault_record(
        store,
        fault,
        **{FAULT_RECORD_MANIFEST_FIELD: manifest, FAULT_RECORD_BUS_FIELD: bus},
    )


def _absorbed(store: LocalStore, fault: str) -> str:
    """A record for a fault the system handled: an `ok` manifest and no bus row."""
    manifest = _manifest(store, "weekly")
    return _fault_record(
        store, fault, outcome="absorbed", **{FAULT_RECORD_MANIFEST_FIELD: manifest}
    )


class TestFaultInjectionAgainstScheduledPath:
    def test_an_empty_store_is_unmeasurable_naming_every_missing_key(
        self, store: LocalStore
    ) -> None:
        """With no records, the clause names the key it looked for, per fault."""
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert clause.unmeasurable and not clause.met
        for fault in PHASE2_SCRIPTED_FAULTS:
            assert f"{FAULT_INJECTION_ROOT}<trading-day>/{fault}.json" in clause.detail

    def test_met_when_every_scripted_fault_has_a_record_whose_keys_exist(
        self, store: LocalStore
    ) -> None:
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS):
            _induced(store, fault, discriminator=f"f{index}")
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert clause.met and not clause.unmeasurable, clause.detail

    def test_one_fault_short_is_unmeasurable_not_met(self, store: LocalStore) -> None:
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[:-1]):
            _induced(store, fault, discriminator=f"f{index}")
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert clause.unmeasurable and not clause.met
        assert PHASE2_SCRIPTED_FAULTS[-1] in clause.detail

    def test_a_record_naming_a_manifest_the_store_does_not_hold_is_unmet(
        self, store: LocalStore
    ) -> None:
        """A claim the store contradicts is not the same as no record at all."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS):
            _induced(store, fault, discriminator=f"f{index}")
        _fault_record(
            store,
            PHASE2_SCRIPTED_FAULTS[0],
            **{
                FAULT_RECORD_MANIFEST_FIELD: manifest_key("weekly", "2026-08-07"),
                FAULT_RECORD_BUS_FIELD: _bus_key("failure", "f0"),
            },
        )
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met and not clause.unmeasurable
        assert "which the store does not hold" in clause.detail

    def test_a_record_naming_a_key_of_the_wrong_shape_is_unmet(self, store: LocalStore) -> None:
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS):
            _induced(store, fault, discriminator=f"f{index}")
        _fault_record(
            store,
            PHASE2_SCRIPTED_FAULTS[1],
            **{
                FAULT_RECORD_MANIFEST_FIELD: manifest_key("weekly", DAY),
                FAULT_RECORD_BUS_FIELD: manifest_key("weekly", DAY),
            },
        )
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met and not clause.unmeasurable
        assert "is not an alert bus key" in clause.detail

    def test_a_record_missing_a_field_is_unmet(self, store: LocalStore) -> None:
        """An invalid record is refused by field name, not graded on the fields it has."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS):
            _induced(store, fault, discriminator=f"f{index}")
        _put(
            store, fault_injection_key(PHASE2_SCRIPTED_FAULTS[2], DAY), {FAULT_RECORD_BUS_FIELD: ""}
        )
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met
        assert "does not conform to fault_record.v1" in clause.detail

    def test_met_for_an_absorbed_fault_with_no_bus_row(self, store: LocalStore) -> None:
        """Requiring a `bus_key` of every record would fail exactly the fault the runner absorbs."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[1:], start=1):
            _induced(store, fault, discriminator=f"f{index}")
        _absorbed(store, PHASE2_SCRIPTED_FAULTS[0])
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert clause.met and not clause.unmeasurable, clause.detail
        assert "(absorbed)" in clause.detail

    def test_an_absorbed_record_carrying_a_bus_row_is_unmet(self, store: LocalStore) -> None:
        """A page means the retry did not work, or that the row was borrowed from another
        incident.
        """
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[1:], start=1):
            _induced(store, fault, discriminator=f"f{index}")
        manifest = _manifest(store, "weekly")
        bus = _row(store, "failure", discriminator="borrowed")
        _fault_record(
            store,
            PHASE2_SCRIPTED_FAULTS[0],
            outcome="absorbed",
            **{FAULT_RECORD_MANIFEST_FIELD: manifest, FAULT_RECORD_BUS_FIELD: bus},
        )
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met and not clause.unmeasurable
        assert "must not carry `bus_key`" in clause.detail

    def test_met_for_an_unreachable_fault_naming_no_store_key(self, store: LocalStore) -> None:
        """There is no manifest and no page, so the reading names the executed probes."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[:-1]):
            _induced(store, fault, discriminator=f"f{index}")
        _fault_record(store, PHASE2_SCRIPTED_FAULTS[-1], outcome="unreachable")
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert clause.met and not clause.unmeasurable, clause.detail
        assert "pin_refuses_an_unpublished_sha" in clause.detail

    def test_an_unreachable_record_with_no_closed_paths_is_unmet(self, store: LocalStore) -> None:
        """A record that names no closed path has no evidence."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[:-1]):
            _induced(store, fault, discriminator=f"f{index}")
        _fault_record(store, PHASE2_SCRIPTED_FAULTS[-1], outcome="unreachable", closed_paths=[])
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met and not clause.unmeasurable
        assert "does not conform to fault_record.v1" in clause.detail

    def test_an_unreachable_record_carrying_a_run_id_is_unmet(self, store: LocalStore) -> None:
        """Such a record could excuse a manifest, so the reader refuses it too."""
        for index, fault in enumerate(PHASE2_SCRIPTED_FAULTS[:-1]):
            _induced(store, fault, discriminator=f"f{index}")
        _fault_record(store, PHASE2_SCRIPTED_FAULTS[-1], outcome="unreachable", run_id=_RUN_ID)
        clause = gate_module._clause_fault_injection_against_scheduled_path(store)
        assert not clause.met and not clause.unmeasurable
        assert "must not carry `run_id`" in clause.detail

    def test_the_declared_fault_list_matches_the_suite_that_exercises_them(self) -> None:
        """`PHASE2_SCRIPTED_FAULTS` is written by hand, so this stops it drifting from the suite."""
        tree = ast.parse(FAULT_SUITE.read_text(encoding="utf-8"))
        cases = [
            node.name
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name.startswith("TestFault")
        ]
        assert len(cases) == len(PHASE2_SCRIPTED_FAULTS), (
            f"{FAULT_SUITE.name} defines {cases}, which is not the "
            f"{len(PHASE2_SCRIPTED_FAULTS)} scripted faults the gate grades"
        )


# ── deliverable 6: the runbook, and every command it publishes ──────────────


def _readme(tmp_path: Path, body: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "README.md"
    path.write_text(body, encoding="utf-8")
    monkeypatch.setattr(gate_module, "README_PATH", path)
    return path


def _runbook(**bodies: str) -> str:
    sections = "\n".join(f"### {verb}\n\n{body}\n" for verb, body in bodies.items())
    return f"# crucible\n\n## Runbook\n\n{sections}\n## Development\n"


class TestRunbookInReadme:
    def test_the_real_readme_is_met(self) -> None:
        clause = gate_module._clause_runbook_in_readme()
        assert clause.met and not clause.unmeasurable, clause.detail

    def test_an_absent_readme_is_unmet_with_the_path_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wheel install ships no README, which must not read as a pass."""
        missing = tmp_path / "nope" / "README.md"
        monkeypatch.setattr(gate_module, "README_PATH", missing)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met and not clause.unmeasurable
        assert str(missing) in clause.detail

    def test_a_readme_with_no_runbook_section_is_unmet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _readme(tmp_path, "# crucible\n\nnothing here\n", monkeypatch)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met

    def test_a_missing_procedure_is_unmet_naming_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dropping any one of the five procedures is refused."""
        body = gate_module.README_PATH.read_text(encoding="utf-8")
        victim, _reserved = RUNBOOK_PROCEDURES[0]
        _readme(tmp_path, body.replace(f"### {victim}", "### something else"), monkeypatch)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met
        assert victim in clause.detail

    def test_a_command_that_no_longer_parses_is_unmet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A renamed flag fails here, not when an operator needs the runbook."""
        body = gate_module.README_PATH.read_text(encoding="utf-8")
        _readme(
            tmp_path,
            body.replace("crucible weekly --date", "crucible weekly --not-a-real-flag --date"),
            monkeypatch,
        )
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met
        assert "does not parse" in clause.detail

    def test_a_command_naming_a_job_the_cli_does_not_carry_is_unmet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = gate_module.README_PATH.read_text(encoding="utf-8")
        _readme(tmp_path, body.replace("crucible weekly ", "crucible weakly "), monkeypatch)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met
        assert "which the CLI does not carry" in clause.detail

    def test_a_procedure_with_no_command_at_all_is_unmet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prose describing a procedure is not the procedure."""
        bodies = {
            verb: ("reserved" if reserved else "words, and no command block")
            for verb, reserved in RUNBOOK_PROCEDURES
        }
        _readme(
            tmp_path, _runbook(**{k.replace(" ", "_"): v for k, v in bodies.items()}), monkeypatch
        )
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met

    def test_a_reserved_procedure_publishing_another_jobs_command_is_unmet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A reserved section may publish only the ruled command; any other is one an operator might
        use instead.
        """
        reserved = [verb for verb, is_reserved in RUNBOOK_PROCEDURES if is_reserved]
        assert reserved, "no procedure is declared reserved — this test grades nothing"
        body = gate_module.README_PATH.read_text(encoding="utf-8")
        injected = body.replace(
            f"### {reserved[0]}\n",
            f"### {reserved[0]}\n\n```\ncrucible weekly --date 2026-08-07 --run-mode replay\n```\n",
            1,
        )
        _readme(tmp_path, injected, monkeypatch)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met
        assert "reserved" in clause.detail


class TestReservedMechanismIsGradedOnItsRefusal:
    """A reserved action is graded on refusing without a ruling, not on being undocumented.

    Each case drives the grader from a stub.
    """

    @staticmethod
    def _mechanism(refuse: object) -> ReservedMechanism:
        return ReservedMechanism(job=HOLDOUT_JOB, refuse=refuse)  # type: ignore[arg-type]

    def test_the_real_mechanism_grades_clean(self) -> None:
        reserved = [m for _verb, m in RUNBOOK_PROCEDURES if m is not None]
        assert reserved, "no procedure is declared reserved — this test grades nothing"
        for mechanism in reserved:
            assert mechanism.problem() is None

    def test_a_mechanism_that_ACCEPTS_a_missing_ruling_is_a_finding(self) -> None:
        """An unseal that accepts an empty ruling is not reserved."""
        problem = self._mechanism(lambda ruling, *, action: ruling or "").problem()
        assert problem is not None
        assert "ACCEPTED" in problem
        assert "no ruling at all" in problem

    def test_a_mechanism_that_takes_a_bare_issue_number_is_a_finding(self) -> None:
        """A bare number names no repository, so nobody could look the ruling up."""

        def refuse(ruling: str | None, *, action: str) -> str:
            if not ruling:
                raise UnsealRulingRequiredError(action)
            return ruling

        problem = self._mechanism(refuse).problem()
        assert problem is not None
        assert "a bare issue number" in problem

    def test_a_mechanism_that_refuses_EVERYTHING_is_a_finding(self) -> None:
        """A mechanism that always raises is broken, not reserved."""

        def refuse(ruling: str | None, *, action: str) -> str:
            raise UnsealRulingRequiredError(action)

        problem = self._mechanism(refuse).problem()
        assert problem is not None
        assert "refuses everything" in problem

    def test_a_mechanism_that_records_a_different_reference_is_a_finding(self) -> None:
        def refuse(ruling: str | None, *, action: str) -> str:
            if not ruling or not ruling.startswith("alpha-engine-config-I"):
                raise UnsealRulingRequiredError(action)
            return "something else"

        problem = self._mechanism(refuse).problem()
        assert problem is not None
        assert "must be the one it was given" in problem

    def test_a_mechanism_the_cli_cannot_reach_is_a_finding(self) -> None:
        """A reserved job missing from the CLI is a missing capability, not a reservation."""
        mechanism = ReservedMechanism(
            job="not-a-job", refuse=lambda ruling, *, action: ruling or ""
        )
        problem = mechanism.problem()
        assert problem is not None
        assert "carries no" in problem

    def test_the_probe_reference_is_well_formed(self) -> None:
        """Otherwise the grader would report "refuses everything" on a correct mechanism."""
        from crucible.holdout import assert_ruling_reference

        ruled = f"alpha-engine-config-I{UNSEAL_RESERVATION_ISSUE}"
        assert assert_ruling_reference(ruled, action="x") == ruled

    def test_the_whole_clause_goes_unmet_when_the_mechanism_stops_refusing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The README is correct here, and the clause still fails because the mechanism no longer
        refuses.
        """
        patched = tuple(
            (verb, self._mechanism(lambda ruling, *, action: ruling or "") if m else None)
            for verb, m in RUNBOOK_PROCEDURES
        )
        monkeypatch.setattr(gate_module, "RUNBOOK_PROCEDURES", patched)
        clause = gate_module._clause_runbook_in_readme()
        assert not clause.met and not clause.unmeasurable
        assert "ACCEPTED" in clause.detail

    def test_the_requirement_states_the_refusal_rather_than_an_absence(self) -> None:
        clause = gate_module._clause_runbook_in_readme()
        assert "refuses to act without a ruling reference" in clause.requirement
        assert "no such job exists" not in clause.requirement


# ── coverage: the reading the issue was filed on ───────────────────────────


class TestPhase2GradesEveryDeliverable:
    def test_the_coverage_line_names_no_ungraded_deliverable(self, store: LocalStore) -> None:
        """Every phase-2 deliverable has a clause."""
        note = gate_module.coverage_note(
            "phase2",
            [
                c.name
                for c in gate_module.evaluate(store, gate="phase2", trading_day=FRIDAY).clauses
            ],
        )
        assert "not gate-readable" not in note
        assert re.search(r"grades all \d+ of \d+ ", note), note
