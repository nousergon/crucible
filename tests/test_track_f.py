"""`crucible.track_f.gate_handler` survives evidence it cannot read.

The clause already reports unreadable evidence as UNMEASURABLE, so recording the same key as job
input must not crash the job.
"""

from __future__ import annotations

import json
from unittest import mock

from crucible.cli import main
from crucible.gate import GATE_DELIVERABLES, GATES, Clause
from crucible.store import LocalStore


class TestGateHandlerLineageReadIsGuarded:
    def test_a_chmod_000_evidence_file_does_not_crash_the_gate_job(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        evidence_key = "runs/report/2026-08-28/run.json"
        store.put_bytes(evidence_key, b'{"status": "ok", "reason": ""}')
        evidence_path = tmp_path / evidence_key
        original_mode = evidence_path.stat().st_mode
        evidence_path.chmod(0o000)

        def fake_clauses(*_args, **_kwargs) -> list[Clause]:
            # An unreadable input is a red clause here. The subject is what `gate_handler` does
            # next, when it reads the same key to record job inputs.
            return [Clause("c", "requirement", False, "unmet", (evidence_key,))]

        try:
            with (
                mock.patch.dict(GATES, {"phase1": (5, fake_clauses)}),
                mock.patch.dict(GATE_DELIVERABLES, {"phase1": ()}),
            ):
                # `--publish`, because the ladder read back below is only written by a publishing
                # run.
                exit_code = main(
                    [
                        "gate",
                        "--gate",
                        "phase1",
                        "--store",
                        str(tmp_path),
                        "--date",
                        "2026-08-28",
                        "--publish",
                    ]
                )
        finally:
            # Restore the mode, or the unreadable file can break cleanup of tmp_path.
            evidence_path.chmod(original_mode)

        assert isinstance(exit_code, int)
        # The ladder was published, so the job did not die before its own output.
        ladder_bytes = store.get_bytes("gates/ladder.json")
        assert ladder_bytes


class TestGateHandlerOutcomeMetricNamesTheUnmeasurableCause:
    """The metric must say that a clause could not be read, not that no clauses are registered.

    The two need different fixes.
    """

    def test_status_reason_names_the_unmeasurable_clause_not_no_clauses_registered(
        self, tmp_path
    ) -> None:
        store = LocalStore(tmp_path)

        def fake_clauses(*_args, **_kwargs) -> list[Clause]:
            # Five clauses met and one that could not be read.
            return [
                Clause("arc_runs_ok", "req", False, "1 could not be read", (), unmeasurable=True),
                Clause("arms_all_scored", "req", True, "ok", ()),
                Clause("attribution_renders", "req", True, "ok", ()),
                Clause("explain_walks_a_verdict", "req", True, "ok", ()),
                Clause("pointer_flipped_on_smoke", "req", True, "ok", ()),
                Clause("independently_reviewed", "req", True, "ok", ()),
            ]

        with mock.patch.dict(GATES, {"phase1": (6, fake_clauses)}):
            # `--publish`, because only a publishing run writes the manifest read below.
            main(
                [
                    "gate",
                    "--gate",
                    "phase1",
                    "--store",
                    str(tmp_path),
                    "--date",
                    "2026-08-28",
                    "--publish",
                ]
            )

        run_document = json.loads(store.get_bytes("runs/gate/2026-08-28/run.json"))
        metric = next(m for m in run_document["metrics"] if m["name"] == "gate_clauses_met_ratio")
        assert metric["value"] is None
        assert metric["n_samples"] == 6
        assert "arc_runs_ok" in metric["status_reason"]
        assert "no clauses registered" not in metric["status_reason"]
        assert "1 of 6" in metric["status_reason"]
        # Registered but unreadable, so not N/A-LOW-N, which means there were no clauses.
        assert metric["status"] == "N/A-MISSING-INPUT"
