"""A reviewer who is also an author of the change is refused.

The authors are read from the commits under review, not typed in by whoever records the verdict.
A dishonest recorder can still get through; `crucible/review.py` says so, and that is not tested.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from crucible.cli import main as cli_main
from crucible.gate import REVIEW_SCHEMA_VERSION
from crucible.keys import review_key
from crucible.review import (
    COMMITS_ENDPOINT_CAP,
    REVIEW_RECORD_JOB,
    ReviewError,
    author_identities,
    check_reviewer,
    record,
    review_document,
)
from crucible.runner import run_job
from crucible.store import LocalStore
from tests.support.manifests import only_manifest

AUTHOR = "session_01AuthorAAAAAAAA"
REVIEWER = "session_01ReviewerBBBBB"
HEAD_SHA = "b" * 40
FRIDAY = dt.date(2026, 8, 28)
REVIEWED_AT = dt.datetime(2026, 8, 28, 18, 0, tzinfo=dt.UTC)


def commit(
    message: str = f"fix: a thing\n\nClaude-Session: https://claude.ai/code/{AUTHOR}\n",
    *,
    email: str = "someone@example.invalid",
    login: str | None = "cipher813",
) -> dict:
    return {
        "commit": {
            "message": message,
            "author": {"email": email},
            "committer": {"email": email},
        },
        "author": {"login": login} if login else None,
        "committer": {"login": login} if login else None,
    }


def document(**overrides) -> dict:
    kwargs = {
        "phase": "phase1",
        "verdict": "pass",
        "reviewer": REVIEWER,
        "commits": [commit()],
        "head_sha": HEAD_SHA,
        "pr_number": 48,
        "summary": "no findings against plan section 2",
        "reviewed_at": REVIEWED_AT,
    }
    kwargs.update(overrides)
    return review_document(**kwargs)


class TestAuthorIdentitiesAreReadOutOfTheCommits:
    def test_the_session_trailer_is_read_from_the_commit(self) -> None:
        """The whole point: the author is a property of the COMMIT, so a
        recorder cannot name someone else and pass its own review."""
        assert AUTHOR.lower() in author_identities([commit()])

    def test_only_the_trailer_counts_not_the_commit_body(self) -> None:
        """Commits often quote the reviewer's session id; scanning the body would make that reviewer
        an author.
        """
        quoting = commit(
            "fix: address round 1\n\n"
            f"Addresses the review by {REVIEWER}, which found three things.\n\n"
            f"Claude-Session: https://claude.ai/code/{AUTHOR}\n"
        )
        identities = author_identities([quoting])
        assert AUTHOR.lower() in identities
        assert REVIEWER.lower() not in identities

    def test_a_commit_with_no_trailer_still_yields_an_identity(self) -> None:
        """A Dependabot commit carries no session trailer. Falling back to the
        login and the email keeps such a change reviewable."""
        identities = author_identities(
            [
                commit(
                    "chore(deps): bump numpy",
                    email="49699333+dependabot[bot]@users.noreply.invalid",
                    login="dependabot[bot]",
                )
            ]
        )
        assert "dependabot[bot]" in identities

    def test_a_commit_naming_nobody_is_refused_not_passed(self) -> None:
        """An empty author set would make every reviewer look independent."""
        with pytest.raises(ReviewError, match="names an author"):
            author_identities([{"commit": {"message": "x", "author": {}, "committer": {}}}])

    def test_a_commit_list_at_githubs_page_cap_is_refused_not_truncated(self) -> None:
        """GitHub returns at most 250 commits, and a missing author makes a reviewer look
        independent.
        """
        with pytest.raises(ReviewError, match="silently partial"):
            author_identities([commit()] * COMMITS_ENDPOINT_CAP)


class TestTheReviewerIsRefused:
    def test_free_text_is_not_a_reviewer_identity(self) -> None:
        with pytest.raises(ReviewError, match="not a Claude session id"):
            check_reviewer("the other agent", [AUTHOR.lower()])

    def test_a_github_login_is_not_a_reviewer_identity(self) -> None:
        """All agents share one login, so it cannot separate a reviewer from an author."""
        with pytest.raises(ReviewError, match="not a Claude session id"):
            check_reviewer("cipher813", [AUTHOR.lower()])

    def test_the_authoring_session_may_not_review_its_own_change(self) -> None:
        with pytest.raises(ReviewError, match="independent of the author"):
            check_reviewer(AUTHOR, [AUTHOR.lower()])

    def test_case_does_not_launder_a_self_review(self) -> None:
        with pytest.raises(ReviewError, match="independent of the author"):
            check_reviewer(AUTHOR.upper(), [AUTHOR.lower()])

    def test_an_independent_session_is_accepted_and_normalised(self) -> None:
        assert check_reviewer(REVIEWER.upper(), [AUTHOR.lower()]) == REVIEWER.lower()


class TestTheReviewerContractHasNotDrifted:
    def test_the_key_module_and_this_module_share_one_pattern(self) -> None:
        """With two copies of the regex, an id could pass the workflow and then raise in
        `review_key`.
        """
        from crucible import keys, review

        assert review._REVIEWER_RE.pattern == keys._REVIEWER_RE.pattern
        assert review._REVIEWER_RE.flags == keys._REVIEWER_RE.flags

    def test_one_spelling_of_a_session_reaches_one_key(self) -> None:
        assert review_key("phase1", "2026-08-28", REVIEWER.upper(), "pass") == review_key(
            "phase1", "2026-08-28", REVIEWER.lower(), "pass"
        )

    def test_a_reviewer_that_is_not_a_session_id_never_becomes_a_key(self) -> None:
        with pytest.raises(ValueError, match="not a Claude session id"):
            review_key("phase1", "2026-08-28", "../../etc/passwd", "pass")


class TestTheDocument:
    def test_a_document_names_what_it_reviewed(self) -> None:
        assert document()["head_sha"] == HEAD_SHA

    def test_a_review_that_names_no_commit_is_refused(self) -> None:
        with pytest.raises(ReviewError, match="40-hex commit sha"):
            document(head_sha="not-a-sha")

    def test_a_third_verdict_is_refused(self) -> None:
        """Rule 2's shape: `pass` or `fail`, and no API for a third. A
        `partial` here would be a key the gate clause never agreed to read."""
        with pytest.raises(ReviewError, match="not 'pass' or 'fail'"):
            document(verdict="partial")

    def test_a_self_review_never_becomes_a_document(self) -> None:
        with pytest.raises(ReviewError, match="independent of the author"):
            document(reviewer=AUTHOR)

    def test_the_authors_are_the_derived_set_not_an_input(self) -> None:
        assert document()["authors"] == author_identities([commit()])


def _record(store: LocalStore, document_: dict) -> str:
    """File one verdict through `run_job`, as the job does; a fake ctx would only test the fake."""
    filed: list[str] = []
    run_job(
        REVIEW_RECORD_JOB,
        lambda ctx: filed.append(record(ctx, document=document_)),
        store=store,
        trading_day=FRIDAY,
    )
    return filed[0]


class TestAnAdverseVerdictIsDurable:
    def test_a_pass_cannot_overwrite_a_fail_from_the_same_reviewer(self, tmp_path) -> None:
        """The verdict is part of the key; otherwise a reviewer could erase its own finding by
        recording again.
        """
        store = LocalStore(tmp_path)
        failed = _record(store, document(verdict="fail"))
        passed = _record(store, document(verdict="pass"))
        assert failed != passed
        assert store.exists(failed)
        assert json.loads(store.get_bytes(failed))["verdict"] == "fail"

    def test_two_reviewers_on_one_session_do_not_overwrite_each_other(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        first = _record(store, document())
        second = _record(store, document(reviewer="session_01ThirdCCCCCCCC"))
        assert first != second
        assert store.exists(first) and store.exists(second)

    def test_the_filed_document_carries_the_schema_the_gate_reads(self, tmp_path) -> None:
        store = LocalStore(tmp_path)
        key = _record(store, document())
        assert json.loads(store.get_bytes(key))["schema_version"] == REVIEW_SCHEMA_VERSION

    def test_the_write_is_recorded_as_an_output_of_its_own_run(self, tmp_path) -> None:
        """The artifact the phase gate reads is named in the manifest of the run that wrote it."""
        store = LocalStore(tmp_path)
        key = _record(store, document())
        manifest = only_manifest(store, REVIEW_RECORD_JOB, FRIDAY.isoformat())[1]
        assert manifest["status"] == "ok"
        assert [row["key"] for row in manifest["outputs"]] == [key]


class TestTheCommandLine:
    def _commits(self, tmp_path, payload) -> str:
        path = tmp_path / "commits.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_check_exits_two_on_a_self_review_and_writes_nothing(self, tmp_path, capsys) -> None:
        """The workflow runs `check` before asking for AWS credentials, so a refused session never
        holds any.
        """
        from crucible.review import main

        code = main(
            ["check", "--commits", self._commits(tmp_path, [commit()]), "--reviewer", AUTHOR]
        )
        assert code == 2
        assert "independent of the author" in capsys.readouterr().err

    def test_check_prints_the_normalised_reviewer(self, tmp_path, capsys) -> None:
        from crucible.review import main

        code = main(
            ["check", "--commits", self._commits(tmp_path, [commit()]), "--reviewer", REVIEWER]
        )
        assert code == 0
        assert capsys.readouterr().out.strip() == REVIEWER.lower()

    def test_record_files_the_artifact_and_prints_its_key(self, tmp_path, capsys) -> None:
        """Through `crucible.cli`, the only entry point that writes the artifact and its
        manifest.
        """
        main = cli_main

        store_dir = tmp_path / "store"
        code = main(
            [
                REVIEW_RECORD_JOB,
                "--date",
                FRIDAY.isoformat(),
                "--commits",
                self._commits(tmp_path, [commit()]),
                "--reviewer",
                REVIEWER,
                "--phase",
                "phase1",
                "--verdict",
                "pass",
                "--head-sha",
                HEAD_SHA,
                "--pr-number",
                "48",
                "--summary",
                "no findings",
                "--store",
                str(store_dir),
            ]
        )
        assert code == 0
        key = capsys.readouterr().out.strip()
        assert key.startswith("reviews/phase1/")
        assert key.endswith(f"/{REVIEWER.lower()}/pass.json")
        assert LocalStore(store_dir).exists(key)

    def test_record_refuses_a_self_review_and_records_the_refusal(self, tmp_path, capsys) -> None:
        main = cli_main

        store_dir = tmp_path / "store"
        code = main(
            [
                REVIEW_RECORD_JOB,
                "--date",
                FRIDAY.isoformat(),
                "--commits",
                self._commits(tmp_path, [commit()]),
                "--reviewer",
                AUTHOR,
                "--phase",
                "phase1",
                "--verdict",
                "pass",
                "--head-sha",
                HEAD_SHA,
                "--pr-number",
                "48",
                "--summary",
                "no findings",
                "--store",
                str(store_dir),
            ]
        )
        assert code == 2
        assert "independent of the author" in capsys.readouterr().err
        store = LocalStore(store_dir)
        assert not list(store.list_keys("reviews/"))
        # The refused attempt is recorded, so it differs from no review at all.
        manifest = only_manifest(store, REVIEW_RECORD_JOB, FRIDAY.isoformat())[1]
        assert manifest["status"] == "failed"
        assert "independent of the author" in manifest["reason"]
