"""Record one independent adversarial review as a durable store artifact (plan §11 risk 1).

**The review is a practice that is RUN, not a check that BLOCKS.** This module posts no check-run
and no commit status: a skipped job can satisfy a required check, and the author side of the
comparison is written by the author. What it leaves is an artifact a PHASE EXIT can read:
`crucible.gate._clause_independently_reviewed` reads it, this module writes it, nothing else
does.

**An adverse verdict is structurally durable.** The verdict is a segment of the KEY
(:func:`crucible.keys.review_key`), so a `pass` cannot replace a `fail`, whoever writes it, and
the writer's role has no delete. A `fail` is superseded only by an independent `pass` naming a
DIFFERENT head sha, filed no earlier (the gate clause's rule).

**What this control does NOT prove.** Both sides of the independence comparison are
self-declared: the REVIEWER names itself, and the AUTHOR side comes from the `Claude-Session:`
trailer the author writes. An approving GitHub review cannot replace it, because the one
collaborator is also every PR's author. It refuses a CARELESS self-review, the common failure,
and leaves a deliberate bypass legible in the trailers and the artifacts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, cast

from pydantic import ValidationError

from crucible.gate import REVIEW_SCHEMA_VERSION
from crucible.keys import REVIEWER_PATTERN, review_key
from crucible.models import GitHubCommit, ReviewDocument
from crucible.runner import RunContext


class ReviewArtifact(TypedDict):
    schema_version: str
    phase: str
    verdict: str
    reviewer: str
    authors: list[str]
    pr_number: int
    head_sha: str
    summary: str
    reviewed_at: str


__all__ = [
    "COMMITS_ENDPOINT_CAP",
    "REVIEW_RECORD_JOB",
    "ReviewError",
    "author_identities",
    "check_reviewer",
    "record",
    "review_document",
    "review_record_handler",
]

#: The registered job name. A constant, so its registration sites cannot drift.
REVIEW_RECORD_JOB = "review.record"

#: The reviewer identity shape, imported from `crucible.keys` so it exists once.
_REVIEWER_RE = re.compile(REVIEWER_PATTERN, re.IGNORECASE)

#: The `Claude-Session:` TRAILER, anchored to its own line: a review round often quotes a session
#: id, and a free scan would put that reviewer into the author set.
SESSION_TRAILER_RE = re.compile(
    r"^[ \t]*Claude-Session:[ \t]*\S*?(session_[A-Za-z0-9]{8,})[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

#: `GET /pulls/{n}/commits` stops at 250 commits. Past that the author set is silently partial and a
#: reviewer could look independent, so it is refused.
COMMITS_ENDPOINT_CAP = 250


class ReviewError(RuntimeError):
    """A condition under which a review may not be recorded. Always fatal: "we could not establish
    independence" must never be stored as "it was independently reviewed".
    """


def author_identities(commits: Sequence[object]) -> list[str]:
    """Every identity that authored ``commits``, lower-cased and sorted.

    Read from the commits, never from the dispatch. Three sources, unioned because each covers a
    case the others miss: the `Claude-Session:` trailer (an agent), the git author/committer
    emails (a human or a tool), and the GitHub logins (a bot).

    Raises when the union is empty and when the commit list hit GitHub's page cap: neither is a
    pass.
    """
    if len(commits) >= COMMITS_ENDPOINT_CAP:
        raise ReviewError(
            f"the change under review has {len(commits)} commits, at or past GitHub's "
            f"{COMMITS_ENDPOINT_CAP}-commit cap on /pulls/{{n}}/commits. Beyond that the "
            "author set is silently partial, and a missing author makes a reviewer look "
            "independent. Split the change, or derive the author set from an endpoint "
            "that pages past the cap"
        )
    identities: set[str] = set()
    for raw in commits:
        # Validated, so a missing key at any level raises instead of resolving to "no identity".
        parsed = GitHubCommit.model_validate(raw)
        identities.update(m.lower() for m in SESSION_TRAILER_RE.findall(parsed.commit.message))
        for git_identity in (parsed.commit.author, parsed.commit.committer):
            email = ((git_identity.email if git_identity else None) or "").strip()
            if email:
                identities.add(email.lower())
        for account in (parsed.author, parsed.committer):
            login = ((account.login if account else None) or "").strip()
            if login:
                identities.add(login.lower())
    if not identities:
        raise ReviewError(
            f"none of the {len(commits)} commits under review names an author — no "
            "Claude-Session trailer, no git author or committer email, no GitHub login. "
            "Independence cannot be established against an empty author set, so this is "
            "refused rather than recorded"
        )
    return sorted(identities)


def check_reviewer(reviewer: str, authors: list[str]) -> str:
    """``reviewer``, validated, lower-cased, and not one of ``authors``; raises otherwise. The ONE
    independence comparison in this repository.
    """
    if not _REVIEWER_RE.match(reviewer):
        raise ReviewError(
            f"reviewer {reviewer!r} is not a Claude session id (`session_<alnum>`, at "
            "least 8 characters). Independence is measured between session identities; a "
            "free-text field the dispatcher fills with anything measures nothing"
        )
    lowered = reviewer.lower()
    if lowered in authors:
        raise ReviewError(
            f"reviewer `{reviewer}` is one of the identities read out of the commits "
            f"under review ({', '.join(authors)}). An adversarial review must be "
            "independent of the author (plan §11 risk 1) — record it from a session that "
            "did not write this change"
        )
    return lowered


def review_document(
    *,
    phase: str,
    verdict: str,
    reviewer: str,
    commits: Sequence[object],
    head_sha: str,
    pr_number: int,
    summary: str,
    reviewed_at: dt.datetime,
) -> ReviewArtifact:
    """The artifact `crucible.gate._clause_independently_reviewed` reads. Every field that clause
    validates is produced here, and `tests/test_gate_independent_review.py` asserts that the two
    agree.
    """
    if verdict not in ("pass", "fail"):
        raise ReviewError(f"verdict {verdict!r} is not 'pass' or 'fail'")
    if not re.match(r"^[0-9a-f]{40}$", head_sha):
        raise ReviewError(
            f"head_sha {head_sha!r} is not a full 40-hex commit sha. A review that does "
            "not name what it reviewed grades nothing"
        )
    authors = author_identities(commits)
    document: ReviewArtifact = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "phase": phase,
        "verdict": verdict,
        "reviewer": check_reviewer(reviewer, authors),
        "authors": authors,
        "pr_number": pr_number,
        "head_sha": head_sha,
        "summary": summary,
        "reviewed_at": reviewed_at.isoformat(),
    }
    # A final check after the two above, which keep their own messages. It catches what they do not:
    # an empty `phase` or `authors`, a malformed `reviewer`, a wrong-typed `pr_number`.
    try:
        ReviewDocument.model_validate(document)
    except ValidationError as exc:
        raise ReviewError(f"the constructed review document does not conform: {exc}") from exc
    return document


def record(ctx: RunContext, *, document: ReviewArtifact) -> str:
    """File ``document`` through ``ctx`` and return its key.

    Through a :class:`~crucible.runner.RunContext`, so the write is in the manifest's
    `outputs[]`. No overwrite guard: the verdict is a key segment, so a `pass` cannot land on a
    `fail` (see the module docstring). The trading day comes from ``ctx``, so the manifest and
    the artifact name the same one.
    """
    key = review_key(
        document["phase"],
        ctx.trading_day.isoformat(),
        document["reviewer"],
        document["verdict"],
    )
    ctx.record_output(
        key,
        json.dumps(document, indent=2, sort_keys=True).encode("utf-8"),
        schema_version=REVIEW_SCHEMA_VERSION,
    )
    return key


def review_record_handler(args: argparse.Namespace) -> int:
    """`crucible review.record --commits F --reviewer S --phase P ...`.

    The independence comparison happens INSIDE the job body, so a self-review leaves a `failed`
    manifest naming the refusal. The workflow also runs `python -m crucible.review check` BEFORE
    it asks for AWS credentials, so a session that may not record a verdict never holds a token
    that could.
    """
    # Internal job handlers share this store resolver; there is no public equivalent.
    from crucible.cli import _resolve_store  # pyright: ignore[reportPrivateUsage]
    from crucible.runner import invocation_discriminator, run_job

    store = _resolve_store(args)
    commits = cast(list[object], json.loads(Path(args.commits).read_text(encoding="utf-8")))
    printed: list[str] = []

    def job(ctx: RunContext) -> None:
        document = review_document(
            phase=args.phase,
            verdict=args.verdict,
            reviewer=args.reviewer,
            commits=commits,
            head_sha=args.head_sha,
            pr_number=args.pr_number,
            summary=args.summary,
            reviewed_at=dt.datetime.now(dt.UTC),
        )
        printed.append(record(ctx, document=document))

    try:
        run_job(
            REVIEW_RECORD_JOB,
            job,
            store=store,
            trading_day=args.trading_day,
            dry_run=bool(getattr(args, "dry_run", False)),
            run_mode=getattr(args, "run_mode", None),
            # One manifest per INVOCATION: this job is on demand, so it can run several times a day.
            discriminator=invocation_discriminator,
        )
    except ReviewError as exc:
        # `run_job` has already written the `failed` manifest with this cause. Translated here to
        # keep the workflow's contract: exit 2, one annotated line, no traceback. Any other
        # exception propagates.
        print(f"::error::{exc}", file=sys.stderr)
        return 2
    print(printed[0])
    return 0


def main(argv: list[str] | None = None) -> int:
    """The two verbs that WRITE NOTHING. `record` is the registered job :data:`REVIEW_RECORD_JOB`.

    They are not jobs because they must run BEFORE the workflow asks for AWS credentials, and a
    job resolves a store on the way in.
    """
    parser = argparse.ArgumentParser(
        description="read the identities under review, and prove independence. Writes nothing"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    authors = sub.add_parser("authors", help="identities read out of the commits under review")
    authors.add_argument("--commits", required=True, help="GET /pulls/{n}/commits, as JSON")

    check = sub.add_parser(
        "check",
        help="validate the reviewer and prove independence, writing nothing",
    )
    check.add_argument("--commits", required=True)
    check.add_argument("--reviewer", required=True)

    args = parser.parse_args(argv)
    try:
        commits = cast(list[object], json.loads(Path(args.commits).read_text(encoding="utf-8")))
        if args.command == "authors":
            print("\n".join(author_identities(commits)))
            return 0
        # A separate verb, so the workflow can refuse a self-review BEFORE it asks for AWS
        # credentials.
        print(check_reviewer(args.reviewer, author_identities(commits)))
        return 0
    except ReviewError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
