"""`python -m crucible.deploy`: the steps `deploy.yml` drives (plan §4.11).

    publish   upload the wheelhouse, the wheel and release.json under releases/{sha}/
    capture   write the pointer's version token to a file, BEFORE the smoke
    flip      read the smoke MANIFEST and, only on `ok`, repoint current
    record    write the deploy's own run manifest, on BOTH paths

**`capture` is a step of its own** because the flip is a compare-and-swap and must cover the
whole smoke. An operator rollback (`crucible release.pin`) that lands during those minutes would
be silently undone by a flip that read its token afterwards.

**These are decisions, so they are Python with tests, not workflow YAML.** The workflow only
builds, authenticates and sequences.

Not part of `crucible.cli`, because only the deploy identity may move the release pointer and
every runtime identity can run `crucible <job>`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crucible.calendar import resolve_trading_day
from crucible.documents import read_manifests_under, read_store_document
from crucible.manifest import (
    RUN_MANIFEST_SCHEMA_VERSION,
    ManifestValidationError,
    manifest_prefix,
)
from crucible.manifest import (
    validate as validate_manifest,
)
from crucible.release import (
    POINTER_KEY,
    RELEASE_SCHEMA_VERSION,
    ReleaseHasNoWheelhouseError,
    ReleaseProvenance,
    ReleaseRecord,
    StaleReleasePointerError,
    assert_immutable_write,
    current_release,
    flip_on_smoke,
    provenance_key,
    read_pointer,
    release_json_key,
    release_object_lock_params,
    require_wheelhouse,
    resolve_published_wheel,
    write_deploy_manifest,
)
from crucible.runmode import RUN_MODES, resolve_run_mode
from crucible.store import PointerConflictError, Store, open_store, sha256_hex
from crucible.wheelhouse import (
    LOCK_FILENAME,
    WheelhouseLockMismatchError,
    verify_against_lock,
)

__all__ = ["main"]

#: A real commit sha, never the all-zero placeholder (as `crucible.runner._REAL_SHA_RE`).
_REAL_SHA_RE = re.compile(r"^(?!0{40}$)[0-9a-f]{40}$")


def _required_smoke_extras() -> frozenset[str]:
    """The extras a released wheel must be installed with before the flip may trust its smoke.

    Read from the installed distribution's metadata (`Provides-Extra`), which exists both in the
    checkout and in an installed wheel. `arcticdb` is an extra because it has no Linux aarch64
    wheel; a smoke that did not install it proves nothing about the box
    (`alpha-engine-config-I10069`).
    """
    from importlib.metadata import metadata  # noqa: PLC0415 - lazy, one call site

    return frozenset(metadata("crucible").get_all("Provides-Extra") or ())


def _smoked_extras(smoke_manifest: dict[str, Any]) -> frozenset[str]:
    """The extras `deploy.yml`'s install-proof step verified, from the smoke manifest's `smoke_ok`
    metric.

    `crucible.track_c.smoke_handler` writes the field from `$CRUCIBLE_SMOKED_EXTRAS`. A manifest
    without it reads as having smoked nothing: absence is not coverage.
    """
    for metric in smoke_manifest.get("metrics", []):
        if metric.get("name") == "smoke_ok":
            extras = metric.get("smoked_extras")
            if isinstance(extras, list):
                return frozenset(extras)
    return frozenset()


def _publish(args: argparse.Namespace, store: Store) -> int:
    """Upload the immutable half. Promotes nothing.

    `release.json` is the DETERMINISTIC identity half and is validated against
    :class:`ReleaseRecord` before it is stored. `provenance.json` holds what moves on every
    rebuild, so a re-run of an unchanged commit is a no-op plus a NEW provenance record
    (`alpha-engine-config-I9786`).

    Two more checks:

    * **the record describes the wheel it is shipped with.** `wheel_sha256` is re-hashed here,
      and again by the smoke against what landed in the store.
    * **the prefix does not already hold different IDENTITY bytes**
      (:class:`crucible.release.ReleaseImmutabilityError`).

    On S3 each identity key is written with Object Lock GOVERNANCE retention on the same call
    (`crucible.release.release_object_lock_params`), which also defends against a writer that
    skips the immutability check.
    """
    wheel = Path(args.wheel).read_bytes()
    # These two constructors validate against their schemas, and are the only path from the files on
    # disk, so a malformed document fails here, before a byte reaches the store. `TypeError` covers
    # a missing or undeclared field, `ValueError` a non-conformant one; both become a `SystemExit`
    # like every other refusal here.
    try:
        record = ReleaseRecord(**json.loads(Path(args.release_json).read_text(encoding="utf-8")))
    except (TypeError, ValueError) as exc:
        raise SystemExit(
            f"{args.release_json} does not conform to {RELEASE_SCHEMA_VERSION}.json: {exc}"
        ) from exc
    try:
        provenance = ReleaseProvenance(
            **json.loads(Path(args.provenance_json).read_text(encoding="utf-8"))
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(
            f"{args.provenance_json} does not conform to release_provenance.v1.json: {exc}"
        ) from exc
    if record.sha != args.sha:
        raise SystemExit(
            f"release.json is for {record.sha}, not {args.sha}. Publishing it under the "
            "wrong prefix would make the rollback target a build it does not describe."
        )
    if provenance.sha != args.sha:
        raise SystemExit(
            f"provenance.json is for {provenance.sha}, not {args.sha}. Recording it "
            "under the wrong prefix would attribute this attempt to a build it did not "
            "produce."
        )
    digest = sha256_hex(wheel)
    if digest != record.wheel_sha256:
        raise SystemExit(
            f"release.json for {args.sha} claims wheel_sha256={record.wheel_sha256}, but "
            f"{args.wheel} hashes to {digest}. The record's integrity claim is the only "
            "thing anyone downstream has about these bytes; publishing a record that "
            "does not describe its own artifact makes every later verification vacuous."
        )
    # The record's OWN declared filename is what gets published to, so a wheel file with any other
    # name would land under a key no consumer can find (`alpha-engine-config-I9908`).
    if Path(args.wheel).name != record.wheel_filename:
        raise SystemExit(
            f"--wheel is {Path(args.wheel).name}, but release.json for {args.sha} "
            f"declares wheel_filename={record.wheel_filename!r}. Publishing the file "
            "under a name release.json does not describe would make it undiscoverable "
            "to any reader that trusts the record — which is every reader."
        )
    wheelhouse_objects = _wheelhouse_objects(record, Path(args.wheelhouse), args.sha)
    # Every identity key is checked before any is written, so a refusal cannot mix two builds.
    # release.json goes LAST, so a record never names a wheelhouse object that has not landed.
    writes = [
        (key, payload)
        for key, payload in (
            *wheelhouse_objects,
            # `record.sha == args.sha` was asserted above, so the record's own key IS this sha's
            # key.
            (record.wheel_key, wheel),
            (release_json_key(args.sha), record.to_json()),
        )
        if assert_immutable_write(store, key, payload)
    ]
    lock_mode, retain_until = release_object_lock_params(store)
    for key, payload in writes:
        store.put_bytes(
            key, payload, object_lock_mode=lock_mode, object_lock_retain_until=retain_until
        )
    # Keyed per attempt, so it is the durable trace that THIS attempt happened even when the
    # identity keys needed no write. Not locked, because no installer trusts it, but
    # immutability-checked: the same attempt describing different bytes is a defect.
    prov_key = provenance_key(args.sha, provenance.run_id, provenance.run_attempt)
    prov_bytes = provenance.to_json()
    if assert_immutable_write(store, prov_key, prov_bytes):
        store.put_bytes(prov_key, prov_bytes)
    if not writes:
        print(
            f"releases/{args.sha}/ already holds exactly this identity; nothing to "
            f"publish. Recorded this attempt's provenance at "
            f"{provenance_key(args.sha, provenance.run_id, provenance.run_attempt)}."
        )
        return 0
    print(
        f"published releases/{args.sha}/ ({len(wheel)} byte wheel, "
        f"{len(wheelhouse_objects)} wheelhouse objects, digest {record.wheelhouse['digest']})"
    )
    return 0


def _wheelhouse_objects(
    record: ReleaseRecord, directory: Path, sha: str
) -> list[tuple[str, bytes]]:
    """The wheelhouse objects to publish, each verified against the record
    (`alpha-engine-config-I10812`).

    Refused, before anything is written, when:

    * the record is not the current schema or carries no wheelhouse;
    * a file the record names is missing or hashes to something else;
    * the directory holds a wheel the record does NOT name;
    * the wheels do not satisfy the lock (:func:`verify_against_lock`), which the box's
      `--require-hashes` install would refuse later.
    """
    if record.schema_version != RELEASE_SCHEMA_VERSION:
        raise SystemExit(
            f"release.json for {sha} is {record.schema_version}; the publisher writes only "
            f"{RELEASE_SCHEMA_VERSION}, the first schema a box can install offline."
        )
    try:
        manifest = require_wheelhouse(record)
    except ReleaseHasNoWheelhouseError as exc:
        raise SystemExit(str(exc)) from exc
    if not directory.is_dir():
        raise SystemExit(f"--wheelhouse {directory} is not a directory")
    named = {w["filename"] for w in manifest["wheels"]} | {LOCK_FILENAME}
    stray = sorted(p.name for p in directory.iterdir() if p.name not in named)
    if stray:
        raise SystemExit(
            f"--wheelhouse {directory} holds {stray}, which release.json for {sha} does not "
            "name. Every object under the release prefix is one the record vouches for."
        )
    objects: list[tuple[str, bytes]] = []
    for key, expected in record.wheelhouse_keys:
        path = directory / key.rsplit("/", 1)[1]
        if not path.is_file():
            raise SystemExit(f"release.json for {sha} names {path.name}, absent from {directory}")
        payload = path.read_bytes()
        digest = sha256_hex(payload)
        if digest != expected:
            raise SystemExit(
                f"{path} hashes to {digest}, but release.json for {sha} records {expected}. "
                "Publishing a wheelhouse its own record does not describe makes the box's "
                "hash check the first place the mismatch is found."
            )
        objects.append((key, payload))
    lock_text = (directory / LOCK_FILENAME).read_bytes().decode("utf-8")
    try:
        verify_against_lock(manifest["wheels"], lock_text)
    except WheelhouseLockMismatchError as exc:
        raise SystemExit(str(exc)) from exc
    return objects


def _capture(args: argparse.Namespace, store: Store) -> int:
    """Write the pointer's current version token to ``--out``, before the smoke (see the module
    docstring).

    A file rather than a step output, because :data:`crucible.store.ETAG_ABSENT` contains a NUL
    byte that shell quoting would mangle. The sha is printed only so the log shows which deploy
    owns the token.
    """
    before, version = read_pointer(store, POINTER_KEY)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(version.encode("utf-8"))
    print(
        f"captured the releases/current version token before the smoke for {args.sha}; "
        f"the pointer is at {before or '(unset)'}"
    )
    return 0


def _flip(args: argparse.Namespace, store: Store) -> int:
    """Read the smoke manifest and flip only on `ok`.

    Exits non-zero when the smoke did not pass, so "nothing was promoted" and "nothing needed
    promoting" do not look the same.

    ``--expect-pointer-file`` is **required** and holds the token `capture` read before the
    smoke. There is no fallback to reading the pointer here, which would leave the smoke's
    minutes unprotected.
    """
    token_path = Path(args.expect_pointer_file)
    if not token_path.is_file():
        raise SystemExit(
            f"no pointer token at {token_path}. It is written by "
            "`python -m crucible.deploy capture` before the smoke runs, and the flip "
            "compares against it so an operator rollback landing mid-smoke fails this "
            "deploy instead of being silently undone. Without it there is nothing to "
            "compare against and the deploy is refused."
        )
    expect = token_path.read_bytes().decode("utf-8")
    trading_day = resolve_trading_day()
    found = smoke_manifest_for(store, trading_day, args.sha)
    # STRICT: an unlistable prefix or an unreadable smoke manifest stops the flip with the key
    # named.
    if found.problem is not None:
        raise SystemExit(f"cannot read the smoke evidence for {args.sha}: {found.problem}")
    if found.key is None or found.document is None:
        raise SystemExit(
            f"no smoke manifest for release {args.sha} under {found.prefix}. The gate is "
            "the smoke RUN; promoting without one would flip the pointer on a step that "
            "may never have executed."
        )
    key, smoke = found.key, found.document
    # Validate the smoke manifest WHOLE before reading any field, so a malformed document is named
    # as the defect rather than failing as a bad deploy.
    try:
        validate_manifest(smoke)
    except ManifestValidationError as exc:
        raise SystemExit(
            f"smoke manifest at {key} does not conform to {RUN_MANIFEST_SCHEMA_VERSION}: "
            f"{exc}. The gate is the smoke RUN producing a valid manifest; promoting on one "
            "the schema itself refuses would flip the pointer on a document nobody can trust."
        ) from exc
    before = current_release(store)
    # The smoke must have graded THIS release's dependency set: a box installs exactly the
    # wheelhouse the record names.
    try:
        published_wheelhouse = require_wheelhouse(resolve_published_wheel(store, args.sha).record)
    except (ReleaseHasNoWheelhouseError, StaleReleasePointerError, ValueError) as exc:
        raise SystemExit(
            f"refusing to flip releases/current to {args.sha}: {exc} releases/current is "
            f"untouched at {before or '(unset)'}."
        ) from exc
    smoked_digest = smoke.get("wheelhouse_digest")
    if smoked_digest != published_wheelhouse["digest"]:
        raise SystemExit(
            f"the smoke manifest for {args.sha} records wheelhouse_digest={smoked_digest!r}, "
            f"but the release's wheelhouse is {published_wheelhouse['digest']}. The smoke must "
            "run from the offline install of the published wheelhouse, or it graded a "
            "dependency set no box installs. releases/current "
            f"is untouched at {before or '(unset)'}."
        )
    # A smoke that never installed and imported the box's required extras passed against a wheel the
    # box cannot run.
    required_extras = _required_smoke_extras()
    missing_extras = sorted(required_extras - _smoked_extras(smoke))
    if missing_extras:
        raise SystemExit(
            f"the smoke manifest for {args.sha} does not record installing extra(s) "
            f"{missing_extras}. pyproject.toml declares them required and "
            "nous-ergon-ops/infrastructure/cloudformation/crucible-v2.yaml installs "
            "them on the box; a smoke that never proved the wheel installs and "
            "imports what the box needs would flip the pointer on a build the box "
            f"cannot run. releases/current is untouched at {before or '(unset)'}."
        )
    try:
        flipped = flip_on_smoke(store, sha=args.sha, smoke_manifest=smoke, expect=expect)
    except PointerConflictError as exc:
        raise SystemExit(
            f"releases/current moved while the smoke for {args.sha} was running: it is "
            f"now {before or '(unset)'}, and this deploy read a different token before "
            "it started. Someone rolled the pointer back or another actor promoted a "
            "build; this deploy FAILS rather than overwriting them. Re-run the deploy "
            "if the current pointer is wrong, or leave it if the rollback was intended."
        ) from exc
    if not flipped:
        raise SystemExit(
            f"smoke for {args.sha} ended {smoke.get('status')!r}: "
            f"{smoke.get('reason')!r}. releases/current is untouched at "
            f"{before or '(unset)'}, and this deploy is FAILED."
        )
    print(f"releases/current: {before or '(unset)'} -> {args.sha}")
    return 0


@dataclass(frozen=True)
class SmokeEvidence:
    """The smoke manifest a deploy for one release reads, or why there is none.

    ``problem`` is set when the evidence could not be READ and is never folded into "absent";
    ``key`` and ``document`` are ``None`` when the prefix was read and holds no smoke for this
    release.
    """

    prefix: str
    key: str | None = None
    document: dict[str, Any] | None = None
    problem: str | None = None


def smoke_manifest_for(store: Store, trading_day: dt.date, sha: str) -> SmokeEvidence:
    """The newest `smoke` manifest for release ``sha`` on ``trading_day``
    (`alpha-engine-config-I11033`).

    `smoke` files one manifest per INVOCATION, so the prefix is listed
    (`crucible.documents.read_manifests_under`) and the manifest selected BY release: two deploys
    on one day cannot read each other's smoke. The latest `finished` wins.

    An unreadable manifest under the prefix is a ``problem``, not a skip: it could be the one
    this deploy needs.
    """
    prefix = manifest_prefix("smoke", trading_day.isoformat())
    read = read_manifests_under(store, prefix)
    if read.listing_problem is not None:
        return SmokeEvidence(prefix=prefix, problem=read.listing_problem)
    if read.faults:
        return SmokeEvidence(
            prefix=prefix,
            problem=(
                f"{len(read.faults)} smoke manifest(s) under {prefix} could not be read: "
                f"{sorted(read.faults.items())}"
            ),
        )
    matching = [(k, d) for k, d in read.documents if d.get("release_sha") == sha]
    if not matching:
        return SmokeEvidence(prefix=prefix)
    key, document = max(matching, key=lambda pair: (str(pair[1].get("finished") or ""), pair[0]))
    return SmokeEvidence(prefix=prefix, key=key, document=document)


def _record(args: argparse.Namespace, store: Store) -> int:
    """Write the deploy's own manifest, in the run-manifest schema.

    Runs with `if: always()`, so it must be correct on the failure path. `status` is derived from
    the job's outcome and from whether the pointer actually moved, never declared.

    Reads the pointer and the smoke through the GUARDED readers, so a corrupt document becomes a
    `status: failed` manifest naming the fault rather than a raise that leaves no manifest. An
    ABSENT smoke is not a fault: an earlier step may have failed first.
    """
    now = dt.datetime.now(dt.UTC)
    trading_day = resolve_trading_day(now)
    pointer_read = read_store_document(store, POINTER_KEY)
    pointer_fault = pointer_read.require("sha", str)
    promoted = (
        pointer_read.document["sha"]
        if pointer_fault is None and pointer_read.document is not None
        else None
    )
    smoke_found = smoke_manifest_for(store, trading_day, args.sha)
    smoke_key = smoke_found.key or smoke_found.prefix
    smoke_fault = smoke_found.problem
    ok = (
        args.outcome == "success"
        and pointer_fault is None
        and smoke_fault is None
        and promoted == args.sha
    )
    reason = ""
    if not ok:
        if pointer_fault is not None:
            reason = f"releases/current is unreadable: {pointer_fault}. See {args.run_url}"
        elif smoke_fault is not None:
            reason = f"{smoke_key} is unreadable: {smoke_fault}. See {args.run_url}"
        else:
            reason = (
                f"deploy outcome={args.outcome!r}; releases/current is "
                f"{promoted or '(unset)'}, expected {args.sha}. See {args.run_url}"
            )
    manifest: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": _run_id_from(args.sha, now),
        "job": "deploy",
        # From the invocation, never from the date: a deploy replayed against a historical day must
        # not read as a live one.
        "run_mode": resolve_run_mode(getattr(args, "run_mode", None)),
        "trading_day": trading_day.isoformat(),
        "calendar_date": now.date().isoformat(),
        "status": "ok" if ok else "failed",
        "reason": reason,
        "started": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        # Always a real sha: `main` refuses a malformed `--sha` before any step runs.
        "code_sha": args.sha,
        "release_sha": args.sha,
        "seed": int(trading_day.strftime("%Y%m%d")),
        "inputs": [],
        "outputs": [],
        "rows_in": 0,
        "rows_out": 0,
        "rows_rejected": [],
        "cost_usd": 0.0,
        "llm_calls": [],
        "resource": {
            # A GitHub-hosted runner. §9.2 class 3 is required on every manifest.
            "instance_type": "github-hosted-ubuntu-latest",
            "spot": False,
            "escalated_to_on_demand": False,
            "interruptions": 0,
            "mem_peak_mb": 0.0,
            "disk_free_mb": 0.0,
        },
        "metrics": [
            {
                "name": "release_pointer_matches_deployed_sha",
                "module": "crucible.deploy",
                "metric_type": "operational",
                "value": 1.0 if ok else 0.0,
                "unit": "boolean",
                "n_floor": 0,
                "status": "OK" if ok else "BREACH",
                "status_reason": reason or f"releases/current is {args.sha}.",
                "source_path": POINTER_KEY,
                "last_updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ],
        "attempts": [{"n": 1, "reason": "initial"}],
    }
    key = write_deploy_manifest(store, manifest)
    print(f"wrote {key} ({manifest['status']})")
    # Exits 0 even for a failed deploy: this step RECORDS the outcome, and failing the job a second
    # time would mask which step broke.
    return 0


def _run_id_from(sha: str, now: dt.datetime) -> str:
    """A ULID-shaped id derived from the deploy's sha and instant, so re-recording the same deploy
    is idempotent.
    """
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    value = (int(now.timestamp() * 1000) << 80) | (int(sha[:20] or "0", 16) & ((1 << 80) - 1))
    out = []
    for _ in range(26):
        out.append(alphabet[value & 0x1F])
        value >>= 5
    return "".join(reversed(out))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m crucible.deploy",
        description="The four steps deploy.yml drives: publish, capture, flip, record.",
    )
    sub = parser.add_subparsers(dest="step", required=True)

    for name, help_text in (
        ("publish", "Upload the wheelhouse, wheel and release.json. Promotes nothing."),
        ("capture", "Write the releases/current version token, BEFORE the smoke."),
        ("flip", "Read the smoke manifest and repoint releases/current on `ok`."),
        ("record", "Write the deploy's own run manifest, on both paths."),
    ):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--sha", required=True)
        p.add_argument("--store", required=True)
        if name == "publish":
            p.add_argument("--wheel", required=True)
            p.add_argument("--release-json", required=True)
            p.add_argument("--provenance-json", required=True)
            # Required: a release without a wheelhouse is not published.
            p.add_argument("--wheelhouse", required=True)
        if name == "capture":
            p.add_argument("--out", required=True)
        if name == "flip":
            # Required, never defaulted: see `_flip`.
            p.add_argument("--expect-pointer-file", required=True)
        if name == "record":
            p.add_argument("--outcome", required=True)
            p.add_argument("--run-url", default="")
            # The same resolver as `crucible --run-mode`: omitted, $CRUCIBLE_RUN_MODE decides;
            # neither, and the step refuses.
            p.add_argument("--run-mode", choices=list(RUN_MODES), default=None)

    args = parser.parse_args(argv)
    # `--sha` is OPERATOR-TYPED on `workflow_dispatch`, so a malformed value is refused once, before
    # ANY step runs.
    if not _REAL_SHA_RE.match(args.sha):
        raise SystemExit(
            f"--sha={args.sha!r} is not a real 40-character lowercase git sha (or is "
            "the all-zero placeholder). A malformed sha cannot be written as "
            "code_sha/release_sha (repo rule 5): fix the invocation rather than "
            "letting this substitute a placeholder that answers nothing."
        )
    store = open_store(args.store)
    return {"publish": _publish, "capture": _capture, "flip": _flip, "record": _record}[args.step](
        args, store
    )


if __name__ == "__main__":
    sys.exit(main())
