"""The ONE guarded JSON reader every surface parses a stored artifact with
(`alpha-engine-config-I9869`, `-I9900`).

A gate, a console page and a board exist to *publish a reading*. An exception while parsing one
artifact would publish NOTHING, so a bad document becomes a fault row instead.

Three outcomes: present and readable, ABSENT, and UNREADABLE, plus whether an unreadable one is
about the artifact or about **our access** to it. Each calls for a different action.

Depends only on `crucible.store` and `crucible.keys`, so any module may import it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crucible.keys import is_manifest_key
from crucible.store import Store

__all__ = [
    "DocumentRead",
    "PrefixRead",
    "UnreadableDocumentError",
    "load_document_bytes",
    "load_store_document",
    "load_store_jsonl",
    "read_document",
    "read_listed_document",
    "read_manifests_under",
    "read_path_document",
    "read_store_document",
]


class UnreadableDocumentError(ValueError):
    """A stored document that is present and cannot be read as an object.

    Raised by the STRICT face, :func:`load_store_document`, with the sentence
    :func:`read_document` would have returned as ``problem``. A `ValueError`, so callers that
    catch `json.JSONDecodeError`'s base still catch it.
    """


@dataclass(frozen=True)
class DocumentRead:
    """One document a surface read, or the reason it could not be read: readable, ABSENT or
    UNREADABLE.

    Used for first-party and outside documents alike: a schema checked at WRITE time says nothing
    about a truncated or hand-edited file at READ time.
    """

    document: dict[str, Any] | None
    absent: bool
    problem: str | None
    #: True when ``problem`` is about OUR ACCESS (PermissionError, AccessDenied) rather than the
    #: content, so a caller can report UNMEASURABLE instead of UNMET.
    access_problem: bool = False

    def require(self, field: str, kind: type) -> str | None:
        """``None`` when ``field`` is present and of type ``kind``, else a sentence saying why not.

        Catches a document that parses but carries a field of the wrong type, before a caller
        does arithmetic on it.
        """
        if self.document is None:
            return self.problem
        if field not in self.document:
            return f"required field {field!r} is missing"
        value = self.document[field]
        if not isinstance(value, kind):
            return (
                f"required field {field!r} is {type(value).__name__}, not {kind.__name__} "
                f"({value!r})"
            )
        return None


def read_document(source: str, reader: Callable[[], bytes | None]) -> DocumentRead:
    """Read one document. ``reader`` returns the raw bytes, or ``None`` when the source is absent.

    Every failure becomes a returned fault naming the source and the reason, because an exception
    here would take the whole surface down. The broad `except` is not a swallow: every caller
    renders the returned :class:`DocumentRead`.
    """
    try:
        raw = reader()
    except Exception as exc:
        return DocumentRead(
            None,
            False,
            f"{source} could not be read: {type(exc).__name__}: {exc}. That is a "
            "statement about our access, not about the system being measured",
            access_problem=True,
        )
    if raw is None:
        return DocumentRead(None, True, None)
    document, problem = _parse_object(source, raw)
    if problem is not None:
        return DocumentRead(None, False, problem)
    return DocumentRead(document, False, None)


def _parse_object(source: str, raw: bytes | str) -> tuple[dict[str, Any] | None, str | None]:
    """``(document, None)`` or ``(None, why)``. The ONE place bytes become an object, so
    "unreadable" (not JSON, `null`, an array, a string) has one definition for both faces.
    """
    try:
        document = json.loads(raw)
    except Exception as exc:
        return None, f"{source} is present but is not readable JSON: {type(exc).__name__}: {exc}"
    if document is None:
        return None, (
            f"{source} is present and its body is literal `null` — present-but-null is "
            "unreadable, not absent, and reporting it as absent names the wrong remedy"
        )
    if not isinstance(document, dict):
        return None, f"{source} parsed to {type(document).__name__}, not an object with fields"
    return document, None


def read_store_document(store: Store, key: str) -> DocumentRead:
    """:func:`read_document` over a store key."""

    def reader() -> bytes | None:
        return store.get_bytes(key) if store.exists(key) else None

    return read_document(key, reader)


def read_listed_document(store: Store, key: str) -> DocumentRead:
    """:func:`read_document` over a key the caller obtained FROM A LISTING.

    A key that was listed and is then gone is a **fault**, never ``absent``: the caller just saw
    it.
    """

    def reader() -> bytes:
        return store.get_bytes(key)

    try:
        raw = reader()
    except KeyError:
        return DocumentRead(
            None,
            False,
            f"{key} was listed and then absent before it could be read — a listing/read "
            "race (concurrent delete, eventually-consistent listing or a retention sweep), "
            "recorded rather than dropped",
        )
    except Exception as exc:
        return DocumentRead(
            None,
            False,
            f"{key} could not be read: {type(exc).__name__}: {exc}. That is a "
            "statement about our access, not about the system being measured",
            access_problem=True,
        )
    document, problem = _parse_object(key, raw)
    if problem is not None:
        return DocumentRead(None, False, problem)
    return DocumentRead(document, False, None)


def load_store_document(store: Store, key: str) -> dict[str, Any]:
    """The STRICT face: the object at ``key``, or a raise that names why not.

    For producers and writers, where a corrupt input must stop the job. Absence propagates as the
    store's own `KeyError`; a present document that is not an object raises
    :class:`UnreadableDocumentError`. No `json.loads(store.get_bytes(` belongs outside this
    module.
    """
    return load_document_bytes(key, store.get_bytes(key))


def load_store_jsonl(store: Store, key: str) -> list[dict[str, object]]:
    """The STRICT face for a JSON-lines document: one object per non-blank line, ``[]`` when the key
    is absent. A line that is not an object raises :class:`UnreadableDocumentError` naming the
    key and line.
    """
    if not store.exists(key):
        return []
    rows: list[dict[str, object]] = []
    for n, line in enumerate(store.get_bytes(key).decode("utf-8").splitlines(), start=1):
        if line.strip():
            rows.append(load_document_bytes(f"{key} line {n}", line))
    return rows


def load_document_bytes(source: str, raw: bytes | str) -> dict[str, Any]:
    """The STRICT face over bytes the caller ALREADY HOLDS.

    For a caller that fetched an object once and must decide on exactly those bytes: re-reading
    an object that moves under concurrent writers (`releases/current`) could describe a different
    version.
    """
    document, problem = _parse_object(source, raw)
    if problem is not None:
        raise UnreadableDocumentError(problem)
    assert document is not None  # _parse_object returns exactly one of the pair
    return document


@dataclass(frozen=True)
class PrefixRead:
    """Every manifest under one prefix, and every key there that could not be read.

    ``documents`` is ``(key, document)`` in listing order for each key
    :func:`crucible.keys.is_manifest_key` accepts. ``faults`` is ``{key: why}`` for each manifest
    key that did not read as an object. Other files under the prefix appear in neither.

    ``listing_problem`` is set, and both others are empty, when the PREFIX ITSELF could not be
    listed. That is "we could not ask", not "no manifests are there".
    """

    documents: tuple[tuple[str, dict[str, Any]], ...] = ()
    faults: dict[str, str] = field(default_factory=dict)
    listing_problem: str | None = None

    def raise_if_unlistable(self) -> None:
        """Fail loud for the caller that has no honest way to carry it."""
        if self.listing_problem is not None:
            raise UnreadableDocumentError(self.listing_problem)


def read_manifests_under(store: Store, prefix: str) -> PrefixRead:
    """List ``prefix``, keep manifest keys only, read each through the guard. Every surface and
    sweep shares this. Sorted listing order is preserved, so "the last manifest" is
    deterministic.
    """
    documents: list[tuple[str, dict[str, Any]]] = []
    faults: dict[str, str] = {}
    try:
        listed = sorted(store.list_keys(prefix))
    except Exception as exc:
        # NOT a swallow: a listing denial must not read as "no manifests here", which would page
        # about a job that may have delivered. The caller renders `listing_problem`, or calls
        # `raise_if_unlistable`.
        return PrefixRead(
            listing_problem=(
                f"listing {prefix!r} could not be read: {type(exc).__name__}: {exc}. That "
                "is a statement about our access, not about what is there"
            )
        )
    for key in listed:
        if not is_manifest_key(key):
            continue
        read = read_listed_document(store, key)
        if read.problem is not None:
            faults[key] = read.problem
            continue
        assert read.document is not None  # a listed key reads as an object or as a fault
        documents.append((key, read.document))
    return PrefixRead(tuple(documents), faults)


def read_path_document(path: Path) -> DocumentRead:
    """:func:`read_document` over a file in the checkout."""

    def reader() -> bytes | None:
        return path.read_bytes() if path.is_file() else None

    return read_document(str(path), reader)
