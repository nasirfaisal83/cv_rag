"""Bring the index up to date with the data folder: only what changed is embedded, and nothing is changed in place.

    ingest()   load data/ → decide which CV of each candidate is current → compare with the version in use →
               build the next version in a folder of its own → mark it complete → name it in CURRENT → delete
               the versions nobody reads any more

Three things it is careful about.

  A reader never sees half an index. The new version is built beside the old one (index.py explains the layout),
  so a running API keeps answering from the old version and moves to the new one between two questions.

  Only changed text goes through the embedding model. A chunk whose text to embed is the same as before, made by
  the same model, gets its old vector from the previous version's vector file. Everything else about a chunk, its
  metadata included, is always written fresh: a header that changed can never keep an old value.

  Which CV is current is computed, not trusted. One candidate can have several CVs; the newest `updated` date is
  the current one and the others are superseded, whatever their own header says, except that a CV marked
  superseded by hand stays so. When the dates cannot rank them the run stops: a guess here would put an outdated
  CV in front of the HR user, which is the one thing the version filter exists to prevent.

`python -m cv_rag index` is the same build with nothing reused.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
from datetime import date, datetime, timezone

from .. import models
from ..chunking import chunk_documents
from ..documents import DataError, Document, load_folder
from ..graph import build_graph
from ..index import (COMPLETE, VectorStore, all_versions, building, current_version, forget_rows, held, index_id, load_vectors, prune, publish,
                     save_chunks, save_vectors, version_dir)
from .database import open_database

MANIFEST = "version.json"


def resolve_status(docs: list[Document], today: date | None = None) -> list[str]:
    """Set meta["status"] of every document to "current" or "superseded", as it IS, and say what was changed.
    Raises DataError when it cannot be decided. Only files under candidates/ are CVs of somebody."""
    today, problems, changes = today or date.today(), [], []
    people: dict[str, list[tuple[date | None, Document]]] = {}
    for doc in docs:
        status = str(doc.meta.get("status") or "current").strip().lower()
        if status not in ("current", "superseded"):
            problems.append(f"{doc.path}: 'status: {doc.meta.get('status')}' is not a status. Write 'current' or 'superseded'.")
            continue
        doc.meta["status"] = status                 # as the filters, the graph and the database spell it
        when, updated = None, doc.meta.get("updated")
        if updated:
            try:                                    # the one spelling 2026-01-31: other ISO forms would be ranked wrongly as text
                when = date.fromisoformat(str(updated)) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(updated).strip()) else None
            except ValueError:
                when = None
            if when is None:
                problems.append(f"{doc.path}: 'updated: {updated}' is not a date. Write it as 2026-01-31.")
                continue
            if when > today:
                problems.append(f"{doc.path}: 'updated: {updated}' is in the future.")
                continue
        if doc.path.split("/", 1)[0] != "jobs" and doc.meta.get("candidate_id"):
            people.setdefault(str(doc.meta["candidate_id"]).strip().upper(), []).append((when, doc))
    for candidate, versions in sorted(people.items()):
        open_ones = [(when, d) for when, d in versions if d.meta["status"] != "superseded"]
        if len(open_ones) <= 1:
            continue                                # one CV, or every other one is marked superseded by hand
        dated = sorted(open_ones, key=lambda pair: pair[0] or date.min, reverse=True)       # by the DATE, never by its text
        if dated[0][0] is None or dated[0][0] == dated[1][0]:
            problems.append(f"{candidate}: {', '.join(d.path for _, d in dated)} cannot be ranked by their 'updated' dates. "
                            f"Give each a different date, or mark the old ones 'status: superseded'.")
            continue
        newest = dated[0][1]
        for _, older in dated[1:]:
            older.meta["status"] = "superseded"
            changes.append(f"{older.doc_id}: superseded by {newest.doc_id} (updated {newest.meta['updated']})")
    if problems:
        raise DataError("Which CV is the current one cannot be decided:\n  " + "\n  ".join(problems))
    return changes


def source_hashes(docs: list[Document], data_dir: pathlib.Path) -> dict[str, str]:
    """{path: hash} of everything a document is made from: its file, the .meta file beside it, where it is, and the
    status that was computed for it (a new CV of the same candidate changes the old one without touching its file)."""
    out = {}
    for doc in docs:
        file = data_dir / doc.path
        digest = hashlib.sha256(doc.path.encode() + b"\0" + (file.read_bytes() if file.is_file() else doc.text.encode()))
        beside = file.with_name(file.name + ".meta")
        digest.update(b"\0" + (beside.read_bytes() if beside.is_file() else b"") + b"\0" + str(doc.meta.get("status")).encode())
        out[doc.path] = digest.hexdigest()
    return out


def has_rows(home, expected: int) -> bool:
    """Whether the database in use (SQLite file or outside database) holds this version's documents. It may not: the
    outside database was switched on after the version was built, or was emptied (make down-all, a new volume)."""
    try:
        database = open_database(home)
    except Exception:  # noqa: BLE001  (cannot be opened: then it certainly does not hold them)
        return False
    try:
        return database.count() == expected
    except Exception:  # noqa: BLE001
        return False
    finally:
        database.close()


def manifest_of(folder) -> dict:
    try:
        return json.loads((pathlib.Path(folder) / MANIFEST).read_text())
    except (OSError, ValueError):
        return {}


def ingest(data_dir, index_dir, embedder=None, reuse: bool = True, force: bool = False) -> dict:
    """Build the next version of the index when the data changed, and report what was done.
    `reuse=False`: the full rebuild (`index`): every chunk is embedded again. `force`: build although nothing changed."""
    from ..pipeline import naive_chunks             # here, not at the top: pipeline.py imports this module
    data_dir, index_dir = pathlib.Path(data_dir), pathlib.Path(index_dir)
    embedder = embedder or models.get_embedder()
    model = getattr(embedder, "name", type(embedder).__name__)
    with building(index_dir):
        identity = index_id(index_dir, create=True)  # its identity, for the rows and indexes it may keep in outside services
        docs = load_folder(data_dir)
        if not docs:                                # a wrong path, or an empty folder: never publish "nothing" over a good index
            raise DataError(f"No document was found in {data_dir}. The index was left as it is.")
        changes = resolve_status(docs)
        now = source_hashes(docs, data_dir)
        chunkings = (("sections", chunk_documents(docs)), ("naive", naive_chunks(docs)))
        previous = current_version(index_dir)
        usable = previous is not None and (version_dir(index_dir, previous) / COMPLETE).is_file()
        before = manifest_of(version_dir(index_dir, previous)).get("sources", {}) if usable else {}
        report = {"docs": len(docs), "version": previous, "previous": previous if usable else None, "built": False,
                  "status_changes": changes,
                  "added": sorted(set(now) - set(before)), "removed": sorted(set(before) - set(now)),
                  "changed": sorted(p for p in now if p in before and now[p] != before[p]),
                  "unchanged": sum(1 for p in now if before.get(p) == now[p]), "embedded": 0, "reused": 0}
        same_model = manifest_of(version_dir(index_dir, previous)).get("embedder") == model if usable else False
        same_chunks = usable and all(                # also catches a change in the CODE that cuts the text, not only in the files
            (version_dir(index_dir, previous) / name / "chunks.json").is_file()
            and json.loads((version_dir(index_dir, previous) / name / "chunks.json").read_text()) == json.loads(json.dumps(chunks))
            for name, chunks in chunkings)
        from .opensearch import client as opensearch
        report["opensearch"] = "off" if not opensearch.configured() else "ok"
        searchable = True
        if opensearch.configured() and usable:
            try:
                searchable = opensearch.holds(identity, previous, {name: len(chunks) for name, chunks in chunkings})
            except opensearch.OpenSearchUnavailable as e:   # cannot tell: not a reason to build; said in the report
                report["opensearch"] = f"not checked: {e}"
        if usable and reuse and not force and same_model and now == before and same_chunks \
                and has_rows(version_dir(index_dir, previous), len(docs)) and searchable:
            report["deleted_versions"] = prune(index_dir)               # nothing to build; still let go of what nobody reads
            forget_rows(index_dir)                  # and of rows a failed clean-up left behind (it is retried here)
            return report
        for stale in all_versions(index_dir):       # what an interrupted build left behind: never complete, never read
            folder = version_dir(index_dir, stale)
            if not (folder / COMPLETE).is_file() and not held(folder):
                shutil.rmtree(folder, ignore_errors=True)
        number = max([0, *all_versions(index_dir)]) + 1
        home = version_dir(index_dir, number)
        home.mkdir(parents=True)
        for name, chunks in chunkings:
            known = load_vectors(version_dir(index_dir, previous) / name, model) if usable and reuse else {}
            save_chunks(chunks, home / name)
            store = VectorStore(home / name, embedder)
            report[name] = store.rebuild(chunks, known)
            save_vectors(home / name, chunks, store.vectors, model)
            if opensearch.configured() and report["opensearch"] == "ok":     # the same chunks, metadata and vectors
                try:
                    report[f"opensearch_{name}"] = opensearch.write_index(identity, number, name, chunks, store.vectors)
                except opensearch.OpenSearchUnavailable as e:
                    # The version is still built and published: removing a CV must never wait for an optional service.
                    # A reader that searches in OpenSearch says plainly that it lacks this version, and the next
                    # `ingest` fills it (it builds when OpenSearch does not hold the current version).
                    report["opensearch"] = f"not filled: {e}"
            report["embedded"] += store.embedded
            report["reused"] += len(chunks) - store.embedded
            store.close()
        report["graph"] = build_graph(json.loads((home / "sections" / "chunks.json").read_text())).number_of_nodes()
        (home / MANIFEST).write_text(json.dumps({"version": number, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                 "embedder": model, "documents": len(docs), "sources": now}, indent=1))
        database = open_database(home)              # last before the switch: with an outside database (CV_RAG_DATABASE_URL)
        report["database"] = database.replace_all(docs, data_dir)       # the rows are replaced in place, so as late as can be
        database.close()
        if report["opensearch"].startswith("not checked"):        # unreachable a moment ago: not tried, and said so
            report["opensearch"] = "not filled: " + report["opensearch"].split(": ", 1)[1]
        if report["opensearch"].startswith("not filled"):
            try:                                    # what part of it was written is not the index of this version
                for leftover in opensearch.indexes(identity):
                    if opensearch.index_config.version_of(leftover) == number:
                        opensearch.client().indices.delete(index=leftover)
            except Exception:  # noqa: BLE001  (unreachable: holds() will see the index is not whole)
                pass
        publish(index_dir, number)                  # from here on, this is the index
        report.update(version=number, built=True, deleted_versions=prune(index_dir))
        forget_rows(index_dir)                      # also the rows of a build that was interrupted, whose folder went without prune
        return report
