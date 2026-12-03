"""The CV database: every CV and job post, whole.

Search answers from passages, three at most. Some requests need the document itself: "show me Lina Haddad's
CV", a summary, a comparison of two people. A top-3 search cannot hand over a whole CV (measured: it returned
3 of her 5 sections). So every document is also stored whole, in one table, and is fetched by candidate, not
by similarity.

  where     a SQLite file inside the index's current version (index/versions/<n>/cv_rag.db): nothing to install,
            nothing to run, and it belongs to the version it was built with. Or PostgreSQL, through
            CV_RAG_DATABASE_URL (postgresql+psycopg://user@host:port/db) and CV_RAG_DATABASE_PASSWORD_FILE.
  versions  every row carries the id of its index folder and the index version it was built with, and a database
            opened for a version reads that version's rows only. In one SQLite file per version that changes
            nothing; in PostgreSQL, shared by every version and by several indexes, it is what keeps search and
            "show me her CV" answering from the same set of CVs. The rows of a version are deleted with its folder.
            Any SQLAlchemy URL works through CV_RAG_DATABASE_URL (PostgreSQL: postgresql+psycopg://…).
  filled    by `python -m cv_rag index`, from the same documents that are chunked: delete every row, insert
            every row, in one transaction. A removed file leaves the database too, and a reader in another
            program sees the old rows or the new ones, never half of each.
  privacy   SQLite keeps deleted rows in unused pages of its file. `secure_delete` overwrites them, so the
            text of a removed CV is really gone from the file.
  names     find_candidates() is strict on purpose. An id or a full name always counts. A first or last name
            alone counts only next to "CV", "resume" or "profile": "Cohen's kappa" is not Yael Cohen.
  reading   needs neither Chroma nor a model, and is safe from several programs at once: the `cv` and
            `candidates` commands work while the demo is running.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import weakref

from sqlalchemy import JSON, Integer, String, Text, create_engine, delete, event, func, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from ..chunking import by_sections
from ..documents import Document
from ..index import all_versions, home_of, index_id, scope_of
from ..settings import get_settings

log = logging.getLogger("cv_rag.database")

DB_FILE = "cv_rag.db"
CV_WORD = r"(?:cv|c\.v\.|resume|résumé|curriculum vitae|profile)"


class DatabaseMissing(RuntimeError):
    """There is no database yet: `python -m cv_rag index` creates it."""


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    """One CV or one job post. The header fields are columns, so they can be looked up; the text is kept whole."""
    __tablename__ = "documents"

    index_id: Mapped[str] = mapped_column(String, primary_key=True)          # which index folder (index/ID)
    index_version: Mapped[int] = mapped_column(Integer, primary_key=True)    # which version of it
    doc_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, index=True)                    # "cv" | "job"
    title: Mapped[str | None] = mapped_column(String)
    candidate_id: Mapped[str | None] = mapped_column(String, index=True)     # one candidate can have several CVs
    job_id: Mapped[str | None] = mapped_column(String, index=True)
    name: Mapped[str | None] = mapped_column(String)
    headline: Mapped[str | None] = mapped_column(String)
    location: Mapped[str | None] = mapped_column(String)
    years: Mapped[int | None] = mapped_column(Integer)
    languages: Mapped[list] = mapped_column(JSON)                            # ["Hebrew", "English"]
    department: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)                              # "current" | "superseded"
    updated: Mapped[str | None] = mapped_column(String)                      # "2026-01-15", as written in the header
    file_name: Mapped[str] = mapped_column(String)
    file_path: Mapped[str] = mapped_column(String)                           # relative to the data folder
    content_hash: Mapped[str] = mapped_column(String)                        # sha256 of the file: did it change?
    text: Mapped[str] = mapped_column(Text)                                  # the body, without the header
    sections: Mapped[list] = mapped_column(JSON)                             # [{"title": "Skills", "text": "…"}, …]
    stored_at: Mapped[str] = mapped_column(String)


SCOPE = ("index_id", "index_version")
# Columns that hold what a person wrote. PostgreSQL samples column values for its planner (pg_statistic), and a sample
# outlives the row it came from: a removed CV's name stayed there (measured). No query here needs those samples.
NOT_SAMPLED = ("title", "name", "headline", "location", "languages", "department", "updated", "file_name", "file_path",
               "text", "sections")
_UNSAMPLED: set[str] = set()                    # the PostgreSQL servers this program has already told
COLUMNS = [c.name for c in DocumentRow.__table__.columns if c.name not in SCOPE]


@dataclass(frozen=True)
class Stored:
    """A document as it comes back from the database: plain data, never a live database object."""
    doc_id: str
    kind: str
    title: str | None
    candidate_id: str | None
    job_id: str | None
    name: str | None
    headline: str | None
    location: str | None
    years: int | None
    languages: list
    department: str | None
    status: str
    updated: str | None
    file_name: str
    file_path: str
    content_hash: str
    text: str
    sections: list
    stored_at: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Mention:
    """A name found in a text and the candidates it points at. Exactly one candidate means it is unambiguous."""
    text: str
    candidate_ids: tuple[str, ...]
    start: int


@dataclass(frozen=True)
class CandidateLine:
    """One line of the list of candidates: the current CV's header, and how many CVs are stored for the person."""
    candidate_id: str
    name: str | None
    headline: str | None
    location: str | None
    years: int | None
    doc_id: str
    versions: int


def _stored(row: DocumentRow) -> Stored:
    return Stored(**{c: getattr(row, c) for c in COLUMNS})


def kind_of(doc: Document) -> str:
    """\"cv\" or \"job\": the top folder of the file says it (candidates/, jobs/). A document with no path is judged by its header."""
    if doc.path:
        return "job" if doc.path.split("/", 1)[0] == "jobs" else "cv"
    return "job" if doc.meta.get("job_id") and not doc.meta.get("candidate_id") else "cv"


def _row(doc: Document, data_dir: pathlib.Path, now: str, scope: tuple[str, int]) -> DocumentRow:
    meta, file = doc.meta, (data_dir / doc.path if doc.path else None)
    raw = file.read_bytes() if file and file.is_file() else doc.text.encode("utf-8")
    return DocumentRow(
        index_id=scope[0], index_version=scope[1], doc_id=doc.doc_id, kind=kind_of(doc),
        title=meta.get("title"), candidate_id=meta.get("candidate_id"), job_id=meta.get("job_id"), name=meta.get("name"),
        headline=meta.get("headline"), location=meta.get("location"),
        years=meta["years"] if isinstance(meta.get("years"), int) else None,
        languages=[s.strip() for s in str(meta.get("languages") or "").split(",") if s.strip()],
        department=meta.get("department"), status=meta.get("status", "current"), updated=meta.get("updated"),
        file_name=doc.source, file_path=doc.path, content_hash=hashlib.sha256(raw).hexdigest(), text=doc.text,
        sections=[{"title": title, "text": text} for title, text in by_sections(doc.text, max_size=10 ** 9)],   # whole sections
        stored_at=now)


class Database:
    def __init__(self, url, scope: tuple[str, int] = ("", 0)):
        """`url`: a SQLAlchemy URL (a string, or a URL object that carries a password). `scope`: (index id, version):
        the only rows this object reads and writes."""
        self.url, self.scope = url, (scope[0], int(scope[1]))
        options = {"pool_pre_ping": True, "connect_args": {"connect_timeout": 5}} if str(url).startswith("postgresql") else {}
        # hide_parameters: an error message never carries the values of a query, which are CV text and names. Without
        # it a failed INSERT printed whole CVs of other candidates (measured), into a log that Docker keeps.
        self.engine = create_engine(url, hide_parameters=True, **options)
        self._closer = weakref.finalize(self, self.engine.dispose)     # also when the object is collected (a swap in the API)
        if self.engine.dialect.name == "sqlite":
            @event.listens_for(self.engine, "connect")
            def _overwrite_what_is_deleted(connection, _record):       # see "privacy" at the top of this file
                connection.execute("PRAGMA secure_delete = ON")
        Base.metadata.create_all(self.engine)
        if self.engine.dialect.name == "postgresql" and str(self.engine.url) not in _UNSAMPLED:
            _UNSAMPLED.add(str(self.engine.url))
            try:
                with self.engine.begin() as connection:
                    set_already = connection.execute(text(
                        "SELECT count(*) FROM pg_attribute WHERE attrelid = 'documents'::regclass AND attstattarget = 0 "
                        "AND attname = ANY(:names)"), {"names": list(NOT_SAMPLED)}).scalar()
                    if set_already != len(NOT_SAMPLED):             # once per table, not an exclusive lock per program
                        connection.execute(text("SET LOCAL lock_timeout = '2s'"))
                        for column in NOT_SAMPLED:
                            connection.execute(text(f"ALTER TABLE documents ALTER COLUMN {column} SET STATISTICS 0"))
            except Exception as e:  # noqa: BLE001  (a role that does not own the table: say so, and work on)
                log.warning("PostgreSQL may sample CV text for its planner: the columns could not be set (%s). "
                            "Let the role of CV_RAG_DATABASE_URL own the table.", type(e).__name__)
        if "index_version" not in {c["name"] for c in inspect(self.engine).get_columns("documents")}:
            self.close()
            raise DatabaseMissing("This database was made by an earlier cv_rag. Build the index again: python -m cv_rag index")

    def close(self) -> None:
        self._closer()

    def _mine(self, statement):
        """A query limited to this database's index and version."""
        return statement.where(DocumentRow.index_id == self.scope[0], DocumentRow.index_version == self.scope[1])

    # ---------------------------------------------------------------- writing (only `index` and `ingest` do this)
    def replace_all(self, docs: list[Document], data_dir: str | pathlib.Path) -> int:
        """Make this version's rows equal to `docs`: one transaction, so nobody ever reads half of the old and half of the new."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [_row(d, pathlib.Path(data_dir), now, self.scope) for d in docs]
        with Session(self.engine) as session, session.begin():
            session.execute(self._mine(delete(DocumentRow)))
            session.add_all(rows)
        return len(rows)

    def drop_versions(self, keep: set[int]) -> int:
        """Delete this index's rows of every version not in `keep`, and say how many went. PostgreSQL keeps deleted rows
        in its table files until the table is rewritten, so it is rewritten (VACUUM FULL): the text of a removed CV must
        not stay on the disk. (Its write-ahead log still holds it until PostgreSQL recycles the log.)"""
        with Session(self.engine) as session, session.begin():
            gone = session.execute(delete(DocumentRow).where(
                DocumentRow.index_id == self.scope[0], DocumentRow.index_version.not_in(sorted(keep)))).rowcount or 0
        if self.engine.dialect.name == "postgresql" and (gone or self._dead_rows()):
            # Waits at most 1 s for the table, so that no reader queues behind it for long. When it cannot, the deleted
            # rows are still dead rows of the table, and the next clean-up (every ingest) tries again.
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
                connection.execute(text("SET lock_timeout = '1s'"))
                connection.execute(text("VACUUM FULL documents"))
        return gone

    def _dead_rows(self) -> bool:
        """Whether PostgreSQL still keeps deleted rows of the table in its files (a VACUUM FULL that did not happen)."""
        with self.engine.connect() as connection:
            return bool(connection.execute(text(
                "SELECT n_dead_tup FROM pg_stat_user_tables WHERE relname = 'documents'")).scalar())

    def indexes(self) -> list[dict]:
        """Every index that has rows here: its id, versions, documents, and when it last wrote. For finding the rows of an
        index that no longer exists (a deleted folder, a removed volume, an outside database that was switched off)."""
        with Session(self.engine) as session:
            rows = session.execute(select(DocumentRow.index_id, func.min(DocumentRow.index_version), func.max(DocumentRow.index_version),
                                          func.count(), func.max(DocumentRow.stored_at)).group_by(DocumentRow.index_id)).all()
        return [{"index_id": r[0], "versions": f"{r[1]}-{r[2]}" if r[1] != r[2] else str(r[1]), "rows": r[3], "last_written": r[4]}
                for r in rows]

    def forget_index(self, identity: str) -> int:
        """Delete every row of one index, then rewrite the table (PostgreSQL)."""
        with Session(self.engine) as session, session.begin():
            gone = session.execute(delete(DocumentRow).where(DocumentRow.index_id == identity)).rowcount or 0
        if gone and self.engine.dialect.name == "postgresql":
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
                connection.execute(text("SET lock_timeout = '5s'"))
                connection.execute(text("VACUUM FULL documents"))
        return gone

    def stored_versions(self) -> list[int]:
        """The versions of this index that have rows here."""
        with Session(self.engine) as session:
            return sorted(session.scalars(select(DocumentRow.index_version).where(
                DocumentRow.index_id == self.scope[0]).distinct()).all())

    # ---------------------------------------------------------------- reading
    def count(self) -> int:
        with Session(self.engine) as session:
            return session.scalar(self._mine(select(func.count()).select_from(DocumentRow))) or 0

    def fingerprint(self) -> str:
        """Changes whenever any stored document does: a hash over every document's id, file hash and status.
        The index fingerprint covers the chunks; a change in a header line that is in no chunk (languages) shows only here."""
        with Session(self.engine) as session:
            rows = session.execute(self._mine(select(DocumentRow.doc_id, DocumentRow.content_hash, DocumentRow.status, DocumentRow.file_path))
                                   .order_by(DocumentRow.doc_id)).all()
        return hashlib.sha256(json.dumps([list(row) for row in rows]).encode()).hexdigest()[:16]

    def list_versions(self, candidate_id: str) -> list[Stored]:
        """Every CV stored for one candidate: the current one first, then the older ones, newest first."""
        with Session(self.engine) as session:
            rows = session.scalars(self._mine(select(DocumentRow).where(
                DocumentRow.kind == "cv", func.lower(DocumentRow.candidate_id) == candidate_id.strip().lower()))).all()
            found = [_stored(r) for r in rows]
        return sorted(found, key=lambda d: (d.status == "current", d.updated or ""), reverse=True)

    def get_cv(self, candidate_id: str, version: str | None = None) -> Stored | None:
        """The current CV of a candidate. An older one only when asked for: by the year it was updated, or by its doc id."""
        versions = self.list_versions(candidate_id)
        if version is None or not versions:
            return versions[0] if versions else None
        wanted = str(version).strip().lower()
        if re.fullmatch(r"\d{4}", wanted):
            return next((d for d in versions if (d.updated or "").startswith(wanted)), None)
        return next((d for d in versions if d.doc_id.lower() == wanted), None)

    def get_document(self, doc_id: str) -> Stored | None:
        """One document by its doc id, whatever its kind or status ("cand-009-2023", "job-ml-01")."""
        with Session(self.engine) as session:
            row = session.scalars(self._mine(select(DocumentRow).where(func.lower(DocumentRow.doc_id) == doc_id.strip().lower()))).first()
            return _stored(row) if row else None

    def get_job(self, job_id: str) -> Stored | None:
        wanted = job_id.strip().lower()
        with Session(self.engine) as session:
            row = session.scalars(self._mine(select(DocumentRow).where(
                DocumentRow.kind == "job", (func.lower(DocumentRow.job_id) == wanted) | (func.lower(DocumentRow.doc_id) == wanted)))).first()
            return _stored(row) if row else None

    def list_jobs(self) -> list[Stored]:
        """Every job post, by job id."""
        with Session(self.engine) as session:
            found = [_stored(r) for r in session.scalars(self._mine(select(DocumentRow).where(DocumentRow.kind == "job"))).all()]
        return sorted(found, key=lambda d: (d.job_id or d.doc_id).upper())

    def current_cvs(self) -> list[Stored]:
        """The current CV of every candidate, by candidate id: what job matching ranks. One query, not one per candidate."""
        with Session(self.engine) as session:
            found = [_stored(r) for r in session.scalars(self._mine(select(DocumentRow).where(
                DocumentRow.kind == "cv", DocumentRow.status == "current", DocumentRow.candidate_id.is_not(None)))).all()]
        return sorted(found, key=lambda d: (d.candidate_id.upper(), d.doc_id))

    def list_candidates(self) -> list[CandidateLine]:
        """One line per candidate, by id."""
        with Session(self.engine) as session:
            ids = session.scalars(self._mine(select(DocumentRow.candidate_id).where(
                DocumentRow.kind == "cv", DocumentRow.candidate_id.is_not(None))).distinct()).all()
        lines = []
        for candidate_id in sorted(ids):
            versions = self.list_versions(candidate_id)
            d = versions[0]
            lines.append(CandidateLine(candidate_id, d.name, d.headline, d.location, d.years, d.doc_id, len(versions)))
        return lines

    def find_candidates(self, text: str) -> list[Mention]:
        """Every name the text mentions, in order, each with the candidates it points at.
        Always a name: a candidate id ("CAND-009") or a full name ("Tamar Klein"), in any case, as whole words.
        Sometimes a name: a first or last name alone, only next to a CV word ("Klein's CV", "the resume of Tamar")."""
        with Session(self.engine) as session:
            people = sorted({(cid, name or "") for cid, name in session.execute(self._mine(select(
                DocumentRow.candidate_id, DocumentRow.name).where(DocumentRow.kind == "cv", DocumentRow.candidate_id.is_not(None))))})
        found: dict[tuple[int, int], tuple[str, set[str]]] = {}        # (start, end) → the words, the candidate ids

        def look(pattern: str, candidate_id: str, inside_ok: bool) -> None:
            for m in re.finditer(pattern, text, re.I):
                span = m.span("name")
                if not inside_ok and any(a <= span[0] and span[1] <= b and (a, b) != span for a, b in found):
                    continue                                            # "Haddad" inside "Lina Haddad": already counted
                found.setdefault(span, (m.group("name"), set()))[1].add(candidate_id)

        for candidate_id, name in people:                               # first what always counts: ids and full names
            look(rf"(?<![\w-])(?P<name>{re.escape(candidate_id)})(?!\w)", candidate_id, True)
            words = [re.escape(w) for w in name.split()]
            if len(words) >= 2:
                look(r"(?<!\w)(?P<name>" + r"\s+".join(words) + r")(?!\w)", candidate_id, True)
        for candidate_id, name in people:                               # then a first or last name alone, next to a CV word
            words = [re.escape(w) for w in name.split()]
            for part in ({words[0], words[-1]} if len(words) >= 2 else set()):
                look(rf"(?<!\w)(?P<name>{part})(?:['’]s)?\s+{CV_WORD}(?!\w)", candidate_id, False)
                look(rf"(?<!\w){CV_WORD}\s+(?:of|for|from|by)\s+(?P<name>{part})(?!\w)", candidate_id, False)
        return [Mention(words, tuple(sorted(ids)), start) for (start, _), (words, ids) in sorted(found.items())]


def database_path(index_dir: str | pathlib.Path) -> pathlib.Path:
    return pathlib.Path(index_dir).resolve() / DB_FILE


def outside_url():
    """CV_RAG_DATABASE_URL with the password from CV_RAG_DATABASE_PASSWORD_FILE put in, or None when there is no outside
    database. The password is in the URL object only: printed, SQLAlchemy shows it as ***."""
    settings = get_settings()
    if not settings.database_url:
        return None
    url = make_url(settings.database_url)
    password = settings.secret("database_password_file")
    return url.set(password=password) if password else url


def open_database(index_dir: str | pathlib.Path, must_exist: bool = False) -> Database:
    """The database of an index version: the current version of `index_dir`, or `index_dir` itself when it is a version
    folder (the one a pipeline reads: open_database(pipeline.home), or one being built). CV_RAG_DATABASE_URL when it is
    set, else the SQLite file in the version folder. `must_exist`: for commands that only read, so that they do not create
    an empty database and then find nothing in it."""
    try:
        home = home_of(index_dir)                               # the current version's folder, or a version being built
    except FileNotFoundError:
        raise DatabaseMissing(f"There is no index in {index_dir} yet. Run: python -m cv_rag index") from None
    _, identity, version = scope_of(home)
    url = outside_url()
    if url is None:
        identity = ""                                           # one SQLite file per version: the file is the scope (a copied folder reads its own)
        path = database_path(home)
        if must_exist and not path.is_file():
            raise DatabaseMissing(f"There is no database in {path.parent} yet. Run: python -m cv_rag index")
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path}"
    database = Database(url, (identity, version))
    if must_exist and database.count() == 0:
        database.close()
        raise DatabaseMissing(f"The database holds nothing for version {version} of the index in {index_dir}. Run: python -m cv_rag index")
    return database


_FOR_CLEANING: dict[str, Database] = {}             # one Database per outside URL, kept: the clean-up runs often


def drop_old_rows(index_dir) -> int:
    """In an outside database, delete this index's rows of every version whose folder is gone (index.prune calls this).
    Nothing to do for the SQLite file of a version: it goes with its folder."""
    url = outside_url()
    identity = index_id(index_dir)
    if url is None or not identity:
        return 0
    key = url.render_as_string(hide_password=True)
    database = _FOR_CLEANING.get(key)
    if database is None:
        database = _FOR_CLEANING[key] = Database(url, (identity, 0))
    database.scope = (identity, 0)
    return database.drop_versions(set(all_versions(index_dir)))
