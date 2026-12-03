"""Load CVs from a folder: Markdown with a front-matter header, PDF, DOCX or plain text.

A Document keeps the file name (for citations), the body text and the header as metadata.
The header is what later lets retrieval FILTER (current version, city, years) instead of
hoping that vector similarity gets those right.
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field

SUFFIXES = {".md", ".txt", ".pdf", ".docx"}
INT_KEYS = {"years"}


@dataclass
class Document:
    doc_id: str          # "cand-004": from the header, else the file stem
    source: str          # "cand-004.md": the file name, used in citations and in the eval set
    text: str            # the body, without the header
    meta: dict = field(default_factory=dict)
    path: str = ""       # "candidates/cand-004.md": where the file is, relative to the data folder (for the database)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Split '---\\nkey: value\\n---\\nbody' into ({key: value}, body). No header → ({}, raw)."""
    if not raw.startswith("---"):
        return {}, raw
    end = raw.find("\n---", 3)
    if end == -1:
        return {}, raw
    meta: dict = {}
    for line in raw[3:end].strip().splitlines():
        if ":" not in line:
            continue
        key, value = (s.strip() for s in line.split(":", 1))
        if key in INT_KEYS and value.isdigit():
            meta[key] = int(value)
        else:
            meta[key] = value
    return meta, raw[end + 4:].lstrip("\n")


def read_file(path: pathlib.Path) -> str:
    """The text of a file. A NUL character (PDF text can hold one) is dropped: it means nothing to a reader, SQLite stores
    it and PostgreSQL refuses it, so with it one CV would make the PostgreSQL build fail."""
    return _read(path).replace("\x00", "")


def _read(path: pathlib.Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if path.suffix.lower() == ".docx":
        import docx
        d = docx.Document(path)
        paragraphs = [p.text for p in d.paragraphs]
        cells = [c.text for t in d.tables for row in t.rows for c in row.cells]   # CVs love tables
        return "\n".join(paragraphs + cells)
    return path.read_text(encoding="utf-8", errors="ignore")


class DataError(ValueError):
    """A file in the data folder that cannot be loaded as it is. The message names the file and says what to do."""


KINDS = ("candidates", "jobs")          # the top folder says what a document is


def header_of(path: pathlib.Path) -> tuple[dict, str]:
    """(header, body) of one file. A Markdown or text file carries its header itself. A PDF or DOCX gets it from a
    small file beside it (cv.pdf → cv.pdf.meta, "key: value" lines), never from its own text: the text of a CV is
    written by a stranger, and a CV whose first line is "---" must not be able to give itself an id or a status."""
    if path.suffix.lower() in (".md", ".txt"):
        return parse_front_matter(read_file(path))
    beside = path.with_name(path.name + ".meta")
    meta = parse_front_matter("---\n" + beside.read_text(encoding="utf-8", errors="ignore") + "\n---\n")[0] if beside.is_file() else {}
    return meta, read_file(path)


def load_folder(folder: str | pathlib.Path) -> list[Document]:
    """Every document under `folder`, sorted by name so runs are reproducible. Nothing is skipped silently: a file
    that does not belong, or that cannot be told apart from another, stops the run (DataError).
      - the kind of a document is its top folder: candidates/ or jobs/. A file anywhere else is an error;
      - no symbolic links, and no path that leads out of the folder;
      - only .md, .txt, .pdf and .docx. README files, .meta files and hidden files are not documents;
      - every file under candidates/ says whose it is (candidate_id);
      - no two documents with the same doc id."""
    docs, folder, problems = [], pathlib.Path(folder), []
    if not folder.is_dir():
        raise DataError(f"There is no data folder at {folder}.")
    root = folder.resolve()
    paths = []
    for here, folders, files in os.walk(folder):    # by hand, to SEE the linked folders that a plain search steps over in silence
        for name in sorted(folders):
            if (pathlib.Path(here) / name).is_symlink():
                problems.append(f"{(pathlib.Path(here) / name).relative_to(folder)}/: a link to a folder. Put the folder itself in the data folder.")
        folders[:] = sorted(name for name in folders if not (pathlib.Path(here) / name).is_symlink())
        paths += [pathlib.Path(here) / name for name in files]
    for path in sorted(paths):
        rel = path.relative_to(folder)
        if (any(part.startswith(".") for part in rel.parts) or path.name.startswith("~$")       # hidden; Word's lock file
                or path.stem.lower().startswith("readme") or path.suffix.lower() == ".meta"):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            problems.append(f"{rel}: a link, not a file. Put the file itself in the data folder.")
            continue
        if len(rel.parts) < 2 or rel.parts[0] not in KINDS:
            problems.append(f"{rel}: not under candidates/ or jobs/. Move it there, or out of the data folder.")
            continue
        if path.suffix.lower() not in SUFFIXES:
            problems.append(f"{rel}: not a .md, .txt, .pdf or .docx file. Move it out of the data folder.")
            continue
        try:
            meta, body = header_of(path)
        except Exception as e:  # noqa: BLE001  (a broken PDF or DOCX raises whatever its library likes)
            problems.append(f"{rel}: cannot be read ({type(e).__name__}). Repair it, or move it out of the data folder.")
            continue
        meta.setdefault("status", "current")
        if rel.parts[0] == "candidates":
            if not meta.get("candidate_id"):
                where = "its header" if path.suffix.lower() in (".md", ".txt") else f"a file {path.name}.meta beside it"
                problems.append(f"{rel}: a CV must say whose it is. Add a line 'candidate_id: CAND-…' to {where}.")
                continue
            meta["candidate_id"] = str(meta["candidate_id"]).strip().upper()        # "cand-009" and "CAND-009" are one person
        elif meta.get("candidate_id"):
            problems.append(f"{rel}: a job post cannot have a candidate_id. Remove the line, or move the file to candidates/.")
            continue
        docs.append(Document(meta.get("doc_id") or path.stem, path.name, body, meta, rel.as_posix()))
    seen: dict[str, str] = {}
    for doc in docs:
        if doc.doc_id.lower() in seen:
            problems.append(f"{doc.path}: has the same doc id as {seen[doc.doc_id.lower()]} ({doc.doc_id}). Give each document its own.")
        seen.setdefault(doc.doc_id.lower(), doc.path)
    if problems:
        raise DataError("The data folder cannot be loaded as it is:\n  " + "\n  ".join(problems))
    return docs
