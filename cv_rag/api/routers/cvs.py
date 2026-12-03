"""Whole documents from the database: the candidates, one CV, its file, one job post.

These read only the database: no search, no model, no LLM.

The file endpoint is the one place where the API opens a file by a path. That path is never taken from the
request. The request gives a candidate id (letters, digits and hyphens only); the path comes from the database
row that `index` wrote, and even so it is resolved and must be an ordinary file inside the data folder.
"""
from __future__ import annotations

import pathlib
from dataclasses import asdict

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from ..dependencies import Holder, get_holder
from ..errors import NotFound
from ..schemas import CandidateId, JobId, Version

router = APIRouter(tags=["documents"])


def _cv(holder: Holder, candidate_id: str, version: str | None):
    doc = holder.database.get_cv(candidate_id, version)
    if doc is None:
        raise NotFound("There is no such CV.")
    return doc


def safe_file(data_dir: pathlib.Path, relative: str) -> pathlib.Path:
    """The file of a stored document, or 404: it must be an ordinary file, not a link, inside the data folder."""
    root, raw = data_dir.resolve(), data_dir / relative
    path = raw.resolve()
    if raw.is_symlink() or not path.is_relative_to(root) or not path.is_file():
        raise NotFound("The file of this document is not available.")
    return path


@router.get("/candidates", summary="Every candidate: id, name, headline, city, years, and how many CVs are stored.")
def candidates(holder: Holder = Depends(get_holder)) -> list[dict]:
    return [asdict(line) for line in holder.database.list_candidates()]


@router.get("/cvs/{candidate_id}", summary="One whole CV: the current one, or an older one with ?version=.")
def cv(candidate_id: CandidateId, version: Version = None, holder: Holder = Depends(get_holder)) -> dict:
    doc = _cv(holder, candidate_id, version)
    versions = [{"doc_id": v.doc_id, "updated": v.updated, "status": v.status}
                for v in holder.database.list_versions(candidate_id)]
    return {**doc.as_dict(), "versions": versions}


@router.get("/cvs/{candidate_id}/file", response_class=FileResponse, summary="The CV's original file, as a download.")
def cv_file(candidate_id: CandidateId, version: Version = None, holder: Holder = Depends(get_holder)):
    doc = _cv(holder, candidate_id, version)
    return FileResponse(safe_file(holder.data_dir, doc.file_path), filename=doc.file_name,
                        media_type="application/octet-stream")


@router.get("/jobs/{job_id}", summary="One job post.")
def job(job_id: JobId, holder: Holder = Depends(get_holder)) -> dict:
    doc = holder.database.get_job(job_id)
    if doc is None:
        raise NotFound("There is no such job post.")
    return doc.as_dict()
