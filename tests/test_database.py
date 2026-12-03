"""The CV database: every document comes back whole, names are matched strictly, old versions only on request."""
import pathlib
import shutil

import pytest
from fakes import FakeEmbedder

from cv_rag.documents import parse_front_matter, read_file
from cv_rag.pipeline import Pipeline
from cv_rag.services.database import DatabaseMissing, open_database

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture
def db(indexed):
    database = open_database(indexed, must_exist=True)      # filled by Pipeline.index, in the session's temp index
    yield database
    database.close()


def test_every_document_comes_back_equal_to_its_file(db, data_dir):
    files = sorted(p for p in data_dir.rglob("*.md") if not p.stem.lower().startswith("readme"))
    assert len(files) == 25 == db.count()
    for path in files:
        header, body = parse_front_matter(read_file(path))
        doc_id = header.get("doc_id") or path.stem                                            # the loader's rule: no id, the file's name
        doc = db.get_job(header["job_id"]) if "job_id" in header else db.get_cv(header["candidate_id"], doc_id)
        assert doc is not None, path.name
        assert doc.text == body and doc.doc_id == doc_id, path.name                           # the body, whole and unchanged
        assert doc.kind == ("job" if "job_id" in header else "cv")
        for key in ("title", "candidate_id", "job_id", "name", "headline", "location", "department", "updated"):
            assert getattr(doc, key) == header.get(key), (path.name, key)
        assert doc.status == header["status"] and doc.years == header.get("years")          # years is a number, as in the header
        assert doc.languages == [s.strip() for s in header.get("languages", "").split(",") if s.strip()]
        assert doc.file_name == path.name and doc.file_path == path.relative_to(data_dir).as_posix()
        assert [s["title"] for s in doc.sections][0] == "Profile" and all(s["text"] in doc.text for s in doc.sections)
    cv = db.get_cv("CAND-009")
    assert [s["title"] for s in cv.sections] == ["Profile", "Summary", "Skills", "Experience", "Education"]


def test_candidates_are_found_by_id_and_by_full_name(db):
    people = db.list_candidates()
    assert len(people) == 20 and sum(p.versions for p in people) == 22
    for p in people:
        for text in (p.candidate_id, p.candidate_id.lower(), p.name, p.name.upper(), f"Show me {p.name}'s CV, please"):
            mentions = db.find_candidates(text)
            assert [m.candidate_ids for m in mentions] == [(p.candidate_id,)], text
    two = db.find_candidates("Compare Tamar Klein with CAND-004 and tell me who knows Go")
    assert [(m.text, m.candidate_ids) for m in two] == [("Tamar Klein", ("CAND-009",)), ("CAND-004", ("CAND-004",))]   # in order
    assert db.find_candidates("cand-009-2023")[0].candidate_ids == ("CAND-009",)             # a doc id names its candidate


def test_a_lone_name_counts_only_next_to_a_cv_word(db):
    for text in ("Klein's CV", "show me Klein’s resume", "the CV of Klein", "the profile for Tamar", "Tamar CV"):
        assert [m.candidate_ids for m in db.find_candidates(text)] == [("CAND-009",)], text
    for text in ("Who knows Cohen's kappa?", "Who used Maya for 3D modelling?", "Is Golan a good place for an office?",
                 "Which candidates know Kafka?", "Tamar is a common name", "the CV summary"):
        assert db.find_candidates(text) == [], text
    assert len(db.find_candidates("Lina Haddad's CV")) == 1                                  # not also "Haddad" on its own


def test_a_name_shared_by_two_candidates_is_ambiguous(tmp_path, data_dir):
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    shutil.copy(FIXTURES / "second_lina.md", data / "candidates" / "cand-901.md")
    assert Pipeline.index(data, index, embedder=FakeEmbedder())["database"] == 26
    database = open_database(index)
    assert [m.candidate_ids for m in database.find_candidates("Lina's CV")] == [("CAND-004", "CAND-901")]   # two people: fetch nothing
    assert [m.candidate_ids for m in database.find_candidates("Lina Haddad's CV")] == [("CAND-004",)]
    assert [m.candidate_ids for m in database.find_candidates("Saba's CV")] == [("CAND-901",)]
    database.close()


def test_an_older_cv_comes_only_on_request(db):
    current = db.get_cv("CAND-009")
    assert current.doc_id == "cand-009" and current.status == "current" and "Go" in current.headline
    assert db.get_cv("cand-009").doc_id == "cand-009"                                        # ids in any case
    old = db.get_cv("CAND-009", "2023")
    assert old.doc_id == "cand-009-2023" and old.status == "superseded" and "Node.js" in old.text
    assert db.get_cv("CAND-009", "cand-009-2023") == old and db.get_cv("CAND-009", "2026") == current
    assert [d.doc_id for d in db.list_versions("CAND-009")] == ["cand-009", "cand-009-2023"]   # the current one first
    assert db.get_cv("CAND-009", "1999") is None and db.get_cv("CAND-009", "cand-004") is None
    assert db.get_cv("CAND-999") is None and db.list_versions("CAND-999") == []
    assert len(db.list_versions("CAND-004")) == 1
    job = db.get_job("job-ml-01")
    assert job.kind == "job" and job.job_id == "JOB-ML-01" and "Must have" in job.text and db.get_job("JOB-XX-99") is None


def test_a_removed_file_leaves_the_database(tmp_path, data_dir):
    data, index = tmp_path / "data", tmp_path / "index"
    shutil.copytree(data_dir, data)
    with pytest.raises(DatabaseMissing):                                                     # reading before any index was built
        open_database(index, must_exist=True)
    Pipeline.index(data, index, embedder=FakeEmbedder())
    database = open_database(index, must_exist=True)
    assert database.count() == 25 and database.get_cv("CAND-020") is not None
    (data / "candidates" / "cand-020.md").unlink()
    assert Pipeline.index(data, index, embedder=FakeEmbedder())["database"] == 24
    assert database.count() == 25                    # a database belongs to its version: what was open stays as it was
    database.close()
    database = open_database(index, must_exist=True)                                         # the new version's
    assert database.count() == 24 and database.get_cv("CAND-020") is None and database.find_candidates("CAND-020") == []
    database.close()
