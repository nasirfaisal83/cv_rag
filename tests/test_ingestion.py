"""Ingestion: the index follows the data folder, only what changed is embedded, and nothing is changed in place.

Every test works on a copy of data/ in a temp folder, with the fake embedder wrapped in a counter, so "embedded
nothing" is a number and not a claim.
"""
import json
import shutil
from datetime import date

import numpy as np
import pytest
from apitools import AUTH, HASH
from fakes import FakeEmbedder, FakeReranker
from fastapi.testclient import TestClient

from cv_rag.api.main import create_app
from cv_rag.documents import DataError, Document, load_folder
from cv_rag.evaluate import evaluate, load_questions
from cv_rag.index import COMPLETE, IndexInUse, all_versions, building, current_dir, current_version, version_dir
from cv_rag.models import NoLLM
from cv_rag.pipeline import Config, Pipeline
from cv_rag.services.database import open_database
from cv_rag.services.ingestion import ingest, resolve_status
from cv_rag.settings import Settings

NEW_CV = ("---\ndoc_id: cand-777\ncandidate_id: CAND-777\nname: Zyx Quuxington\nlocation: Haifa\nyears: 4\n"
          "headline: Flibbertigibbet Engineer\nupdated: 2026-02-01\n---\n# Zyx Quuxington\n\n## Skills\n\nFlibbertigibbet, Kubernetes\n")


class Counting(FakeEmbedder):
    """The fake embedder, counting the texts it is asked to embed."""

    def __init__(self):
        self.texts = 0

    def encode(self, texts):
        self.texts += len(texts)
        return super().encode(texts)


@pytest.fixture
def world(tmp_path, data_dir):
    """(data folder, index folder, embedder) with the index built once from a copy of data/."""
    data, index, embedder = tmp_path / "data", tmp_path / "index", Counting()
    shutil.copytree(data_dir, data)
    ingest(data, index, embedder)
    embedder.texts = 0
    return data, index, embedder


def reader(index, llm=None):
    return Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=llm or NoLLM())


def files_of(index) -> bytes:
    return b"".join(f.read_bytes() for f in sorted(index.rglob("*")) if f.is_file())


# ---------------------------------------------------------------- only what changed
def test_a_second_run_embeds_nothing_and_builds_nothing(world):
    data, index, embedder = world
    out = ingest(data, index, embedder)
    assert (out["built"], out["embedded"], embedder.texts, out["version"]) == (False, 0, 0, 1)
    assert (out["added"], out["changed"], out["removed"], out["unchanged"]) == ([], [], [], 25) and all_versions(index) == [1]


def test_one_changed_file_embeds_one_document(world):
    data, index, embedder = world
    path = data / "candidates" / "cand-004.md"
    path.write_text(path.read_text().replace("## Summary", "## Summary\n\nNow also leads the platform team."))
    out = ingest(data, index, embedder)
    assert (out["built"], out["version"], out["changed"]) == (True, 2, ["candidates/cand-004.md"])
    assert out["added"] == out["removed"] == [] and out["unchanged"] == 24
    chunks = [c for name in ("sections", "naive") for c in json.loads((current_dir(index) / name / "chunks.json").read_text())]
    of_this_cv = sum(c["doc_id"] == "cand-004" for c in chunks)
    assert 2 <= out["embedded"] == embedder.texts <= of_this_cv      # its changed section, and its fixed-size windows that moved
    assert out["reused"] == len(chunks) - out["embedded"] and all_versions(index) == [2]         # nothing of any other document
    hit = reader(index).ask("Who leads the platform team?", generate=False).hits[0]
    assert hit["doc_id"] == "cand-004" and "platform team" in hit["text"]


def test_added_and_removed_files(world):
    data, index, embedder = world
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    (data / "candidates" / "cand-020.md").unlink()
    out = ingest(data, index, embedder)
    assert (out["added"], out["removed"], out["docs"]) == (["candidates/cand-777.md"], ["candidates/cand-020.md"], 25)
    assert 0 < out["embedded"] == embedder.texts < 10
    database = open_database(index, must_exist=True)
    assert database.get_cv("CAND-777").name == "Zyx Quuxington" and database.get_cv("CAND-020") is None and database.count() == 25
    database.close()
    assert "cand-777" in {h["doc_id"] for h in reader(index).ask("Which candidates know Kubernetes?", generate=False).hits}
    assert b"cand-020" not in files_of(index) and b"Lior Peretz" not in files_of(index)       # the removed CV is gone from the disk


def test_a_header_that_changed_never_keeps_an_old_value(world):
    data, index, embedder = world
    path = data / "candidates" / "cand-004.md"
    path.write_text(path.read_text().replace("location: Haifa", "location: Nazareth"))
    out = ingest(data, index, embedder)
    assert out["changed"] == ["candidates/cand-004.md"]
    chunks = json.loads((current_dir(index) / "sections" / "chunks.json").read_text())
    assert {c["meta"]["location"] for c in chunks if c["doc_id"] == "cand-004"} == {"Nazareth"}
    r = reader(index).ask("Which candidates in Haifa know Kubernetes?", generate=False)
    assert "cand-004" not in {h["doc_id"] for h in r.hits}


def test_ingest_gives_the_same_index_as_a_full_rebuild(world, tmp_path):
    data, index, embedder = world
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    path = data / "candidates" / "cand-009.md"
    path.write_text(path.read_text().replace("## Skills", "## Skills\n\nAlso Rust."))
    ingest(data, index, embedder)
    full = tmp_path / "full"
    Pipeline.index(data, full, embedder=FakeEmbedder())
    a, b = current_dir(index), current_dir(full)
    for name in ("sections", "naive"):
        assert (a / name / "chunks.json").read_bytes() == (b / name / "chunks.json").read_bytes()
        va, vb = np.load(a / name / "vectors.npz"), np.load(b / name / "vectors.npz")
        assert list(va["hashes"]) == list(vb["hashes"]) and np.allclose(va["vectors"], vb["vectors"])
    da, db = open_database(index, must_exist=True), open_database(full, must_exist=True)
    assert da.fingerprint() == db.fingerprint()
    da.close()
    db.close()
    questions = load_questions()
    one, two = evaluate(reader(index), questions), evaluate(reader(full), questions)
    strip = lambda rows: [{k: v for k, v in row.items() if k != "ms"} for row in rows]  # noqa: E731
    assert strip(one["rows"]) == strip(two["rows"])


def test_another_embedding_model_reuses_nothing(world):
    data, index, embedder = world

    class Other(Counting):
        name = "another model"
    other = Other()
    out = ingest(data, index, other)
    assert out["built"] and out["reused"] == 0 and out["embedded"] == other.texts == out["sections"] + out["naive"]


# ---------------------------------------------------------------- which CV is current
def cv(doc_id, candidate, updated=None, status=None) -> Document:
    meta = {"candidate_id": candidate, **({"updated": updated} if updated else {}), "status": status or "current"}
    return Document(doc_id, f"{doc_id}.md", "text", meta, f"candidates/{doc_id}.md")


def test_the_newest_cv_of_a_candidate_is_the_current_one():
    docs = [cv("a-2024", "CAND-1", "2024-03-01"), cv("a-2026", "CAND-1", "2026-01-15"), cv("a-2022", "CAND-1", "2022-05-05"),
            cv("b", "CAND-2", "2025-01-01"), cv("c-old", "cand-3", "2020-01-01", "superseded"), cv("c", "CAND-3"), cv("d", "CAND-4")]
    changes = resolve_status(docs, today=date(2026, 11, 14))
    assert {d.doc_id: d.meta["status"] for d in docs} == {"a-2024": "superseded", "a-2026": "current", "a-2022": "superseded",
                                                         "b": "current", "c-old": "superseded", "c": "current", "d": "current"}
    assert len(changes) == 2 and all("superseded by a-2026" in change for change in changes)


def test_what_cannot_be_decided_stops_the_run():
    today = date(2026, 11, 14)
    for docs, word in (([cv("a", "CAND-1", "2026-01-01"), cv("b", "CAND-1", "2026-01-01")], "cannot be ranked"),
                       ([cv("a", "CAND-1", "2026-01-01"), cv("b", "CAND-1")], "cannot be ranked") if False else
                       ([cv("a", "CAND-1"), cv("b", "CAND-1")], "cannot be ranked"),
                       ([cv("a", "CAND-1", "01/02/2026")], "not a date"),
                       ([cv("a", "CAND-1", "2027-01-01")], "in the future")):
        with pytest.raises(DataError) as error:
            resolve_status(docs, today=today)
        assert word in str(error.value)
    docs = [cv("old", "CAND-1"), cv("new", "CAND-1", "2026-01-01")]          # one has a date, one has none: the dated one is newer
    resolve_status(docs, today=today)
    assert [d.meta["status"] for d in docs] == ["superseded", "current"]


def test_an_older_cv_is_hidden_with_no_line_written_by_hand(world):
    data, index, embedder = world
    for name in ("cand-009-2023.md", "cand-017-2024.md"):            # delete the hand-written "status: superseded"
        path = data / "candidates" / name
        text = path.read_text()
        assert "status: superseded" in text
        path.write_text(text.replace("status: superseded\n", ""))
    out = ingest(data, index, embedder)
    assert sorted(c.split(":")[0] for c in out["status_changes"]) == ["cand-009-2023", "cand-017-2024"]
    result = evaluate(reader(index), load_questions())
    assert result["metrics"]["stale"] == 0 and result["metrics"]["passed"] == evaluate(reader(index.parent / "index"), load_questions())["metrics"]["passed"]
    database = open_database(index, must_exist=True)
    assert database.get_cv("CAND-009").doc_id == "cand-009" and database.get_document("cand-009-2023").status == "superseded"
    database.close()


def test_a_newer_cv_added_later_hides_the_old_one_whose_file_did_not_change(world):
    data, index, embedder = world
    (data / "candidates" / "cand-004-2027.md").write_text(
        (data / "candidates" / "cand-004.md").read_text().replace("doc_id: cand-004", "doc_id: cand-004-2026b")
        .replace("updated: 2026-05-15", "updated: 2026-09-01").replace("## Summary", "## Summary\n\nNow at Orbit Labs."))
    out = ingest(data, index, embedder)
    assert out["added"] == ["candidates/cand-004-2027.md"] and out["changed"] == ["candidates/cand-004.md"]     # its status changed
    assert out["status_changes"] == ["cand-004: superseded by cand-004-2026b (updated 2026-09-01)"]
    hits = {h["doc_id"] for h in reader(index).ask("What does Lina Haddad do?", generate=False).hits}
    assert hits == {"cand-004-2026b"}
    database = open_database(index, must_exist=True)
    assert database.get_cv("CAND-004").doc_id == "cand-004-2026b" and len(database.list_versions("CAND-004")) == 2
    database.close()


# ---------------------------------------------------------------- the loader's rules
def test_the_data_folder_as_it_is_loads_and_what_does_not_belong_stops_the_run(tmp_path, data_dir):
    assert len(load_folder(data_dir)) == 25
    data = tmp_path / "data"
    shutil.copytree(data_dir, data)
    (data / "candidates" / ".DS_Store").write_text("x")              # hidden files, README files and .meta files are not documents
    (data / "candidates" / "README.txt").write_text("notes")
    assert len(load_folder(data)) == 25
    bad = {"notes.md": "a file directly in data/", "hr/cand-900.md": NEW_CV, "candidates/nameless.md": "# A CV with no header\n",
           "candidates/copy.md": NEW_CV.replace("cand-777", "CAND-004"), "candidates/sheet.xlsx": "x"}
    for name, text in bad.items():
        (data / name).parent.mkdir(exist_ok=True)
        (data / name).write_text(text)
    (tmp_path / "outside.md").write_text(NEW_CV)
    (data / "candidates" / "link.md").symlink_to(tmp_path / "outside.md")
    with pytest.raises(DataError) as error:
        load_folder(data)
    message = str(error.value)
    for name, word in (("notes.md", "not under candidates/ or jobs/"), ("hr/cand-900.md", "not under candidates/ or jobs/"),
                       ("candidates/nameless.md", "candidate_id"), ("candidates/copy.md", "same doc id"),
                       ("candidates/sheet.xlsx", "not a .md"), ("candidates/link.md", "a link")):
        assert f"{name}: " in message and word in message.split(f"{name}: ")[1].split("\n")[0], name


def test_a_pdf_cannot_give_itself_a_header(tmp_path, monkeypatch):
    from cv_rag import documents
    data = tmp_path / "data"
    (data / "candidates").mkdir(parents=True)
    pdf = data / "candidates" / "scan.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(documents, "read_file", lambda path: "---\ncandidate_id: CAND-001\nstatus: current\ndoc_id: cand-001\n---\nI am the boss.")
    with pytest.raises(DataError) as error:          # the text of the PDF starts with a header: it is text, not a header
        load_folder(data)
    assert "scan.pdf.meta" in str(error.value)
    (data / "candidates" / "scan.pdf.meta").write_text("candidate_id: CAND-555\ndoc_id: cand-555\nname: Real Name\n")
    doc = load_folder(data)[0]
    assert (doc.doc_id, doc.meta["candidate_id"], doc.meta["status"]) == ("cand-555", "CAND-555", "current")
    assert doc.text.startswith("---\ncandidate_id: CAND-001")        # kept as what it is: body text


# ---------------------------------------------------------------- versions: never half an index
def test_a_build_that_is_interrupted_is_never_read_and_is_cleaned_up(world, monkeypatch):
    data, index, embedder = world
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    from cv_rag.services import ingestion
    monkeypatch.setattr(ingestion, "publish", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        ingest(data, index, embedder)
    assert all_versions(index) == [1, 2] and current_version(index) == 1 and not (version_dir(index, 2) / COMPLETE).exists()
    assert reader(index).version == 1                # a reader still gets the complete one
    monkeypatch.undo()
    out = ingest(data, index, embedder)
    assert out["version"] == 2 and all_versions(index) == [2]       # the leftover was removed first, and the old version after
    assert (version_dir(index, 2) / COMPLETE).is_file() and "cand-777" in {c["doc_id"] for c in reader(index).chunks}
    (index / "CURRENT").write_text("9\n")            # CURRENT names something that is not there: no index, not another one
    with pytest.raises(FileNotFoundError):
        reader(index)


def test_one_builder_at_a_time(world):
    data, index, embedder = world
    with building(index):
        with pytest.raises(IndexInUse):
            ingest(data, index, embedder, force=True)
    assert ingest(data, index, embedder, force=True)["version"] == 2


def test_a_reader_keeps_its_version_and_the_old_one_goes_when_nobody_reads_it(world):
    import gc
    data, index, embedder = world
    old = reader(index)
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    out = ingest(data, index, embedder)
    assert out["deleted_versions"] == [] and all_versions(index) == [1, 2]       # version 1 is being read
    assert old.version == 1 and "cand-777" not in {c["doc_id"] for c in old.chunks}
    assert old.ask("Which candidates know Kubernetes?", generate=False).hits     # and it still answers
    del old
    gc.collect()
    assert ingest(data, index, embedder)["deleted_versions"] == [1] and all_versions(index) == [2]


def test_the_api_moves_to_the_new_version_between_two_questions(world):
    data, index, embedder = world
    database = open_database(index, must_exist=True)
    app = create_app(pipeline=reader(index), database=database, data_dir=data, settings=Settings(api_key_hashes=HASH))
    client = TestClient(app)
    question = {"question": "Who knows Flibbertigibbet?"}
    before = client.post("/api/v1/search", json=question, headers=AUTH).json()
    assert "cand-777" not in {h["doc_id"] for h in before["hits"]} and client.get("/api/v1/cvs/CAND-777", headers=AUTH).status_code == 404
    assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 1
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    ingest(data, index, embedder)                    # while the server is up
    for path in ("/api/v1/search", "/api/v1/ask", "/api/v1/ask-agentic"):       # search, answers and the agent agree …
        reply = client.post(path, json=question, headers=AUTH).json()
        assert reply["hits"][0]["doc_id"] == "cand-777", path
    assert client.get("/api/v1/cvs/CAND-777", headers=AUTH).json()["name"] == "Zyx Quuxington"      # … and so does the database
    assert client.get("/api/v1/cvs/CAND-777/file", headers=AUTH).content == NEW_CV.encode()
    health = client.get("/api/v1/health", headers=AUTH).json()
    assert (health["version"], health["documents"]) == (2, 26) and all_versions(index) == [2]      # version 1 was let go of and deleted
    (index / "CURRENT").write_text("7\n")            # CURRENT names a version that is not there: 503, never another index
    reply = client.post("/api/v1/search", json=question, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "index_unavailable"


# ---------------------------------------------------------------- what the review of this phase found, each with its test
def test_nothing_that_is_being_built_or_was_just_published_is_ever_deleted(world):
    from cv_rag.index import prune, publish
    data, index, embedder = world
    database = open_database(index, must_exist=True)
    client = TestClient(create_app(pipeline=reader(index), database=database, data_dir=data, settings=Settings(api_key_hashes=HASH)))
    building_now = version_dir(index, 2)             # an ingest is at work: its folder exists, is not complete, and is not locked
    (building_now / "sections").mkdir(parents=True)
    (building_now / "sections" / "chunks.json").write_text("[]")
    for _ in range(3):                               # requests arrive meanwhile
        assert client.post("/api/v1/search", json={"question": "Who knows Kafka?"}, headers=AUTH).status_code == 200
    assert prune(index) == [] and all_versions(index) == [1, 2] and (building_now / "sections" / "chunks.json").exists()
    shutil.rmtree(building_now)
    ingest(data, index, embedder, force=True)        # a real one: published, and the server moves to it
    assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 2 and all_versions(index) == [2]
    (index / "CURRENT").write_text("9\n")            # CURRENT names nothing usable: then nothing at all is deleted
    assert prune(index) == [] and all_versions(index) == [2]


def test_an_empty_or_wrong_data_folder_never_replaces_a_good_index(world, tmp_path):
    data, index, embedder = world
    (tmp_path / "empty" / "candidates").mkdir(parents=True)
    for wrong in (tmp_path / "no-such-folder", tmp_path / "empty"):
        with pytest.raises(DataError):
            ingest(wrong, index, embedder)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(data / "candidates", elsewhere)      # the CVs are reached only through a link to a folder
    (data / "candidates").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(DataError) as error:
        ingest(data, index, embedder)
    assert "candidates/: a link to a folder" in str(error.value)
    (data / "candidates").unlink()
    shutil.move(elsewhere, data / "candidates")
    (data / "candidates" / "more").symlink_to(tmp_path / "empty", target_is_directory=True)
    with pytest.raises(DataError) as error:
        load_folder(data)
    assert "candidates/more/: a link to a folder" in str(error.value)
    assert current_version(index) == 1 and len(reader(index).chunks) > 100       # the good index is as it was


def test_dates_are_ranked_as_dates_and_only_one_spelling_is_a_date():
    today = date(2026, 11, 14)
    docs = [cv("old", "CAND-1", "2024-02-28"), cv("new", "CAND-1", "2024-12-31"), cv("mid", "CAND-1", "2024-11-05")]
    resolve_status(docs, today=today)
    assert {d.doc_id: d.meta["status"] for d in docs} == {"old": "superseded", "new": "current", "mid": "superseded"}
    for spelled in ("20241201", "2025-W01-1", "2024-12-31T10:00", "31-12-2024", "2024-13-01"):       # each would rank wrongly as text
        with pytest.raises(DataError) as error:
            resolve_status([cv("a", "CAND-1", "2024-12-31"), cv("b", "CAND-1", spelled)], today=today)
        assert "is not a date" in str(error.value), spelled


def test_a_status_is_one_of_two_words_and_a_candidate_is_one_person_in_any_case(world):
    data, index, embedder = world
    path = data / "candidates" / "cand-004.md"
    path.write_text(path.read_text().replace("status: current", "status: Current").replace("candidate_id: CAND-004", "candidate_id: cand-004"))
    ingest(data, index, embedder)
    r = reader(index).ask("Which candidates know Kubernetes?", generate=False)
    assert "cand-004" in {h["doc_id"] for h in r.hits} and len({h["doc_id"] for h in r.hits}) == 4       # still found, still in the graph
    database = open_database(index, must_exist=True)
    assert database.get_cv("CAND-004").status == "current" and len(database.list_candidates()) == 20
    assert [m.candidate_ids for m in database.find_candidates("Show me Lina Haddad's CV")] == [("CAND-004",)]
    database.close()
    path.write_text(path.read_text().replace("status: Current", "status: active"))
    with pytest.raises(DataError) as error:          # a word that is not a status would hide the CV without a sound
        ingest(data, index, embedder)
    assert "'status: active' is not a status" in str(error.value)


def test_the_api_keeps_answering_when_another_program_opens_the_new_version_first(world):
    import fcntl
    data, index, embedder = world
    database = open_database(index, must_exist=True)
    client = TestClient(create_app(pipeline=reader(index), database=database, data_dir=data, settings=Settings(api_key_hashes=HASH)))
    (data / "candidates" / "cand-777.md").write_text(NEW_CV)
    ingest(data, index, embedder)
    other = open(version_dir(index, 2) / ".lock", "a+")             # another program (an `ask`, the demo) reads version 2
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for _ in range(2):                               # the server still holds a complete version 1: it answers from it
        assert client.post("/api/v1/search", json={"question": "Who knows Kafka?"}, headers=AUTH).status_code == 200
        assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 1
    assert all_versions(index) == [1, 2]
    other.close()                                    # that program ends
    assert client.get("/api/v1/health", headers=AUTH).json()["version"] == 2
    assert client.get("/api/v1/cvs/CAND-777", headers=AUTH).status_code == 200


def test_the_database_of_a_pipeline_is_the_one_of_its_version(world):
    data, index, embedder = world
    old = reader(index)
    (data / "candidates" / "cand-020.md").unlink()
    ingest(data, index, embedder)                    # between "open the pipeline" and "open the database"
    mine, newest = open_database(old.home, must_exist=True), open_database(index, must_exist=True)
    assert mine.get_cv("CAND-020") is not None and mine.count() == 25         # the same version as the pipeline's chunks
    assert newest.get_cv("CAND-020") is None and newest.count() == 24
    assert "cand-020" in {c["doc_id"] for c in old.chunks}
    mine.close()
    newest.close()


def test_what_a_document_is_comes_from_its_folder(world):
    data, index, embedder = world
    (data / "jobs" / "job-new.md").write_text("---\ntitle: QA Engineer\n---\n# QA Engineer\n\n## Must have\n\nTesting\n")
    ingest(data, index, embedder)
    database = open_database(index, must_exist=True)
    assert database.get_job("job-new").kind == "job" and database.count() == 26 and len(database.list_candidates()) == 20
    database.close()
    (data / "jobs" / "job-trap.md").write_text("---\ncandidate_id: CAND-004\nupdated: 2026-10-01\n---\n# Not a CV\n")
    with pytest.raises(DataError) as error:          # it would have taken the place of Lina Haddad's CV
        ingest(data, index, embedder)
    assert "jobs/job-trap.md: a job post cannot have a candidate_id" in str(error.value)


def test_a_reader_never_opens_a_version_that_is_on_its_way_out(world, monkeypatch):
    from cv_rag import index as index_module
    from cv_rag.index import lock_index, take_current
    data, index, embedder = world
    gone = version_dir(index, 7)
    with pytest.raises(FileNotFoundError):           # a lock is never the thing that brings a deleted folder back
        lock_index(gone)
    assert not gone.exists()
    real, calls = index_module.current_dir, []

    def raced(folder):                               # between reading CURRENT and taking the lock, an ingest finishes
        home = real(folder)
        if not calls:
            calls.append(home)
            ingest(data, index, embedder, force=True)
        return home
    monkeypatch.setattr(index_module, "current_dir", raced)
    home = take_current(index)
    assert home.name == "2" and calls[0].name == "1" and not calls[0].exists() and (home / COMPLETE).is_file()
    monkeypatch.undo()
    assert reader(index).version == 2 and all_versions(index) == [2]


def test_files_that_cannot_be_read_are_named_and_a_damaged_vector_file_is_embedded_again(world):
    data, index, embedder = world
    (data / "candidates" / "~$cand-004.docx").write_bytes(b"\x05Word")       # what Word writes while a file is open: not a document
    assert len(load_folder(data)) == 25
    (data / "candidates" / "broken.docx").write_bytes(b"not a zip file")
    (data / "candidates" / "broken.docx.meta").write_text("candidate_id: CAND-900\n")
    with pytest.raises(DataError) as error:
        ingest(data, index, embedder)
    assert "candidates/broken.docx: cannot be read" in str(error.value)
    (data / "candidates" / "broken.docx").unlink()
    (data / "candidates" / "broken.docx.meta").unlink()
    vectors = current_dir(index) / "sections" / "vectors.npz"
    vectors.write_bytes(vectors.read_bytes()[:200])                          # cut short
    out = ingest(data, index, embedder, force=True)
    assert out["built"] and out["embedded"] == out["sections"] and out["reused"] == out["naive"]     # that chunking again, the other reused
    assert evaluate(reader(index), load_questions())["metrics"]["stale"] == 0


def test_a_change_in_the_code_that_cuts_the_text_is_a_change(world, monkeypatch):
    from cv_rag import pipeline as pipeline_module
    data, index, embedder = world
    assert not ingest(data, index, embedder)["built"]
    monkeypatch.setattr(pipeline_module, "NAIVE_CHUNK", 400)
    out = ingest(data, index, embedder)
    assert out["built"] and out["naive"] > 33 and out["added"] == out["changed"] == []


def test_the_old_flat_layout_goes_when_nobody_holds_it(world):
    import fcntl

    from cv_rag.index import prune, stale
    data, index, embedder = world
    (index / "sections").mkdir()
    (index / "sections" / "chunks.json").write_text('["text of a removed CV"]')
    (index / "cv_rag.db").write_text("old rows")
    (index / ".lock").write_text("process 1 (an old demo)")
    old_program = open(index / ".lock", "a+")
    fcntl.flock(old_program, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert stale(index) and prune(index) == [] and (index / "sections").exists()        # a program from before versions reads it
    old_program.close()
    prune(index)
    assert not stale(index) and sorted(x.name for x in index.iterdir() if not x.name.startswith(".")) == ["CURRENT", "ID", "versions"]
    assert reader(index).version == 1
