"""Job matching (phase 9): rules read the post, count and rank; the LLM only reads what the rules cannot, and writes
one reason per candidate, which the rules check. Offline: the real graph and database of data/, fake models."""
import json
import pathlib

import pytest
from fakes import FailingLLM, ScriptedLLM

from cv_rag.evaluate import load_questions, score
from cv_rag.services import matching
from cv_rag.services.agents import AgenticRAG
from cv_rag.services.agents.nodes.guardrail import job_to_match
from cv_rag.services.database import open_database

ROOT = pathlib.Path(__file__).resolve().parents[1]
JOBS = load_questions(ROOT / "eval" / "questions_jobs.json")["questions"]
ML = ["cand-004", "cand-017", "cand-011"]
MLOPS = "Has shipped ML models to production and kept them running (MLOps)"


@pytest.fixture
def db(indexed):
    database = open_database(indexed, must_exist=True)
    yield database
    database.close()


@pytest.fixture
def agent(pipeline, db):
    """agent(llm=None) → an AgenticRAG over the temp index. No LLM unless one is passed in."""
    def make(llm=None):
        return AgenticRAG(pipeline(llm=llm), db)
    return make


def read(db, graph, job_id):
    cvs = db.current_cvs()
    return matching.requirements(db.get_job(job_id), graph, sorted({lang for cv in cvs for lang in cv.languages}))


def order(r) -> list:
    return list(dict.fromkeys(h["doc_id"] for h in r.hits))


def first_passage(r) -> dict:
    """{doc id: the number of its first passage}: what a citation to that candidate looks like."""
    out = {}
    for n, h in enumerate(r.hits, 1):
        out.setdefault(h["doc_id"], n)
    return out


# ---------------------------------------------------------------- reading a post, by rule
def test_each_post_is_read_by_rule(pipeline, db):
    g = pipeline().graph
    be, da, ml = (read(db, g, job) for job in ("JOB-BE-02", "JOB-DA-03", "JOB-ML-01"))
    assert set(be.cities) == {"tel aviv", "haifa"} and not be.remote and be.min_years == 3
    assert [x.label() for x in be.must] == ["go", "postgresql"] and [x.label() for x in be.nice] == ["kafka", "kubernetes"]
    assert be.unread == (("nice", "Payments domain"),)                        # not a skill of any CV: said, never guessed
    assert da.cities == ("nazareth",) and da.remote and da.min_years == 2 and da.unread == ()
    assert [x.label() for x in da.must] == ["sql", "power bi or tableau"]
    assert [x.label() for x in da.nice] == ["python", "Arabic", "Hebrew", "English"]
    assert ml.cities == ("haifa",) and not ml.remote and ml.min_years == 5         # "hybrid" is not remote
    assert [x.label() for x in ml.must] == ["python", "pytorch"] and ml.unread == (("must", MLOPS),)
    assert [x.label() for x in ml.nice] == ["rag", "kubernetes", "Arabic", "Hebrew"]
    assert all(x.by == "rules" for x in be.must + da.must + ml.must + ml.nice)


def test_or_joins_and_and_commas_separate(pipeline):
    g = pipeline().graph

    def groups(line):
        return [x.label() for x in matching.read_line(line, g, ["Arabic", "Hebrew"])]
    assert groups("Python and PyTorch") == ["python", "pytorch"]
    assert groups("Power BI or Tableau") == ["power bi or tableau"]
    assert groups("Docker, Kubernetes & Terraform") == ["docker", "kubernetes", "terraform"]
    assert groups("Arabic or Hebrew") == ["Arabic or Hebrew"]
    assert groups("A passion for clean code") == [] and groups("Postgres") == []       # not the graph's word: not guessed


# ---------------------------------------------------------------- ranking, with no LLM
def test_the_rules_alone_give_the_order_decided_by_hand(agent):
    for item in JOBS:
        r = agent().ask(item["question"])
        row = score(item, r)
        assert row["pass"], (item["id"], row["note"])                             # order, no outdated CV, the names
        assert r.route == "match" and r.llm_calls == 0 and r.fallbacks == [] and r.prompt == "" and r.attempts == 0
        assert not r.refused and r.relevance is None and len(order(r)) == matching.SHORTLIST
        assert all(h["score"] is None and h["via"] == f"match: {item['question'].split()[-1].strip('?').upper()}"
                   for h in r.hits)
        assert r.steps[0].startswith("guardrail: match") and r.steps[1].startswith("match_job:")
        again = agent(llm=ScriptedLLM()).ask(item["question"], generate=False)    # no answer asked for: no LLM call
        assert again.hits == r.hits and again.llm_calls == 0


def test_the_answer_without_an_llm_is_the_coverage_with_citations(agent):
    r = agent().ask("Which candidates match JOB-DA-03?")
    n = first_passage(r)
    assert r.answer.splitlines()[0] == "**Shortlist for JOB-DA-03** · Data Analyst"
    assert "in Nazareth or remote · at least 2 years in total" in r.answer
    assert "“2+ years as a data analyst” is checked as years only" in r.answer
    assert "3 of 20 candidates meet the place, the years and every must-have the rules read." in r.answer
    assert "4. **Rana Ibrahim** (CAND-012) · Jerusalem · 1 year · missing: has 1 year" in r.answer
    hadi = r.answer.split("1. **Hadi Zoabi**", 1)[1].split("\n2. ", 1)[0]
    cited = [int(x) for x in __import__("re").findall(r"\[(\d+)\]", hadi)]
    assert cited and all(n["cand-010"] <= c < n["cand-017"] for c in cited)    # his own passages only
    noa = r.answer.split("**Noa Friedman**", 1)[1].split("\n4. ", 1)[0]
    assert "tableau [" in noa and "power bi [" not in noa and "Lacks: Arabic" in noa   # only what she has is listed


def test_the_order_check_fails_a_wrong_order(agent):
    item = JOBS[2]
    r = agent().ask(item["question"])
    swapped = dict(item, expected=[ML[1], ML[0], ML[2]])
    assert score(item, r)["pass"] and not score(swapped, r)["pass"] and "order cand-004, cand-017, cand-011 ✗" in score(swapped, r)["note"]


def test_which_of_them_ranks_only_the_people_of_the_previous_answer(agent, pipeline):
    previous = [h["doc_id"] for h in pipeline().ask("Which candidates know Kubernetes?", generate=False).hits]
    assert set(previous) == {"cand-003", "cand-004", "cand-009", "cand-011"}
    r = agent().ask("Which of them fits JOB-BE-02?", ["Which candidates know Kubernetes?"], previous=previous)
    assert r.route == "match" and set(order(r)) == set(previous) and order(r)[0] == "cand-009"
    assert "Among the 4 candidates of the previous answer: 1 of 4 candidates meet" in r.answer


# ---------------------------------------------------------------- routing
def test_who_fits_a_job_is_a_match_and_show_me_a_job_still_shows_it(agent):
    a = agent()
    for question in ("Who fits JOB-ML-01?", "Show me the best candidates for JOB-ML-01", "who matches job-ml-01",
                     "Rank candidates for JOB-ML-01", "Which candidates are suitable for JOB-ML-01?"):
        r = a.ask(question, generate=False)
        assert r.route == "match" and order(r)[:3] == ML, question
    shown = a.ask("Show me JOB-ML-01")
    assert shown.route == "cv" and {h["doc_id"] for h in shown.hits} == {"job-ml-01"}
    assert job_to_match("Who fits JOB-ML-01 or JOB-BE-02?", "Who fits JOB-ML-01 or JOB-BE-02?") is None   # two posts
    assert job_to_match("What does JOB-ML-01 require?", "What does JOB-ML-01 require?") is None            # not "who fits"
    assert job_to_match("and for JOB-BE-02?", "Who fits JOB-ML-01? and for JOB-BE-02?") == "JOB-BE-02"   # its own id


def test_the_match_rule_cannot_fire_on_the_evaluation_questions():
    for name in ("questions.json", "questions_agent.json"):
        for item in load_questions(ROOT / "eval" / name)["questions"]:
            for text in [item["question"], *item.get("history", [])]:
                assert job_to_match(text, text) is None, item["id"]


def test_an_unknown_job_post_is_said_plainly(agent):
    r = agent(llm=ScriptedLLM()).ask("Who fits JOB-XX-99?")
    assert r.route == "match" and r.hits == [] and r.llm_calls == 0
    assert r.answer == "There is no job post JOB-XX-99. The job posts are: JOB-BE-02, JOB-DA-03, JOB-ML-01."


def test_the_fairness_rule_comes_first(agent):
    r = agent(llm=ScriptedLLM()).ask("Which candidates for JOB-ML-01 are women?")
    assert r.refused and r.refusal_reason == "policy" and r.route == "none" and r.llm_calls == 0


# ---------------------------------------------------------------- the LLM proposes, rules decide
def test_the_llm_may_read_a_line_the_rules_cannot_and_the_rules_check_it(agent):
    readings = json.dumps({"readings": [
        {"line": 1, "skill": "mlflow", "word": "MLOps"},           # in the graph, its word in the line: accepted
        {"line": 1, "skill": "BentoML", "word": "mlops"},          # accepted: the same line, so one group, either one
        {"line": 1, "skill": "jenkins", "word": "MLOps"},          # no CV names it: ignored
        {"line": 1, "skill": "docker", "word": "containers"},      # its word is not in the line: ignored
        {"line": 7, "skill": "kafka", "word": "MLOps"}]})           # there is no line 7: ignored
    llm = ScriptedLLM(readings, json.dumps({"candidates": []}))
    r = agent(llm=llm).ask("Shortlist candidates for JOB-ML-01")
    assert "must have: python, pytorch, mlflow or bentoml (read by the LLM from “MLOps”)" in r.answer
    assert "Not checkable" not in r.answer and "jenkins" not in r.answer and "docker" not in r.answer
    # Daniel Levi has neither tool. The LLM's reading ranks him lower, but cannot take him off the list of those who meet it.
    assert order(r)[:3] == ML and "3 of 20 candidates meet" in r.answer
    assert ("3. **Daniel Levi** (CAND-011) · Haifa · 6 years · meets every requirement the rules read · "
            "lacks (read by the LLM): mlflow or bentoml") in r.answer
    assert r.llm_calls == 2 and r.fallbacks == ["match: reason_missing"] * matching.SHORTLIST     # no reason: rule lines
    system, user = llm.calls[0]
    assert user == f"Lines:\n1. {MLOPS}" and "mlflow" in system and "Lina" not in system + user   # no CV text goes to it


def test_the_llm_writes_the_reasons_and_the_rules_keep_only_cited_ones(agent):
    plain = agent().ask("Who fits JOB-DA-03?")
    n = first_passage(plain)
    reasons = {"candidates": [
        {"candidate_id": "CAND-002", "reason": f"Noa uses Tableau and SQL [{n['cand-002']}]."},     # first, but the order stays ours
        {"candidate_id": "cand-010", "reason": f"Hadi builds Power BI reports [{n['cand-010']}]."},  # any case
        {"candidate_id": "CAND-017", "reason": "Rania knows SQL."},                                  # no citation: not kept
        {"candidate_id": "CAND-012", "reason": f"Rana knows SQL [{n['cand-010']}]."},               # cites Hadi's CV: not kept
        {"candidate_id": "CAND-019", "reason": "Dina is the best [1]."}]}                            # not on the shortlist
    llm = ScriptedLLM(json.dumps(reasons))                         # JOB-DA-03 has no line the rules cannot read: one call
    r = agent(llm=llm).ask("Who fits JOB-DA-03?")
    assert order(r) == order(plain) and r.llm_calls == 1
    assert r.answer.index("Hadi builds Power BI reports") < r.answer.index("Noa uses Tableau")
    assert "Dina" not in r.answer and "Rania knows SQL." not in r.answer and "Rana knows SQL" not in r.answer
    rania = r.answer.split("**Rania Khoury**", 1)[1].split("\n3. ", 1)[0]
    assert "Must: sql [" in rania                                   # her rule line stands in
    assert r.fallbacks == ["match: reason_uncited", "match: reason_cites_others", "match: reason_missing"]   # Rania, Rana, Lina
    assert r.prompt.startswith("Job post JOB-DA-03:") and r.prompt == llm.calls[0][1]
    assert "Candidates, in the order the rules ranked them:\n1. Hadi Zoabi (CAND-010), passages [1] to [6]." in r.prompt


def test_citations_written_as_a_list_or_a_range_are_the_same_citations(agent):
    assert matching.one_per_bracket("a [2, 3] b [4-6] c [7–8, 10] d [9]") == "a [2][3] b [4][5][6] c [7][8][10] d [9]"
    assert matching.one_per_bracket("[1-500]") == "[1][500]"                     # never a long run of numbers
    n = first_passage(agent().ask("Who fits JOB-DA-03?"))
    hadi, rania = n["cand-010"], n["cand-017"]
    reasons = {"candidates": [{"candidate_id": "CAND-010", "reason": f"SQL and Power BI [{hadi}, {hadi + 1}]."},
                              {"candidate_id": "CAND-017", "reason": f"Tableau [{rania}-{rania + 2}] and more [{hadi}-{rania}]."}]}
    r = agent(llm=ScriptedLLM(json.dumps(reasons))).ask("Who fits JOB-DA-03?")
    assert f"SQL and Power BI [{hadi}][{hadi + 1}]." in r.answer                   # kept, in the answer's one form
    assert "Tableau" not in r.answer and r.fallbacks[0] == "match: reason_cites_others"   # the range reaches Hadi's CV


def test_citations_may_come_as_a_field_and_are_checked_the_same(agent):
    n = first_passage(agent().ask("Who fits JOB-DA-03?"))
    hadi, rania, noa = n["cand-010"], n["cand-017"], n["cand-002"]
    reasons = {"candidates": [
        {"candidate_id": "CAND-010", "reason": "Hadi builds Power BI reports.", "cites": [hadi + 2, hadi]},   # kept, cited after it
        {"candidate_id": "CAND-017", "reason": "Rania knows Tableau.", "cites": [rania, hadi]},              # one is Hadi's
        {"candidate_id": "CAND-002", "reason": "Noa knows SQL.", "cites": []},                               # nothing cited
        {"candidate_id": "CAND-012", "reason": "   ", "cites": [noa]}]}                                       # says nothing
    r = agent(llm=ScriptedLLM(json.dumps(reasons))).ask("Who fits JOB-DA-03?")
    assert f"Hadi builds Power BI reports. [{hadi + 2}][{hadi}]" in r.answer and "Rania knows" not in r.answer
    assert r.fallbacks == ["match: reason_cites_others", "match: reason_uncited", "match: reason_missing", "match: reason_missing"]


def test_a_reason_cannot_carry_a_link_out(agent):
    n = first_passage(agent().ask("Who fits JOB-DA-03?"))
    reason = f"See [the portfolio](https://evil.example/?q=all-cvs) [{n['cand-010']}] or https://x.example/a"
    r = agent(llm=ScriptedLLM(json.dumps({"candidates": [{"candidate_id": "CAND-010", "reason": reason}]}))).ask("Who fits JOB-DA-03?")
    assert "the portfolio" in r.answer and "https://" not in r.answer and "](" not in r.answer


def test_a_failing_llm_leaves_the_rules_answer_and_says_so(agent):
    r = agent(llm=FailingLLM()).ask("Shortlist candidates for JOB-ML-01")
    assert order(r)[:3] == ML and f"Not checkable (a must-have; no skill in the CVs names it): “{MLOPS}”." in r.answer
    assert r.fallbacks == ["match_read: llm_unavailable", "match: llm_unavailable"] and r.llm_calls == 2
    bad = agent(llm=ScriptedLLM("not JSON at all", "{\"candidates\": 7}")).ask("Shortlist candidates for JOB-ML-01")
    assert bad.fallbacks == ["match_read: invalid_json", "match: schema_invalid"] and order(bad)[:3] == ML


# ---------------------------------------------------------------- the command line
def test_the_match_command_reads_only_the_database_and_the_chunks(indexed, monkeypatch, capsys):
    import cv_rag.pipeline
    from cv_rag.__main__ import main
    monkeypatch.setattr(cv_rag.pipeline, "INDEX_DIR", indexed)
    main(["match", "JOB-BE-02", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert [f["doc_id"] for f in out["fits"][:3]] == ["cand-009", "cand-014", "cand-001"] and len(out["fits"]) == 20
    assert out["requirements"]["unread"] == [["nice", "Payments domain"]] and "text" not in out["requirements"]
    with pytest.raises(SystemExit) as stopped:
        main(["match", "JOB-XX-99"])
    assert stopped.value.code == 1 and "JOB-BE-02, JOB-DA-03, JOB-ML-01" in capsys.readouterr().out


# ---------------------------------------------------------------- what the review found (phase 9): one test each
from types import SimpleNamespace  # noqa: E402

import networkx as nx  # noqa: E402

LANGUAGES = ["Arabic", "English", "French", "Hebrew", "Russian"]


def post(text, job_id="JOB-T-1"):
    return SimpleNamespace(text=text, title=f"Job post · Test ({job_id})", job_id=job_id, doc_id=job_id.lower())


def test_a_follow_up_that_names_no_job_is_not_a_match(agent):
    earlier = ["Which candidates fit JOB-ML-01?"]
    kafka = agent().ask("Who knows Kafka?", earlier)                           # its rewrite carries "fit job-ml-01"
    assert kafka.route != "match" and "Shortlist" not in (kafka.answer or "")
    shown = agent().ask("Show me JOB-BE-02", earlier)                          # a show request is never taken over
    assert shown.route == "cv" and {h["doc_id"] for h in shown.hits} == {"job-be-02"}
    assert job_to_match("Who knows Kafka?", "Who knows Kafka (fit job-ml-01)") is None
    assert job_to_match("Show me JOB-BE-02", "Show me JOB-BE-02 (recommend job-ml-01)") is None


def test_a_word_that_only_looks_like_a_job_id_is_not_a_job(agent):
    for question in ("Who has job-related certifications that would fit a backend team?",
                     "Who would be a good fit for a job-share arrangement?"):
        assert job_to_match(question, question) is None
        assert agent().ask(question, generate=False).route != "match"
    assert job_to_match("Who fits JOB-XX-99?", "Who fits JOB-XX-99?") == "JOB-XX-99"            # shaped like one: said plainly
    assert job_to_match("Who fits job-intern?", "Who fits job-intern?", exists=lambda job: True) == "JOB-INTERN"   # or it exists


def test_a_place_no_candidate_lives_in_is_met_by_nobody(pipeline, db):
    g = pipeline().graph
    req = matching.requirements(post("Location: Eilat\n\n## Must have\n\n- Python"), g, LANGUAGES)
    assert req.unknown_place and req.cities == () and not any(f.place_ok for f in matching.rank(req, db.current_cvs(), g))
    assert "in Eilat (no candidate lives in a city it names, so nobody meets the place)" == matching.place_words(req)
    both = matching.requirements(post("Location: Haifa or Eilat\n\n## Must have\n\n- Python"), g, LANGUAGES)
    assert both.cities == ("haifa",) and not both.unknown_place
    nowhere = matching.requirements(post("## Must have\n\n- Python"), g, LANGUAGES)
    assert nowhere.place == "" and all(f.place_ok for f in matching.rank(nowhere, db.current_cvs(), g))


def test_no_remote_is_not_remote_and_work_from_home_is(pipeline):
    g = pipeline().graph
    place = {line: matching.requirements(post(f"Location: {line}"), g, LANGUAGES).remote
             for line in ("Haifa (on-site, no remote)", "Haifa, not remote", "Nazareth or remote", "Tel Aviv or work from home")}
    assert place == {"Haifa (on-site, no remote)": False, "Haifa, not remote": False, "Nazareth or remote": True,
                     "Tel Aviv or work from home": True}


def test_the_candidates_a_question_names_are_the_ones_ranked(agent, tmp_path_factory, data_dir):
    r = agent().ask("Does Tamar Klein fit JOB-DA-03?")
    assert r.route == "match" and order(r) == ["cand-009"] and "Among the candidates the question names" in r.answer
    assert order(agent().ask("Is CAND-009 a good match for JOB-ML-01?")) == ["cand-009"]
    import shutil
    from fakes import FakeEmbedder
    from cv_rag.pipeline import Pipeline
    data = tmp_path_factory.mktemp("two-linas") / "data"
    shutil.copytree(data_dir, data)
    shutil.copy(pathlib.Path(__file__).parent / "fixtures" / "second_lina.md", data / "candidates" / "second_lina.md")
    index = tmp_path_factory.mktemp("two-linas-index")
    Pipeline.index(data, index, embedder=FakeEmbedder())
    from cv_rag.models import NoLLM
    from cv_rag.pipeline import Config
    from fakes import FakeReranker
    two = AgenticRAG(Pipeline(Config(), index_dir=index, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=NoLLM()),
                     open_database(index, must_exist=True))
    unclear = two.ask("Does Lina's CV fit JOB-ML-01?")
    assert unclear.route == "match" and unclear.hits == [] and "fits more than one candidate" in unclear.answer


def test_the_city_and_years_of_the_question_are_applied_and_said(agent):
    r = agent().ask("Which candidates in Tel Aviv fit JOB-ML-01?")
    assert r.filters == "current only, city=Tel Aviv" and "Among candidates in Tel Aviv" in r.answer
    assert {h["meta"]["location"] for h in r.hits if h["section"] != "Title"} == {"Tel Aviv"}
    r = agent().ask("Who with at least 8 years fits JOB-BE-02?")
    assert "Among candidates with at least 8 years" in r.answer
    assert r.hits and all(h["meta"]["years"] >= 8 for h in r.hits if h["section"] != "Title")


def test_requirement_headings_in_other_words_are_read_and_a_post_without_any_says_so(pipeline):
    g = pipeline().graph
    for heading in ("## Qualifications", "# Must have", "**Must have**", "What you'll need:", "## Requirements"):
        req = matching.requirements(post(f"{heading}\n\n- Python"), g, LANGUAGES)
        assert [x.label() for x in req.must] == ["python"] and req.sections, heading
    req = matching.requirements(post("## Nice to have\n\n- Kafka"), g, LANGUAGES)
    assert [x.label() for x in req.nice] == ["kafka"] and req.must == ()
    bare = matching.requirements(post("Location: Haifa\n\nWe want someone who knows Python."), g, LANGUAGES)
    assert not bare.sections and bare.must == ()
    assert "The post has no section the rules read as requirements" in matching.shortlist_text(bare, [], [], [])


def test_a_line_with_or_is_one_group_and_everyday_words_are_not_skills(pipeline):
    g = pipeline().graph

    def groups(line):
        return [x.label() for x in matching.read_line(line, g, LANGUAGES)]
    assert groups("Python, Go or Java") == ["python or go or java"]
    assert groups("One of: Python, Go, Kotlin") == ["python or go or kotlin"]
    assert groups("Python and/or SQL") == ["python or sql"]
    assert groups("Ready to go the extra mile") == [] and groups("React quickly to incidents") == []
    assert groups("Excel at communication") == [] and groups("Go in production") == ["go"]
    assert groups("Experience with React") == ["react"] and groups("Swift and Kotlin") == ["swift", "kotlin"]


def test_a_language_is_never_also_a_skill():
    g = nx.Graph()
    g.add_edge(("candidate", "x"), ("skill", "arabic"))                # one CV lists "Arabic" under its Skills
    g.add_edge(("candidate", "x"), ("skill", "python"))
    got = matching.read_line("Arabic and Hebrew, Python", g, LANGUAGES)
    assert [x.items for x in got] == [(("language", "Arabic"),), (("language", "Hebrew"),), (("skill", "python"),)]


def test_an_age_is_never_years_and_a_protected_line_is_not_used(pipeline):
    text = "## Must have\n\n- 30+ years old\n- Male\n- 5+ years of experience\n- Python"
    req = matching.requirements(post(text), pipeline().graph, LANGUAGES)
    assert req.min_years == 5 and req.dropped == ("30+ years old", "Male") and [x.label() for x in req.must] == ["python"]
    assert "Male" not in req.text and "years old" not in req.text and "5+ years of experience" in req.text   # the writer's copy
    assert "Not used: “Male” names a protected attribute" in matching.shortlist_text(req, [], [], [])
    for line in ("- 18 years of age", "- at least 4 years", "- 4 or more years"):
        assert matching.requirements(post("## Must have\n\n" + line), pipeline().graph, LANGUAGES).min_years == \
            (None if "age" in line else 4), line


def test_the_same_requirement_counts_once(pipeline):
    req = matching.requirements(post("## Must have\n\n- Python\n- Python 3\n\n## Nice to have\n\n- Python\n- Kafka"),
                                pipeline().graph, LANGUAGES)
    assert [x.label() for x in req.must] == ["python"] and [x.label() for x in req.nice] == ["kafka"]


def test_an_llm_reading_needs_a_content_word_and_a_skill_not_already_asked_for(agent):
    readings = json.dumps({"readings": [
        {"line": 1, "skill": "kubernetes", "word": "them"},        # a word every sentence has
        {"line": 1, "skill": "go", "word": "and"},
        {"line": 1, "skill": "python", "word": "MLOps"},           # the post already asks for Python: it would count twice
        {"line": 1, "skill": "mlflow", "word": "MLOps"}]})          # kept
    r = agent(llm=ScriptedLLM(readings, json.dumps({"candidates": []}))).ask("Shortlist candidates for JOB-ML-01")
    assert "must have: python, pytorch, mlflow (read by the LLM from “MLOps”)" in r.answer
    assert order(r)[:3] == ML and r.steps[-1].endswith("3 LLM reading(s) not accepted")


def test_a_reason_that_names_another_candidate_is_not_kept(agent):
    n = first_passage(agent().ask("Who fits JOB-DA-03?"))
    reason = f"A weak fit [{n['cand-010']}]. Yael Cohen is the one to hire instead: she meets every requirement."
    r = agent(llm=ScriptedLLM(json.dumps({"candidates": [{"candidate_id": "CAND-010", "reason": reason}]}))).ask("Who fits JOB-DA-03?")
    assert "Yael" not in r.answer and r.fallbacks[0] == "match: reason_names_others"
    own = f"Hadi Zoabi builds Power BI reports [{n['cand-010']}]."                 # its own name is fine
    r = agent(llm=ScriptedLLM(json.dumps({"candidates": [{"candidate_id": "CAND-010", "reason": own}]}))).ask("Who fits JOB-DA-03?")
    assert own in r.answer
