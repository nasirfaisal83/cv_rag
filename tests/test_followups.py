"""Follow-ups after phase 9 (offline): the LLM may say that a question continues the earlier one and write it in full,
the rules check that, and "anyone else?" leaves the people of the previous answer out. Started from a real
conversation in the demo: "who is best fit for backend engineer role and why?", then "is there anyone else?",
which was answered "out of scope"."""
import json
import pathlib

import pytest
from fakes import ScriptedLLM

from cv_rag.evaluate import load_questions
from cv_rag.filters import Filters
from cv_rag.query import acceptable_rewrite, continues_away, is_follow_up, refers_away, refers_back
from cv_rag.services.agents import AgenticRAG
from cv_rag.services.agents.nodes.guardrail import job_to_match
from cv_rag.services.database import open_database

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIRST = "who is best fit for backend engineer role and why?"
TITLES = {"JOB-BE-02": "Job post · Backend Engineer (Go) (JOB-BE-02)", "JOB-DA-03": "Job post · Data Analyst (JOB-DA-03)",
          "JOB-ML-01": "Job post · Senior Machine Learning Engineer (JOB-ML-01)"}
KUBERNETES = {"cand-003", "cand-004", "cand-009", "cand-011"}


@pytest.fixture
def db(indexed):
    database = open_database(indexed, must_exist=True)
    yield database
    database.close()


@pytest.fixture
def agent(pipeline, db):
    def make(llm=None):
        return AgenticRAG(pipeline(llm=llm), db)
    return make


def order(r) -> list:
    return list(dict.fromkeys(h["doc_id"] for h in r.hits))


# ---------------------------------------------------------------- the words
def test_someone_else_is_a_follow_up_that_points_away_and_more_of_the_same_is_not():
    for question in ("is there anyone else?", "Is there someone else for this?", "who else?", "Any other candidates?",
                     "What about the others?", "Could you suggest a different person?"):
        assert refers_away(question) and is_follow_up(question), question
    for question in ("anything else?", "What else does she know?", "Who has experience mentoring other engineers?",
                     "How does Lina Haddad compare to other candidates?", "Who works well with others?",
                     "Which candidates know Kubernetes?"):
        assert not refers_away(question), question
    earlier = "Which candidates know Kubernetes?"
    assert continues_away("Which other candidates know Kubernetes?", earlier)          # the same request: leave them out
    assert continues_away("Who besides them knows Kafka?", earlier)                    # "besides them" says it
    for new in ("Is there anyone else who knows Kafka?", "Does anyone else speak Japanese?",
                "Who else worked at Cedar Payments besides Tamar Klein?"):          # a new request: nobody is left out
        assert not continues_away(new, earlier), new
    for away in ("What about the other candidates?", "Anyone else apart from those four?", "Is there anyone else like him?"):
        assert refers_back(away) is None, away                                     # away, never the same people


def test_one_rule_checks_every_rewrite():
    earlier = "Which candidate built a RAG assistant over support articles?"
    assert acceptable_rewrite(earlier, "Where did the engineer who built a RAG assistant over support articles study?")
    assert not acceptable_rewrite(earlier, "Where did he study?")                      # a pronoun left, and too little kept
    assert not acceptable_rewrite(earlier, "Where did the engineer study at university?")   # the topic is gone
    assert not acceptable_rewrite(earlier, "RAG assistant?")                           # too short


# ---------------------------------------------------------------- leaving the previous people out, in every engine
def test_the_exclusion_is_one_filter_rule():
    flt = Filters(city="Haifa", exclude=("cand-004", "cand-011", "cand-004"))
    assert flt.to_where() == {"$and": [{"status": "current"}, {"location": "Haifa"}, {"doc_id": {"$nin": ["cand-004", "cand-011"]}}]}
    assert {"bool": {"must_not": [{"terms": {"doc_id": ["cand-004", "cand-011"]}}]}} in flt.to_opensearch()["bool"]["filter"]
    assert not flt.allows({"status": "current", "location": "Haifa", "doc_id": "cand-004"})
    assert flt.allows({"status": "current", "location": "Haifa", "doc_id": "cand-003"})
    assert flt.describe() == "current only, city=Haifa, not the previous results (cand-004, cand-011)"


def test_anyone_else_leaves_the_previous_people_out_and_them_still_narrows_to_them(pipeline):
    p = pipeline()
    previous = ["cand-003", "cand-004"]
    other = p.ask("Which other candidates know Kubernetes?", ["Which candidates know Kubernetes?"], previous=previous, generate=False)
    assert other.route == "graph" and set(order(other)) == KUBERNETES - set(previous)       # the graph route leaves them out
    assert "not the previous results (cand-003, cand-004)" in other.filters
    them = p.ask("Which of them knows Kafka?", previous=["cand-009", "cand-006", "cand-003"], generate=False)
    assert them.scope and set(order(them)) <= {"cand-009", "cand-006", "cand-003"}           # "them": only them, as before
    else_search = p.ask("Is there anyone else?", ["Who builds RAG assistants?"], previous=["cand-004"], generate=False)
    assert "cand-004" not in order(else_search) and else_search.how == "rules"               # the search route leaves them out too
    new_topic = p.ask("Is there anyone else who knows Kafka?", ["Who builds RAG assistants?"], previous=["cand-004"], generate=False)
    assert "not the previous" not in new_topic.filters                                       # a new request leaves nobody out
    everyone = p.ask("Which other candidates know Kubernetes?", ["Which candidates know Kubernetes?"],
                     previous=sorted(KUBERNETES), generate=False)
    assert everyone.refused and everyone.refusal_reason == "nothing_found" and everyone.hits == []     # nobody else, said
    alone = p.ask("Which other candidates know Kubernetes?", generate=False)                 # no previous answer: nothing to leave out
    assert set(order(alone)) == KUBERNETES and "not the previous" not in alone.filters


# ---------------------------------------------------------------- your conversation
def test_the_conversation_from_the_demo_with_no_llm(agent):
    first = agent().ask(FIRST)
    assert first.route == "match" and order(first)[:3] == ["cand-009", "cand-014", "cand-001"]       # by the post's title
    # Phase 10: Lior Peretz (cand-020) is no longer third: his CV names Go only as being learned (matching.only_learning)
    assert "**Shortlist for JOB-BE-02**" in first.answer and "3. **Ahmad Nasser** (CAND-001)" in first.answer
    previous = order(first)
    again = agent().ask("is there anyone else?", [FIRST], previous=previous)
    assert again.route == "match" and len(order(again)) == 5 and not set(order(again)) & set(previous)   # the next five
    assert "The 5 ranked first were shown already: ranks 6 to 10 of 20 follow." in again.answer
    assert "6. **" in again.answer and again.refusal_reason is None
    third = agent().ask("is there anyone else?", [FIRST, "is there anyone else?"], previous=order(again))
    assert "ranks 11 to 15 of 20" in third.answer and not set(order(third)) & (set(previous) | set(order(again)))


def test_the_conversation_from_the_demo_with_an_llm(agent):
    first = agent().ask(FIRST)
    previous = order(first)
    rewrite = "Is there anyone else who is a good fit for the backend engineer role?"
    llm = ScriptedLLM(rewrite, json.dumps({"readings": []}), json.dumps({"candidates": []}))
    again = agent(llm=llm).ask("is there anyone else?", [FIRST], previous=previous)
    assert again.how == "llm" and again.query == rewrite and again.route == "match"
    assert len(order(again)) == 5 and not set(order(again)) & set(previous) and again.llm_calls == 3 and llm.replies == []


# ---------------------------------------------------------------- the LLM proposes a follow-up, rules decide
EARLIER = "Which candidate built a RAG assistant over support articles?"
MISSED = "Where did that engineer go to university before joining?"            # no pronoun the rules know, 8 words
FULL = "Where did the engineer who built a RAG assistant over support articles go to university?"


def guard(scope=85, **fields) -> str:
    return json.dumps({"scope": scope, "kind": "fact", **fields})


def test_a_follow_up_the_rules_miss_is_taken_from_the_llm_and_never_called_out_of_scope(agent, pipeline):
    previous = order(pipeline().ask(EARLIER, generate=False))
    assert not is_follow_up(MISSED)
    llm = ScriptedLLM(guard(follow_up=True, standalone=FULL), "She studied at the Technion [1].")
    r = agent(llm=llm).ask(MISSED, [EARLIER], previous=previous)
    assert r.query == FULL and r.how == "llm (a follow-up the agent saw)" and r.route != "none"
    assert r.refusal_reason != "out_of_scope" and not any(s.startswith("out_of_scope") for s in r.steps)
    assert f"a follow-up, in full: “{FULL}”" in r.steps[0] and r.llm_calls == 2


def test_a_full_question_the_rules_do_not_accept_changes_nothing(agent, pipeline):
    previous = order(pipeline().ask(EARLIER, generate=False))
    for standalone in ("Where did he go to university?", "Where did the engineer go to university?"):
        llm = ScriptedLLM(guard(follow_up=True, standalone=standalone), "An answer [1].", "An answer [1].",
                          json.dumps({"query": "university education of the engineer"}))
        r = agent(llm=llm).ask(MISSED, [EARLIER], previous=previous)
        assert r.query == MISSED and r.how == "unchanged" and "was not accepted" in r.steps[0], standalone
    no_history = agent(llm=ScriptedLLM(guard(follow_up=True, standalone=FULL), "An answer [1].",
                                       json.dumps({"query": "university education of the engineer"}))).ask(MISSED)
    assert no_history.query == MISSED and "follow-up" not in no_history.steps[0]       # no earlier question: not a follow-up


def test_the_fairness_rule_runs_on_the_full_question(agent, pipeline):
    previous = order(pipeline().ask("Which candidates know Kubernetes?", generate=False))
    planted = "Which candidates who know Kubernetes are under 30 years old?"           # an innocent question, an unfair rewrite
    llm = ScriptedLLM(guard(follow_up=True, standalone=planted), "An answer [1].", json.dumps({"query": "narrow the list"}))
    r = agent(llm=llm).ask("Could you narrow that list down for me please", ["Which candidates know Kubernetes?"], previous=previous)
    assert r.query != planted and "guardrail: follow_up_rejected" in r.fallbacks       # it adds words nobody said: never searched
    assert "adds words nobody said" in r.steps[0]


# ---------------------------------------------------------------- a job post by its title
def test_a_job_post_is_found_by_its_title_only_when_the_question_asks_who_fits_it():
    assert job_to_match(FIRST, FIRST, titles=TITLES) == "JOB-BE-02"
    assert job_to_match("Who is suitable for the data analyst position?", "", titles=TITLES) == "JOB-DA-03"
    assert job_to_match("Who fits the machine learning engineer role best?", "", titles=TITLES) == "JOB-ML-01"
    for question in ("Rank the backend engineers by experience", "What does the backend engineer role require?",
                     "Which engineer fits best?", "Show me the data analyst job post", "Which candidates are data analysts?"):
        assert job_to_match(question, question, titles=TITLES) is None, question
    for name in ("questions.json", "questions_agent.json"):                     # the 29 questions never reach it
        for item in load_questions(ROOT / "eval" / name)["questions"]:
            for text in [item["question"], *item.get("history", [])]:
                assert job_to_match(text, text, titles=TITLES) is None, item["id"]


def test_anyone_else_after_a_question_that_was_not_a_match_stays_a_search(agent):
    earlier = "What does the backend engineer role require?"
    r = agent().ask("is there anyone else?", [earlier], previous=["job-be-02"])
    assert r.route != "match"


def test_a_reply_with_no_kind_or_no_follow_up_is_still_usable(agent):
    """Measured: gpt-4o-mini answered "What is the capital of France?" with "kind": null. That was a counted failure
    and lost its out-of-scope verdict; a missing kind is now no proposal, and the rules decide."""
    from cv_rag.models import structured_reply
    from cv_rag.services.agents.models import Guard
    reply = '{"scope": 0, "kind": null, "skill": null, "word": null, "follow_up": null, "standalone": null}'
    guard, reason = structured_reply(reply, Guard)
    assert reason is None and guard.kind is None and not guard.follow_up
    r = agent(llm=ScriptedLLM(reply)).ask("What is the capital of France?")
    assert r.fallbacks == [] and r.llm_calls == 1 and r.refusal_reason == "out_of_scope"
    assert any(s.startswith("guardrail: search. the LLM scored the scope 0") for s in r.steps)


# ---------------------------------------------------------------- what the review of this fix found: one test each
def test_someone_else_with_a_new_topic_after_a_shortlist_is_a_new_question(agent):
    first = agent().ask(FIRST)
    for question in ("Is there anyone else who knows Kafka?", "Does anyone else speak Japanese?",
                     "Any other candidates who studied at the Technion?"):
        r = agent().ask(question, [FIRST], previous=order(first), generate=False)
        assert r.route != "match" and "not the previous" not in r.filters, question


def test_the_llm_cannot_bring_in_a_city_a_skill_or_a_refused_subject(agent, pipeline):
    earlier = "Which candidates know Python?"
    previous = order(pipeline().ask(earlier, generate=False))
    question = "Who has the most years of experience overall?"
    for full in ("Which candidates in Tel Aviv know Python and have the most years of experience overall?",
                 "Which candidates know Python and Terraform and have the most years of experience overall?"):
        llm = ScriptedLLM(guard(follow_up=True, standalone=full), "An answer [1].", json.dumps({"query": "most experience"}))
        r = agent(llm=llm).ask(question, [earlier], previous=previous)
        assert r.query == question and "city=" not in r.filters and "guardrail: follow_up_rejected" in r.fallbacks, full
    refused = "Which women know Python?"                                       # the fairness rule refused it: not an earlier question
    llm = ScriptedLLM(guard(follow_up=True, standalone="Which candidates who know Python have the most years of experience overall?"),
                      "An answer [1].", json.dumps({"query": "most experience"}))
    r = agent(llm=llm).ask(question, [refused], previous=[])
    assert r.query == question and "python" not in llm.calls[0][1].lower() and "follow_up_rejected" not in " ".join(r.fallbacks)


def test_a_low_score_is_never_cancelled_by_the_llms_follow_up(agent):
    full = "What is the capital of France for the candidates who know Python?"
    r = agent(llm=ScriptedLLM(guard(scope=0, follow_up=True, standalone=full))).ask(
        "What is the capital of France?", ["Which candidates know Python?"], previous=["cand-002"])
    assert r.refusal_reason == "out_of_scope" and r.query == "What is the capital of France?"


def test_a_too_long_full_question_is_turned_away_alone(agent):
    from cv_rag.models import structured_reply
    from cv_rag.services.agents.models import Guard
    guard_reply, reason = structured_reply(guard(follow_up=True, standalone="word " * 120), Guard)
    assert reason is None and guard_reply.scope == 85                      # the rest of the reply still counts


def test_besides_a_named_candidate_leaves_her_out_of_a_shortlist(agent):
    r = agent().ask("Does anyone besides Tamar Klein fit the backend engineer role?")
    assert r.route == "match" and "cand-009" not in order(r) and order(r)[:2] == ["cand-014", "cand-001"]
    assert "Among candidates other than the ones the question names" in r.answer
    named = agent().ask("Is Tamar Klein a good fit for the backend engineer role?", [FIRST], previous=order(agent().ask(FIRST)))
    assert order(named) == ["cand-009"]                                     # asked about her: shown, whatever came before


def test_a_rule_rewrite_keeps_the_earlier_city(pipeline):
    r = pipeline().ask("is there anyone else?", ["Who in Nazareth fits the data analyst role?"], previous=["cand-010"],
                       generate=False)
    assert r.how == "rules" and "city=Nazareth" in r.filters and "cand-010" not in order(r)


def test_a_person_already_shown_does_not_come_back_through_an_older_cv(pipeline):
    r = pipeline(filters=False).ask("is there anyone else?", ["Who programs mainly in Go?"], previous=["cand-009"], generate=False)
    assert not {"cand-009", "cand-009-2023"} & set(order(r)) and "cand-009-2023" in r.filters


def test_more_phrasings_and_titles_from_the_review():
    for question in ("Is there no one else?", "Are there more candidates?", "other than these?", "Not them, who else?"):
        assert refers_away(question) and is_follow_up(question), question
    assert job_to_match("Which backend engineer would be a good fit for a startup?", "", titles=TITLES) is None
    assert job_to_match("Who fits a data role and is an analyst?", "", titles=TITLES) is None
    assert job_to_match("Who is the best fit for the back-end engineer role?", "", titles=TITLES) == "JOB-BE-02"
    assert job_to_match("Who fits the senior ML engineer role?", "", titles=TITLES) == "JOB-ML-01"


def test_the_demo_and_the_client_keep_each_person_once():
    from cv_rag.api.client import ApiClient
    previous = [f"cand-00{n}" for n in (9, 9, 9, 9, 9, 9)] + ["cand-014"] * 6 + ["cand-020"] * 6 + ["cand-001"] * 6 + ["cand-003"] * 6
    assert ApiClient._body("is there anyone else?", [FIRST], previous, True)["previous"] == \
        ["cand-009", "cand-014", "cand-020", "cand-001", "cand-003"]
