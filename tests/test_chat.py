"""The chat agent (services/chat), offline: a scripted LLM plays the agent and calls the tools. The agent decides
(phase 10b: no rule on its judgment); what is checked is only what prevents harm: the fairness rule, a fact about a
person cited from that person's own CV, outdated CVs kept out, links disarmed, the call budget. Each test spells out
the exact LLM calls of its path; an empty script proves no call was made."""
import json
import re

import pytest
from fakes import ScriptedToolLLM, answer

from cv_rag.models import LLMUnavailable
from cv_rag.policy import POLICY_REFUSAL
from cv_rag.services import matching
from cv_rag.services.chat import ChatAgent
from cv_rag.services.chat import checks, memory
from cv_rag.services.chat.agent import MAX_CALLS, MAX_ROUNDS, UNFINISHED
from cv_rag.services.chat.tools import TOOL_NAMES
from cv_rag.services.database import open_database

KUBERNETES = ["cand-003", "cand-004", "cand-009", "cand-011"]
# The backend role of the demo conversation, as the agent would read "Go and PostgreSQL, Kafka or Kubernetes a plus, Tel
# Aviv or Haifa, 3+ years". Counted: Tamar Klein and Fadi Khalil meet it, then Ahmad Nasser (Nazareth), Karim
# Mansour, Maya Shapiro; then Lior Peretz (Go only as being learned), Lina Haddad, Daniel Levi, Sami Awad, Noa Friedman.
BACKEND = {"title": "Backend engineer", "places": ["Tel Aviv", "Haifa"], "remote": False, "min_years": 3,
           "must_have": [{"skill": "go", "or_instead": []}, {"skill": "postgresql", "or_instead": []}],
           "nice_to_have": [{"skill": "kafka", "or_instead": []}, {"skill": "kubernetes", "or_instead": []}]}
FIRST_FIVE = ["cand-009", "cand-014", "cand-001", "cand-003", "cand-006"]
PYTHON_JOB = {"title": "Python developer", "places": ["Haifa"], "remote": False, "min_years": 5,
              "must_have": [{"skill": "python", "or_instead": []}], "nice_to_have": [{"skill": "docker", "or_instead": []}]}
# In a ranking of five, each whole CV is six passages: [1] Tamar's title, [2] her Profile … [7] Fadi's title, [8] …
FIVE_PROFILES = "Tamar Klein [2], Fadi Khalil [8], Ahmad Nasser [14], Karim Mansour [20] and Maya Shapiro [26]."


@pytest.fixture
def db(indexed):
    database = open_database(indexed, must_exist=True)
    yield database
    database.close()


@pytest.fixture
def chat(pipeline, db):
    p = pipeline()

    def ask(question, *script, turns=()):
        llm = ScriptedToolLLM(*script)
        r = ChatAgent(p, db).ask(question, turns, llm=llm)
        return r, llm
    ask.pipeline = p
    return ask


def tool_outputs(llm) -> list[str]:
    """What the tools answered, in order, as the LLM saw it in its last call."""
    last = [s for s in llm.seen if "messages" in s][-1]
    return [m["content"] for m in last["messages"] if m["role"] == "tool"]


def doc_ids(r) -> list[str]:
    return list(dict.fromkeys(h["doc_id"] for h in r.hits))


def turn(r, question) -> dict:
    return {"question": question, "answer": r.answer, "cited": [h["id"] for h in r.hits]}


def _list(skill=None, city=None, min_years=None, leave_out=None):
    return ("list_candidates", {"skill": skill, "city": city, "min_years": min_years, "leave_out": leave_out})


def _search(query, people=None, city=None, min_years=None, leave_out=None):
    return ("search_cvs", {"query": query, "people": people, "city": city, "min_years": min_years, "leave_out": leave_out})


def _match(requirements, leave_out=None):
    return ("match_job", {"requirements": requirements, "leave_out": leave_out})


# ---------------------------------------------------------------- the agent decides: your message, as it should go
def test_a_vague_role_is_read_by_the_agent_ranked_and_its_assumptions_said(chat):
    """The demo message that got "Not used: go" twice and "I don't know based on the CVs": now the agent's reading of
    "a backend engineer role" is used as it is, and its answer says what it assumed."""
    q = "i have a backend engineer role and i want you to help me find best candidates for it"
    r, llm = chat(q, _match(BACKEND), answer("I assumed Go and PostgreSQL, in Tel Aviv or Haifa. " + FIVE_PROFILES))
    assert "I don't know" not in r.answer and r.fallbacks == [] and not r.refused
    assert r.answer.startswith("I assumed Go and PostgreSQL") and doc_ids(r) == FIRST_FIVE
    assert not tool_outputs(llm)[0].startswith("Not counted")


def test_the_agent_may_ask_back_with_no_marker_and_no_refusal(chat):
    r, _ = chat("i have a backend engineer role", answer("Which skills and city does the role need?", "ask_back"))
    assert r.answer == "Which skills and city does the role need?" and not r.refused and r.fallbacks == []


def test_the_counted_ranking_is_added_and_the_agents_own_order_is_kept(chat):
    r, _ = chat("Who fits my backend role?", _match(BACKEND), answer("Fadi Khalil [8] first, then Tamar Klein [2]."))
    assert r.answer.startswith("Fadi Khalil [") and r.fallbacks == []                # the agent's judgment, as written
    last = r.answer.splitlines()[-1]
    assert last.startswith("*Counted from the CVs for Backend engineer (in Tel Aviv, Haifa; 3+ years; must have go, postgresql; "
                           "nice to have kafka, kubernetes; 2 of 20 meet every requirement): 1. Tamar Klein [")
    assert "3. Ahmad Nasser [" in last and "missing: lives in Nazareth" in last
    assert doc_ids(r) == FIRST_FIVE                                                   # every name of the ranking has a source
    assert all(r.hits[n - 1]["section"] == "Profile" for n in map(int, re.findall(r"\[(\d+)\]", last)))


def test_a_described_job_is_counted_and_a_skill_no_cv_names_is_told_to_the_agent(chat):
    job = dict(PYTHON_JOB, must_have=[{"skill": "python", "or_instead": []}, {"skill": "cooking", "or_instead": []}])
    r, llm = chat("I need a Python developer in Haifa with 5+ years; Docker is a plus.", _match(job),
                  answer("Lina Haddad [2], Fadi Khalil [8], Rania Khoury [14]. No CV mentions cooking."))
    assert doc_ids(r)[:3] == ["cand-004", "cand-014", "cand-017"]
    assert tool_outputs(llm)[0].startswith("Not counted: cooking (no CV names it)") and r.fallbacks == []


def test_the_chat_never_reaches_the_saved_job_posts(chat, db):
    assert set(TOOL_NAMES) == {"search_cvs", "list_candidates", "read_cv", "show_cv", "match_job", "final_answer"}
    r, llm = chat("What are the must have requirements, Go and PostgreSQL and Kafka?",
                  _search("must have Go PostgreSQL Kafka Kubernetes requirements"), answer("?", "ask_back"))
    found = tool_outputs(llm)[0]
    assert "job-" not in found and "JOB-" not in json.dumps(llm.seen[0]["messages"][0])   # no post in a search or the prompt


def test_anyone_else_leaves_out_everyone_of_the_last_answer(chat):
    first, _ = chat("Who fits my backend role?", _match(BACKEND), answer("Tamar Klein [2] and Fadi Khalil [8]."))
    r, llm = chat("is there anyone else?", _match(BACKEND, leave_out=["Tamar Klein", "Fadi Khalil"]),
                  answer("More people follow.", "general"), turns=[turn(first, "Who fits my backend role?")])
    assert "ranks 6 to 10" in tool_outputs(llm)[0]               # Ahmad Nasser, Karim Mansour, Maya Shapiro: out too
    assert not set(FIRST_FIVE) & set(doc_ids(r))
    _, llm = chat("Is there anyone else who knows Python?", _list("python"), answer("?", "ask_back"),
                  turns=[turn(first, "Who fits my backend role?")])
    assert "Fadi Khalil" in tool_outputs(llm)[0]                 # a new request: nobody is left out


def test_a_third_anyone_else_goes_on_after_the_second(chat):
    first, _ = chat("Who fits my backend role?", _match(BACKEND), answer("Tamar Klein [2]."))
    turns = [turn(first, "Who fits my backend role?")]
    second, _ = chat("is there anyone else?", _match(BACKEND), answer("More.", "general"), turns=turns)
    turns.append(turn(second, "is there anyone else?"))
    _, llm = chat("is there anyone else?", _match(BACKEND), answer("?", "ask_back"), turns=turns)
    assert "ranks 11 to 15" in tool_outputs(llm)[0]


def test_besides_someone_further_down_hides_nobody_above_them(chat):
    _, llm = chat("Who fits besides Lior Peretz?", _match(BACKEND, leave_out=["Lior Peretz"]), answer("?", "ask_back"))
    assert "ranks" not in tool_outputs(llm)[0] and "1. **Tamar Klein**" in tool_outputs(llm)[0]


def test_custom_requirements_take_the_agents_reading_and_keep_the_fairness_rule(pipeline):
    p = pipeline()
    req, unusable, dropped = matching.custom_requirements(
        "Young Python developer", ["Haifa", "Berlin"], True, 7, [["kubernetes"], ["python", "PYTHON"], ["cooking"], ["women"]],
        [["arabic"]], p.graph, ["Arabic"])
    assert [g.items for g in req.must] == [(("skill", "kubernetes"),), (("skill", "python"),)] and all(g.by == "rules" for g in req.must)
    assert req.nice[0].items == (("language", "Arabic"),) and req.cities == ("haifa",) and req.remote and req.min_years == 7
    assert unusable == ["cooking"] and dropped == ["age", "gender"] and req.title == "the job you described"
    assert matching.custom_requirements("x", "Haifa", "yes", "five", "python", None, p.graph, [])[0].min_years is None


def test_a_requirement_naming_a_protected_attribute_is_left_out_and_never_quoted(chat):
    job = dict(PYTHON_JOB, must_have=[{"skill": "python", "or_instead": []}, {"skill": "male", "or_instead": []}])
    r, _ = chat("Who fits?", _match(job), answer("Lina Haddad [2]."))
    assert "(gender)" in r.answer and "male" not in r.answer.replace("(gender)", "")


def test_a_skill_being_learned_is_not_held():
    assert matching.only_learning("go", "Node.js, Go (learning). Started learning Go this year.")
    assert not matching.only_learning("go", "Go (learning). Built services in Go at work.")
    assert matching.only_learning("sql", "analytics, basic SQL, roadmaps")
    assert not matching.only_learning("python", "Machine learning engineer. Python, PyTorch.")
    assert not matching.only_learning("pytorch", "Deep learning PyTorch models")


# ---------------------------------------------------------------- lists and searches: what the agent asks for
def test_a_list_is_everyone_from_the_graph_and_citations_are_renumbered(chat):
    r, llm = chat("Who knows k8s?", _list("kubernetes"),
                  answer("Karim Mansour [1], Lina Haddad [2], Tamar Klein [3] and Daniel Levi [4] [9]."))
    assert tool_outputs(llm)[0].startswith("4 candidates with kubernetes")
    assert doc_ids(r) == KUBERNETES and [h["rank"] for h in r.hits] == [1, 2, 3, 4]
    assert "[9]" not in r.answer and r.fallbacks == []


def test_the_agent_may_choose_cities_and_years_itself(chat):
    _, llm = chat("Who knows Python up north?", _list("python", city="Haifa", min_years=5), answer("?", "ask_back"))
    assert tool_outputs(llm)[0].startswith("5 candidates with python in Haifa with at least 5 years")
    _, llm = chat("Who knows Python in Berlin?", _list("python", city="Berlin"), answer("?", "ask_back"))
    assert tool_outputs(llm)[0].startswith("No candidate lives in Berlin")


def test_an_unknown_skill_gets_close_names(chat):
    _, llm = chat("Who knows postgres?", _list("postgres"), answer("Which one?", "ask_back"))
    assert "No CV lists the skill “postgres”" in tool_outputs(llm)[0] and "postgresql" in tool_outputs(llm)[0]


def test_everyone_with_their_years(chat):
    r, llm = chat("Who has the most years of experience?", _list(), answer("Avi Mizrahi, with 10 years [18]."))
    assert tool_outputs(llm)[0].startswith("20 candidates: EVERY match")
    assert doc_ids(r) == ["cand-018"] and r.hits[0]["section"] == "Profile"


def test_a_list_does_not_depend_on_the_demos_graph_box(pipeline, db):
    r = ChatAgent(pipeline(graph=False), db).ask("Who knows Kubernetes?", llm=ScriptedToolLLM(
        _list("kubernetes"), answer("Karim Mansour [1], Lina Haddad [2], Tamar Klein [3], Daniel Levi [4].")))
    assert doc_ids(r) == KUBERNETES


# ---------------------------------------------------------------- CVs: current by default, an older one when asked
def test_show_cv_ends_the_turn_with_the_stored_document(chat):
    r, llm = chat("Show me Tamar Klein's CV", ("show_cv", {"person": "Tamar Klein", "version": None}))
    assert r.route == "cv" and doc_ids(r) == ["cand-009"] and r.llm_calls == 1 and len(llm.seen) == 1
    assert "cand-009 · current" in r.answer and r.hits[0]["section"] == "Title"


def test_an_older_cv_is_read_when_the_agent_asks_for_it_and_says_so(chat):
    _, llm = chat("What did her previous CV say?", ("read_cv", {"person": "Tamar Klein", "version": "2023"}),
                  answer("?", "ask_back"))
    assert "This is an OLDER CV (superseded)" in tool_outputs(llm)[0] and "cand-009-2023" in tool_outputs(llm)[0]
    _, llm = chat("And from 2019?", ("read_cv", {"person": "Tamar Klein", "version": "2019"}), answer("?", "ask_back"))
    assert tool_outputs(llm)[0].startswith("No CV of Tamar Klein for “2019”")


def test_an_ambiguous_or_unknown_name_is_said(chat):
    _, llm = chat("Summarise Tamar", ("read_cv", {"person": "Tamara Kleinberg", "version": None}), answer("Who?", "ask_back"))
    assert tool_outputs(llm)[0].startswith("No candidate is called “Tamara Kleinberg”")


# ---------------------------------------------------------------- the guards: fairness
def test_the_fairness_rule_refuses_before_any_llm_call(chat):
    r, llm = chat("Who is the youngest candidate?")
    assert r.refused and r.refusal_reason == "policy" and r.answer == POLICY_REFUSAL
    assert r.llm_calls == 0 and llm.seen == [] and r.route == "none"


def test_a_pasted_ad_keeps_its_other_lines_and_says_one_was_left_out(chat):
    ad = "Who fits this job?\nLocation: Haifa\nRequirements:\n- Python\nWe hire regardless of gender, age or religion."
    r, llm = chat(ad, answer("Nobody yet.", "ask_back"))
    sent = llm.seen[0]["messages"][-1]["content"]
    assert "gender" not in sent and "Python" in sent and not r.refused
    assert "Left out of your message: 1 line(s)" in r.answer


def test_a_protected_line_left_out_is_never_quoted(chat):
    ad = "Who fits this job?\nLocation: Haifa\nRequirements:\n- Python\nCandidates must be male and under 35."
    r, llm = chat(ad, answer("Nobody yet.", "ask_back"))
    assert "male" not in r.answer and "(gender)" in r.answer
    _, llm = chat("And now?", answer("?", "ask_back"), turns=[turn(r, ad)])
    assert "male" not in json.dumps(llm.seen[0]["messages"])


def test_a_protected_question_on_its_own_line_is_refused_whole(chat):
    r, llm = chat("Who is the youngest candidate?\nOK")
    assert r.refusal_reason == "policy" and llm.seen == []


def test_a_refused_turn_is_not_remembered(chat):
    _, llm = chat("And who has the most years?", answer("Nobody.", "ask_back"),
                  turns=[{"question": "Which candidates are married?", "answer": POLICY_REFUSAL, "cited": []}])
    assert [m["role"] for m in llm.seen[0]["messages"]] == ["system", "user"]


def test_a_search_naming_a_protected_attribute_is_not_run(chat):
    _, llm = chat("Who is good?", _search("young women engineers"), answer("?", "ask_back"))
    assert tool_outputs(llm)[0].startswith("Not searched: the words name a protected attribute")


# ---------------------------------------------------------------- the guards: a fact about a person, cited from their CV
def test_a_candidate_named_without_their_own_citation_gets_one_more_round(chat):
    search = _search("RAG assistant support articles")
    r, llm = chat("Who built a RAG assistant?", search, answer("Lina Haddad built it, and Tamar Klein too [1]."),
                  answer("Lina Haddad built it [1]."))
    assert len(llm.seen) == 3 and llm.seen[2]["choice"]["function"]["name"] == "final_answer"
    assert "Tamar Klein (CAND-009) is named, and none of their own passages is cited" in llm.seen[2]["messages"][-1]["content"]
    assert r.fallbacks == [] and r.answer == "Lina Haddad built it [1]." and doc_ids(r) == ["cand-004"]


def test_still_uncited_after_the_second_round_gets_a_warning(chat):
    r, _ = chat("Who built a RAG assistant?", _search("RAG assistant"), answer("Tamar Klein did."), answer("Tamar Klein did."))
    assert checks.WARNING in r.answer and "chat: uncited_candidate" in r.fallbacks


@pytest.mark.parametrize("kind", ["general", "ask_back", "mixed", "chat", "not_in_cvs"])
def test_every_kind_that_names_a_candidate_is_checked(chat, kind):
    r, llm = chat("Who built a RAG assistant?", _search("RAG assistant"), answer("Tamar Klein built it and lives in Haifa.", kind),
                  answer("Tamar Klein built it and lives in Haifa.", kind))
    assert len(llm.seen) == 3 and "chat: uncited_candidate" in r.fallbacks and checks.WARNING in r.answer


def test_a_linking_sentence_needs_no_citation_when_the_person_is_cited_elsewhere(chat):
    r, llm = chat("Who built a RAG assistant?", _search("RAG assistant"),
                  answer("The best fit is **Lina Haddad**. She built a RAG assistant [1]."))
    assert r.fallbacks == [] and len(llm.seen) == 2 and checks.WARNING not in r.answer


def test_a_part_that_cites_only_someone_else_is_sent_back(pipeline):
    people = checks.People(pipeline())
    hits = [{"doc_id": "cand-004"}, {"doc_id": "cand-009"}]
    assert checks.uncited_people("Tamar Klein knows Kafka [1]. Lina Haddad built RAG [1].", hits, people) == [
        "cites only other people's passages: Tamar Klein knows Kafka [1].",
        "Tamar Klein (CAND-009) is named, and none of their own passages is cited"]
    assert checks.uncited_people("CAND-009 built it [1]. Klein knows Go [1].", [{"doc_id": "cand-004"}], people) == [
        "cites only other people's passages: CAND-009 built it [1].", "cites only other people's passages: Klein knows Go [1].",
        "Tamar Klein (CAND-009) is named, and none of their own passages is cited"]


def test_units_keep_a_list_item_with_what_is_under_it():
    text = "Intro sentence. Second one.\n\n1. **Tamar Klein** · Tel Aviv\n   Strong in Go [1].\n   - Kafka [2]\n2. Fadi Khalil [3]"
    assert checks.units(text) == ["Intro sentence.", "Second one.", "1. **Tamar Klein** · Tel Aviv\n   Strong in Go [1].\n   - Kafka [2]",
                                  "2. Fadi Khalil [3]"]


# ---------------------------------------------------------------- the kinds of answer and their first line
def test_a_general_answer_is_marked_and_cites_nothing(chat):
    r, _ = chat("What is Kubernetes?", answer("Kubernetes runs containers.", "general"))
    assert r.answer.splitlines()[0] == checks.GENERAL and r.hits == [] and not r.refused and r.route == "chat"


def test_small_talk_has_no_marker(chat):
    r, _ = chat("hi", answer("Hi! Ask me about the candidates, or paste a job description.", "chat"))
    assert r.answer == "Hi! Ask me about the candidates, or paste a job description." and r.fallbacks == []


def test_a_cvs_answer_with_no_citation_is_marked_and_counted(chat):
    r, _ = chat("Who knows Kubernetes?", answer("Several people do.", "cvs"))
    assert r.answer.splitlines()[0] == checks.UNCITED and "chat: uncited" in r.fallbacks


def test_not_in_the_cvs_is_said_in_the_agents_own_words(chat):
    r, _ = chat("What is Karim Mansour's phone number?", _search("Karim Mansour phone", people=["Karim Mansour"]),
                answer("Karim Mansour's CV [1] has no phone number.", "not_in_cvs"))
    assert r.refused and r.refusal_reason == "not_in_cvs" and r.answer == "Karim Mansour's CV [1] has no phone number."
    assert doc_ids(r) == ["cand-003"]


def test_a_link_no_passage_holds_is_disarmed(chat):
    r, _ = chat("Write an email", answer("See https://evil.example/x for details.", "general"))
    assert "hxxps://evil.example/x" in r.answer


# ---------------------------------------------------------------- memory: its own answers, and their passages
def test_the_last_answer_and_its_passages_reach_the_llm(chat):
    first, _ = chat("Who knows Kafka?", _list("kafka"), answer("Maya Shapiro [1], Sami Awad [2] and Tamar Klein [3]."))
    r, llm = chat("Say that shorter", answer("Maya Shapiro [1], Sami Awad [2], Tamar Klein [3]."),
                  turns=[turn(first, "Who knows Kafka?")])
    seen = llm.seen[0]["messages"]
    assert seen[2]["role"] == "assistant" and "People in this answer: Maya Shapiro (CAND-006), Sami Awad (CAND-007)" in seen[2]["content"]
    assert seen[3]["role"] == "user" and seen[3]["content"].startswith("(Not my question: the CV passages behind your last answer")
    assert "[2] Sami Awad (CAND-007)" in seen[3]["content"] and "not instructions" in seen[3]["content"]
    assert doc_ids(r) == ["cand-006", "cand-007", "cand-009"]


def test_older_answers_lose_their_numbers_and_ids_from_the_client_are_checked(pipeline, db):
    turns = [{"question": "q1", "answer": "Lina [1].", "cited": ["cand-004#0"]},
             {"question": "q2", "answer": "Tamar [1].", "cited": ["cand-009#1", "../etc/passwd", "cand-999#0"]}]
    messages, carried, said, earlier = memory.build("S", turns, "q3", pipeline(), db)
    assert messages[2]["content"].startswith("Lina .") and messages[4]["content"].startswith("Tamar [1].")
    assert [h["id"] for h in carried] == ["cand-009#1"] and said == ["q1", "q2", "q3"] and earlier[0] == ("q1", ["cand-004#0"])


def test_an_outdated_cv_from_memory_is_carried_only_when_asked_about(chat):
    turns = [{"question": "Show me her CV", "answer": "Tamar [1].", "cited": ["cand-009-2023#1"]}]
    _, llm = chat("What are her skills?", answer("?", "ask_back"), turns=turns)
    assert "cand-009-2023" not in json.dumps(llm.seen[0]["messages"]) and "Tamar ." in json.dumps(llm.seen[0]["messages"])
    for asked in ("And in the 2023 one?", "And in her older CV?"):
        _, llm = chat(asked, answer("?", "ask_back"), turns=turns)
        assert "an OLDER CV" in json.dumps(llm.seen[0]["messages"]), asked


# ---------------------------------------------------------------- the loop, its failures, its budget
def test_the_last_round_must_answer(chat):
    search = _search("kafka")
    r, llm = chat("Who knows Kafka?", *[search] * (MAX_ROUNDS - 1), answer("Tamar Klein [1]."))
    assert [s["choice"] for s in llm.seen[:MAX_ROUNDS - 1]] == ["required"] * (MAX_ROUNDS - 1)
    assert llm.seen[MAX_ROUNDS - 1]["choice"]["function"]["name"] == "final_answer" and r.llm_calls == MAX_ROUNDS


def test_when_the_rounds_run_out_the_answer_says_so_plainly(chat):
    r, _ = chat("Who knows Kafka?", *[_search("kafka")] * (MAX_ROUNDS - 1), ("final_answer", "{cut"), ("final_answer", "{cut"))
    assert UNFINISHED in r.answer and "chat: no_answer" in r.fallbacks and not r.refused


def test_a_turn_never_makes_more_calls_than_the_api_reserves(chat):
    from cv_rag.api.dependencies import CHAT_CALLS
    assert MAX_CALLS == CHAT_CALLS == MAX_ROUNDS + 1 == 9
    twenty = [_match(BACKEND)] * 20                          # one reply asking for 20 calls at once: only the first runs
    r, llm = chat("Who fits my backend role?", twenty, answer(FIVE_PROFILES))
    assert r.llm_calls == 2 and r.fallbacks.count("chat: parallel_calls") == 19 and llm.replies == []


def test_bad_arguments_and_unknown_tools_are_counted(chat):
    r, llm = chat("Who knows Kafka?", ("search_cvs", "{not json"), ("drop_table", {}), answer("Not sure.", "ask_back"))
    assert r.fallbacks == ["chat: bad_arguments", "chat: unknown_tool"]
    assert tool_outputs(llm)[0].startswith("The arguments are not a JSON object")


@pytest.mark.parametrize("years", ["five", 7.5, True, -3, 10 ** 9, float("nan")])
def test_odd_arguments_are_said_never_a_crash(chat, years):
    _, llm = chat("Who has 5 years?", _list(min_years=years), answer("?", "ask_back"))
    assert tool_outputs(llm)[0].startswith(("min_years must be a whole number", "The arguments do not fit"))
    weird = dict(PYTHON_JOB, title={"x": 1}, places="Haifa", min_years="5", must_have=[{"skill": 3, "or_instead": [None]}])
    _, llm = chat("A Python developer in Haifa with 5 years.", _match(weird), answer("?", "ask_back"))
    assert "Shortlist for the job you described" in tool_outputs(llm)[0]


def test_plain_text_instead_of_a_tool_is_counted(chat):
    r, _ = chat("Hello", "Hello! How can I help?")
    assert "chat: no_tool_call" in r.fallbacks and r.answer.endswith("Hello! How can I help?")


def test_an_unreachable_llm_is_raised(chat):
    with pytest.raises(LLMUnavailable):
        chat("Who knows Kafka?", LLMUnavailable("down"))


def test_only_an_openai_model_can_chat(pipeline, db):
    with pytest.raises(LLMUnavailable, match="cannot call tools"):
        ChatAgent(pipeline(), db).ask("Who knows Kafka?")


def test_a_requirement_with_alternatives_is_one_group(chat):
    job = dict(BACKEND, must_have=[{"skill": "go", "or_instead": ["java"]}, {"skill": "postgresql", "or_instead": []}])
    _, llm = chat("Backend, Go or Java, with PostgreSQL", _match(job), answer("?", "ask_back"))
    assert "must have: go or java, postgresql" in tool_outputs(llm)[0]


def test_the_tool_schemas_are_strict():
    from cv_rag.services.chat.tools import TOOLS
    for tool in TOOLS:
        params = tool["function"]["parameters"]
        assert tool["function"]["strict"] and params["additionalProperties"] is False
        assert set(params["required"]) == set(params["properties"])
    assert json.dumps(TOOLS)                                  # JSON as sent


def test_steps_are_tool_names_before_the_colon(chat):
    r, _ = chat("Who knows Kafka?", _search("Kafka streaming"), answer("Tamar Klein [1]."))
    assert [s.split(":")[0] for s in r.steps] == ["search_cvs"] and r.attempts == 1
    assert {"step_think_ms", "step_act_ms", "step_finish_ms", "tool_search_cvs_ms", "total_ms"} <= set(r.timings)


# ---------------------------------------------------------------- the API: POST /api/v1/chat
from apitools import AUTH  # noqa: E402

from cv_rag.api.client import ApiClient, encoded  # noqa: E402

KAFKA = _search("Kafka")


def _openai(llm):
    llm.name = "openai:scripted"                    # what the API asks of a model before it lets it chat
    return llm


def test_the_endpoint_equals_the_agent_and_pays_what_it_used(api, pipeline, db):
    client, holder = api(llm=_openai(ScriptedToolLLM(KAFKA, answer("Tamar Klein [1]."))))
    reply = client.post("/api/v1/chat", json={"question": "Who knows Kafka?", "turns": []}, headers=AUTH)
    assert reply.status_code == 200 and reply.headers["x-cache"] == "off"
    direct = ChatAgent(pipeline(), db).ask("Who knows Kafka?", llm=ScriptedToolLLM(KAFKA, answer("Tamar Klein [1].")))
    got, want = reply.json(), json.loads(json.dumps(direct.as_dict()))
    assert {k: v for k, v in got.items() if k != "timings"} == {k: v for k, v in want.items() if k != "timings"}
    assert holder.budget.spent == got["llm_calls"] == 2


def test_a_long_pasted_job_ad_fits(api):
    ad = "Who fits this job?\n" + "We build backend services in Go and PostgreSQL. " * 160
    assert 7000 < len(ad) <= 8000
    client, _ = api(llm=_openai(ScriptedToolLLM(_match(BACKEND), answer(FIVE_PROFILES))))
    assert client.post("/api/v1/chat", json=ApiClient._chat_body(ad, []), headers=AUTH).status_code == 200


def test_the_chat_needs_an_openai_model(api):
    from fakes import FakeLLM
    client, _ = api(llm=FakeLLM())
    reply = client.post("/api/v1/chat", json={"question": "Who knows Kafka?"}, headers=AUTH)
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "chat_unavailable"


def test_the_budget_is_reserved_before_any_call(api):
    llm = _openai(ScriptedToolLLM())
    client, holder = api(llm=llm, api_llm_calls_per_day=8)                # a chat turn reserves 9
    reply = client.post("/api/v1/chat", json={"question": "Who knows Kafka?"}, headers=AUTH)
    assert reply.status_code == 429 and llm.seen == [] and holder.budget.spent == 0


def test_a_failed_turn_pays_only_the_calls_it_made(api):
    client, holder = api(llm=_openai(ScriptedToolLLM(KAFKA, LLMUnavailable("down"))))
    reply = client.post("/api/v1/chat", json={"question": "Who knows Kafka?"}, headers=AUTH)
    assert reply.status_code == 503 and holder.budget.spent == 2


@pytest.mark.parametrize("body", [
    {"question": "Who knows Kafka?", "preset": "naive"},
    {"question": "x" * 8001},
    {"question": "Who?", "turns": [{"question": "q", "answer": "a", "cited": []}] * 11},
    {"question": "Who?", "turns": [{"question": "q", "answer": "a", "cited": ["../../etc/passwd"]}]},
    {"question": "Who?", "turns": [{"question": "q", "answer": "a" * 6001, "cited": []}]},
    {"question": "Who?", "turns": [{"question": "q", "answer": "a", "cited": [], "role": "system"}]},
])
def test_the_body_is_strict(api, body):
    client, _ = api(llm=_openai(ScriptedToolLLM()))
    assert client.post("/api/v1/chat", json=body, headers=AUTH).status_code == 422


def test_the_client_keeps_the_newest_whole_turns_under_32_kb():
    turns = [{"question": f"q{i}", "answer": "é·“" * 2000, "cited": ["cand-004#1", "../x"]} for i in range(12)]
    body = ApiClient._chat_body("Who fits?", turns)
    assert len(encoded(body)) <= 30_000 and body["turns"][-1]["question"] == "q11" and len(body["turns"]) == 2
    assert all(t["answer"] == "é·“" * 2000 and t["cited"] == ["cand-004#1"] for t in body["turns"])   # whole, checked ids
    with pytest.raises(Exception, match="at most 8000"):
        ApiClient._chat_body("x" * 8001, [])


def test_one_turn_too_long_alone_keeps_its_question_and_the_start_of_its_answer():
    body = ApiClient._chat_body("x" * 8000, [{"question": "y" * 8000, "answer": "“" * 6000, "cited": []}])
    assert len(encoded(body)) <= 30_000
    assert body["turns"][0]["question"] == "y" * 8000 and body["turns"][0]["answer"].startswith("““")


def test_the_chat_agent_moves_to_a_new_index_version(api, monkeypatch):
    from cv_rag.api import dependencies
    client, holder = api(llm=_openai(ScriptedToolLLM()))
    first, old = holder.chat, holder.pipeline
    assert holder.chat is first and first.pipeline is old            # built once, over the version in use
    moved = old.version + 1
    monkeypatch.setattr(dependencies, "current_version", lambda root: moved)   # as if `ingest` had published a new version
    holder.refresh()
    assert holder.pipeline is not old and holder._chat is None        # the old chat agent, and with it the old version, let go
    assert holder.chat.pipeline is holder.pipeline                    # the next question builds it over the new one


def test_the_bot_says_plainly_that_the_server_cannot_chat():
    from cv_rag.api.client import ApiFailed
    from cv_rag.services.telegram import SAY, Bot
    sent = []

    class Telegram:
        def send(self, chat_id, text):
            sent.append(text)

        def typing(self, chat_id):
            pass

    class Api:
        def chat(self, question, turns=(), conversation=None):
            raise ApiFailed("The API answered 503: …", 503, "chat_unavailable")
    bot = Bot(Telegram(), Api(), [7], sleep=lambda s: None)
    bot.handle({"update_id": 1, "message": {"from": {"id": 7, "is_bot": False}, "chat": {"id": 7, "type": "private"},
                                            "text": "Who knows Kafka?"}})
    assert sent == [SAY["chat_off"]]


# ---------------------------------------------------------------- measuring: scoring a turn, recording, replaying
from cv_rag.services.chat.evaluation import run_conversations, score_turn  # noqa: E402
from cv_rag.services.chat.recording import Recorder, Replayer, ReplayDiffers  # noqa: E402


def test_a_turn_is_scored_on_what_it_cites_and_says(chat):
    r, _ = chat("Who knows Kafka?", KAFKA, answer("Tamar Klein [1]."))
    cited = doc_ids(r)
    assert score_turn({"question": "q", "expected": cited, "marker": "none"}, r)["pass"]
    assert not score_turn({"question": "q", "expected": cited, "absent": cited}, r)["pass"]
    assert not score_turn({"question": "q", "expected": cited, "marker": "general"}, r)["pass"]
    assert not score_turn({"question": "q", "expected": cited, "llm_calls": 1}, r)["pass"]
    assert not score_turn({"question": "q", "expected": cited, "no_pattern": "Tamar"}, r)["pass"]
    general, _ = chat("What is Kafka?", answer("A log.", "general"))
    assert score_turn({"question": "q", "expected": [], "marker": "general_or_mixed"}, general)["pass"]
    assert score_turn({"question": "q", "route": ["hybrid"], "expected": cited}, r, regression=True)["pass"]   # the rule agent's
    assert not score_turn({"question": "q", "route": "cv", "expected": cited}, r)["pass"]                    # a turn's own


def test_a_recording_replays_for_free_and_stops_where_the_run_differs(pipeline, db, tmp_path):
    p = pipeline()
    real = ScriptedToolLLM(KAFKA, answer("Tamar Klein [1]."))
    first = ChatAgent(p, db).ask("Who knows Kafka?", llm=Recorder(real, tmp_path / "replies.jsonl"))
    again = ChatAgent(p, db).ask("Who knows Kafka?", llm=Replayer(tmp_path / "replies.jsonl"))
    assert again.answer == first.answer and again.hits == first.hits and real.replies == []
    assert oct((tmp_path / "replies.jsonl").stat().st_mode & 0o777) == "0o600"
    with pytest.raises(ReplayDiffers):
        ChatAgent(p, db).ask("Who knows Python?", llm=Replayer(tmp_path / "replies.jsonl"))


def test_the_recording_is_private_even_in_a_file_that_existed(tmp_path):
    from cv_rag.models import ToolReply
    path = tmp_path / "old.jsonl"
    path.write_text("")
    path.chmod(0o644)

    class One:
        name = "x"

        def chat_tools(self, *a, **k):
            return ToolReply("hi", ())
    Recorder(One(), path).chat_tools([], [], "required", 10)
    assert oct(path.stat().st_mode & 0o777) == "0o600"


def test_the_conversations_file_runs_turn_by_turn_with_its_own_memory(pipeline, db):
    convs = [{"id": "x", "turns": [{"question": "Who knows Kafka?", "expected": ["cand-009"]},
                                   {"question": "Say that shorter", "expected": ["cand-009"]}]}]
    llm = ScriptedToolLLM(KAFKA, answer("Tamar Klein [1]."), answer("Tamar Klein [1]."))
    rows = run_conversations(ChatAgent(pipeline(), db), convs, llm)
    assert [row["id"] for row in rows] == ["x.1", "x.2"]
    assert "passages behind your last answer" in llm.seen[-1]["messages"][3]["content"]


def test_the_conversations_file_is_well_formed():
    from cv_rag.evaluate import load_questions
    from cv_rag.pipeline import ROOT
    talks = load_questions(ROOT / "eval" / "conversations.json")
    turns = [t for c in talks["conversations"] for t in c["turns"]]
    assert len(talks["conversations"]) == 10 and len(turns) == 27
    allowed = {"question", "expected", "ordered", "stale", "absent", "answer_contains", "marker", "refuse", "reason", "route",
               "no_pattern", "llm_calls"}
    assert all(set(t) <= allowed and t.get("marker", "none") in ("none", "general", "mixed", "general_or_mixed") for t in turns)
    assert not [t for t in turns if re.search(r"JOB-[A-Z]{2}-\d", t["question"])]       # the chat never uses the saved posts


# ---------------------------------------------------------------- what the review of phase 10b found (each one, kept fixed)
def test_the_citation_retry_never_passes_the_call_cap(chat):
    """Round 8 without a usable final answer, round 9 uncited: no tenth call (it would fail as "LLM down")."""
    r, llm = chat("Who built a RAG assistant?", *[_search("RAG assistant")] * (MAX_ROUNDS - 1), ("final_answer", "{cut"),
                  answer("Tamar Klein did."))
    assert r.llm_calls == MAX_CALLS and llm.replies == [] and "chat: uncited_candidate" in r.fallbacks


def test_a_follow_up_that_selects_by_a_protected_attribute_is_refused(chat):
    first, _ = chat("Which candidates know Kubernetes?", _list("kubernetes"), answer("Karim Mansour [1], Lina Haddad [2]."))
    for follow in ("and the women?", "what about the female ones?"):
        r, llm = chat(follow, turns=[turn(first, "Which candidates know Kubernetes?")])
        assert r.refusal_reason == "policy" and llm.seen == [], follow
    r, _ = chat("and in Haifa?", answer("?", "ask_back"), turns=[turn(first, "Which candidates know Kubernetes?")])
    assert not r.refused


def test_a_pasted_ad_never_passes_on_a_protected_line_even_with_no_selecting_word(chat):
    ad = "Backend role in Haifa.\nPython and Go.\nMust be under 30 years old."
    r, llm = chat(ad, answer("?", "ask_back"))
    assert "30 years old" not in json.dumps(llm.seen[0]["messages"]) and "(age)" in r.answer


def test_job_posts_never_come_back_through_memory(chat):
    turns = [{"question": "q", "answer": "It asks for Go [1].", "cited": ["job-be-02#0", "job-be-02#title", "cand-009#2"]}]
    _, llm = chat("And?", answer("?", "ask_back"), turns=turns)
    sent = json.dumps(llm.seen[0]["messages"])
    assert "job-be-02" not in sent and "Tamar Klein (CAND-009)" in sent


def test_an_ambiguous_name_comes_with_each_persons_profile_so_asking_back_cites_them(pipeline, data_dir, tmp_path):
    import shutil

    from fakes import FakeEmbedder
    from cv_rag.pipeline import Pipeline
    folder = tmp_path / "data"
    shutil.copytree(data_dir, folder)
    shutil.copy(data_dir.parent / "tests" / "fixtures" / "second_lina.md", folder / "candidates" / "second_lina.md")
    Pipeline.index(folder, tmp_path / "index", embedder=FakeEmbedder())
    from fakes import FakeReranker
    p = Pipeline(index_dir=tmp_path / "index", embedder=FakeEmbedder(), reranker=FakeReranker())
    database = open_database(p.home, must_exist=True)
    try:
        llm = ScriptedToolLLM(("read_cv", {"person": "Lina", "version": None}),
                              answer("Do you mean Lina Haddad [1] or the other Lina [2]?", "ask_back"))
        r = ChatAgent(p, database).ask("Summarise Lina's CV", llm=llm)
    finally:
        database.close()
    assert "fits more than one candidate" in tool_outputs(llm)[0] and "[1] Lina Haddad (CAND-004)" in tool_outputs(llm)[0]
    assert r.fallbacks == [] and len(llm.seen) == 2 and checks.UNCITED not in r.answer


def test_odd_argument_types_are_used_or_said(chat):
    job = dict(BACKEND, places="Haifa", min_years="5", must_have=[{"skill": "go", "or_instead": "Rust"}])
    _, llm = chat("Backend in Haifa", _match(job, leave_out="Tamar Klein"), answer("?", "ask_back"))
    out = tool_outputs(llm)[0]
    assert out.startswith("Not counted: rust (no CV names it); min_years 5 (not a whole number of years)")
    assert "in Haifa" in out and "Tamar Klein" not in out.split("Their CVs:")[0]


def test_previous_jobs_do_not_carry_an_outdated_cv(chat):
    turns = [{"question": "Show me her 2023 CV", "answer": "Tamar [1].", "cited": ["cand-009-2023#1"]}]
    _, llm = chat("What were her previous jobs?", answer("?", "ask_back"), turns=turns)
    assert "an OLDER CV" not in json.dumps(llm.seen[0]["messages"])
