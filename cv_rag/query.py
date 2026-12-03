"""What do we actually search for? Two fixes to the raw question.

1. Follow-ups. "And where did he study?" contains nothing to search for. The LLM rewrites it into a
   stand-alone question using the previous one. A small model gets this wrong sometimes, so the
   rewrite is CHECKED (long enough, no pronoun left, keeps the topic words) and a rule-based rewrite
   is the fallback. Always show the user what was actually searched.

2. Filters hidden in the question. "Who in Haifa has at least 5 years?" is not a similarity
   question: "Haifa" and "5" are metadata. They are pulled out and applied as filters inside the
   search. The list of cities comes from the data's own metadata, not from a hardcoded list.
"""
from __future__ import annotations

import re

from .index import tokenize
from .models import LLMUnavailable

REFERRING = re.compile(r"\b(he|she|they|him|her|his|hers|their|theirs|them|it|its|this one|that one|the above|"
                       r"the same|which one|the other|the previous|those)\b", re.I)
STARTERS = ("and ", "what about", "how about", "also ")
QUESTION_WORDS = {"who", "what", "which", "where", "when", "how", "did", "does", "do", "is", "are", "was", "were",
                  "candidate", "candidates", "anyone", "someone", "person", "people", "many", "much"}

REWRITE_SYSTEM = ("Rewrite the follow-up question so it can be understood on its own. Replace he, she, they, "
                  "it and 'the above' with what they refer to, using the earlier question. "
                  "Reply with the rewritten question only.")


# Words that point back at the PEOPLE of the previous answer ("it" is left out: it usually means a tool or a project).
# Singular → the one person the last answer was about (its top-ranked CV). Plural → everyone it showed.
REFERS_ONE = re.compile(r"\b(he|she|him|her|his|hers|the other|which one|the same person|the same candidate)\b", re.I)
REFERS_MANY = re.compile(r"\b(they|them|their|theirs|these|those|the above|above|the previous|the ones?|either|both|"
                         r"among them|of them|the same)\b", re.I)
# Words that point AWAY from the people of the previous answer. They mean everyone except those people, so memory
# leaves them out (Filters.exclude) instead of narrowing to them. Two kinds:
#   explicit  "besides them", "other than those", "not him": always away, whatever else the question asks;
#   general   "is there anyone else?", "who else?", "any other candidates?", "the others", "a different person":
#             away only when the question asks nothing new (continues_away): "Is there anyone else who knows Kafka?"
#             after a list of Python people is a new question, not "more of the same".
# Only phrases that ask for other PEOPLE, as the subject of the question: "mentoring other engineers", "compare to
# other candidates", "anything else?" and "what else does she know?" are not.
AWAY_EXPLICIT = re.compile(r"\b(?:besides|apart\s+from|other\s+than|except(?:\s+for)?|excluding|not)\s+"
                           r"(?:them|those|these|him|her|that\s+person|the\s+above|the\s+previous\s+ones?)\b", re.I)
AWAY_GENERAL = re.compile(r"\b(?:(?:any|some|every)(?:one|body)\s+else|no[\s-]?(?:one|body)\s+else|whom?\s+else|the\s+others"
                          r"|(?:any|which|what|some|more|about|the|are\s+there|is\s+there|there\s+are)\s+(?:\w+\s+)?"
                          r"(?:other|different|more)\s+(?:candidates?|people|persons?|ones?|engineers?|developers?|analysts?"
                          r"|options?|choices?)"
                          r"|a\s+different\s+(?:one|someone|person|candidate))\b", re.I)
# Words that only ask for "someone else": what remains of a question without them is what it asks about.
AWAY_FILLER = {"else", "other", "others", "another", "different", "more", "anyone", "anybody", "someone", "somebody",
               "everyone", "nobody", "noone", "one", "ones", "person", "persons", "people", "candidate", "candidates",
               "engineer", "engineers", "developer", "developers", "analyst", "analysts", "option", "options", "choice",
               "choices", "here", "any", "some", "besides", "apart", "except", "excluding", "than", "not", "like",
               "similar", "also", "too", "know", "knows", "fit", "fits", "fitting", "good", "best", "suggest", "give",
               "show", "list", "please", "could", "would", "about", "them", "those", "these", "him", "her", "that", "there",
               "still", "maybe", "else's", "alternatives", "alternative", "instead", "previous", "above", "ones"}


def refers_away(question: str) -> bool:
    """Whether the question asks for people other than the ones of the previous answer ("anyone else?", "besides
    them"). Whether it really continues the earlier question is continues_away()."""
    return bool(AWAY_EXPLICIT.search(question) or AWAY_GENERAL.search(question))


def own_topic(question: str) -> list[str]:
    """What a question asks about beyond "someone else": "is there anyone else?" → [], "anyone else who knows Kafka?" → [kafka]."""
    return [w for w in topic_words(question) if w not in AWAY_FILLER]


def continues_away(question: str, earlier: str | None) -> bool:
    """Whether the question asks for more people for the SAME request as the earlier question: an explicit "besides
    them", or a general "anyone else" that adds no topic of its own (or only words of the earlier question)."""
    if AWAY_EXPLICIT.search(question):
        return True
    if not AWAY_GENERAL.search(question):
        return False
    own = set(own_topic(question))
    return not own or (earlier is not None and own <= set(topic_words(earlier)))


def is_follow_up(question: str) -> bool:
    """The rule for when a question continues the earlier one. With an LLM, the agent's guardrail may also propose that
    a question the rule misses is a follow-up; the rule is what decides when there is no LLM."""
    q = question.strip().lower()
    return bool(REFERRING.search(q)) or q.startswith(STARTERS) or len(q.split()) <= 3 or \
        (bool(AWAY_GENERAL.search(q)) and not own_topic(q))


def acceptable_rewrite(earlier: str, text: str) -> bool:
    """Whether an LLM's stand-alone version of a follow-up may be searched: four words or more, no pronoun left that
    still needs the earlier question, and at least half of the earlier question's topic words kept. One rule, for the
    pipeline's rewrite and for the agent's guardrail alike."""
    topic = set(topic_words(earlier))
    kept = len(topic & set(tokenize(text))) / len(topic) if topic else 1.0
    return len(text.split()) >= 4 and not REFERRING.search(text) and kept >= 0.5


def refers_back(question: str) -> str | None:
    """'one' when the question is about the person of the previous answer, 'many' when about the set it showed, else None.
    A question that points AWAY ("the other candidates", "besides them") is not about them: None."""
    if refers_away(question):
        return None
    if REFERS_MANY.search(question):
        return "many"
    if REFERS_ONE.search(question):
        return "one"
    return None


def last_stand_alone(history: list[str]) -> str | None:
    """The most recent earlier question that is not itself a follow-up: what a chain of follow-ups is about."""
    return next((past for past in reversed(history) if not is_follow_up(past)), None)


def topic_words(question: str) -> list[str]:
    return [t for t in tokenize(question) if t not in QUESTION_WORDS and len(t) > 2]


def rule_rewrite(history: list[str], question: str) -> str:
    """No model needed: append the topic words of the last stand-alone question."""
    past = last_stand_alone(history)
    words = topic_words(past) if past else []
    return f"{question.rstrip('?')} ({' '.join(words)})" if words else question


def rewrite(history: list[str], question: str, llm=None) -> tuple[str, str]:
    """Return (query to search, how it was produced)."""
    if not history or not is_follow_up(question):
        return question, "unchanged"
    fallback = rule_rewrite(history, question)
    if llm is None or getattr(llm, "name", "") == "none":
        return fallback, "rules"
    try:
        out = llm.chat(REWRITE_SYSTEM, f"Earlier question: {history[-1]}\nFollow-up: {question}\nStand-alone question:", 60)
    except LLMUnavailable:                  # a dead endpoint must not stop the search: the rules still work, and `how` says so
        return fallback, "rules (LLM unavailable)"
    out = (out or "").strip().strip('"').splitlines()[0].strip() if out and out.strip() else ""
    if acceptable_rewrite(history[-1], out):
        return out, "llm"
    return fallback, "rules (LLM rewrite rejected)"


# ---------------------------------------------------------------- filters hidden in the question
YEARS = [(re.compile(r"\b(?:more than|over)\s+(\d+)\s+years?", re.I), 1),                # "more than 5" -> >= 6
         (re.compile(r"\b(?:at least|minimum(?: of)?|min\.?)\s+(\d+)\s+years?", re.I), 0),
         (re.compile(r"\b(\d+)\s*\+\s*years?", re.I), 0),
         (re.compile(r"\b(\d+)\s+(?:or more\s+)?years?\s+(?:of\s+)?(?:experience|or more)", re.I), 0)]


def extract_filters(question: str, cities: list[str]) -> dict:
    """{'city': 'Haifa', 'min_years': 5} for what the question states. Empty when it states nothing."""
    out: dict = {}
    q = question.lower()
    for city in sorted(cities, key=len, reverse=True):
        c = re.escape(city.lower())
        if re.search(rf"\b(?:based in|living in|lives? in|located in|from|in|near)\s+{c}\b", q) \
                and not re.search(rf"\b(?:university|college|institute)\s+of\s+{c}\b", q):
            out["city"] = city
            break
    for pattern, add in YEARS:
        m = pattern.search(question)
        if m:
            out["min_years"] = int(m.group(1)) + add
            break
    return out
