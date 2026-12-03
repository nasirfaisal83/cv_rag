"""What a request may contain, and what an answer looks like.

A request model refuses every field it does not know (422). So a body cannot carry a preset or a feature flag:
a caller cannot switch off the version filter, the fairness rule or the refusal gate through the API.
The sizes are limits on work, not on meaning: a question of 1000 characters is already a page.

`Answer` has exactly the fields of pipeline.Result, so `Result(**reply.json())` gives the same object back.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import Path, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
DocId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{1,64}$")]

# In a path: "CAND-009", "cand-009", "JOB-ML-01". No dot, no slash: an id is never a file name.
CandidateId = Annotated[str, Path(pattern=r"^[A-Za-z]+-[A-Za-z0-9-]{1,20}$", description="A candidate id, such as CAND-009.")]
JobId = Annotated[str, Path(pattern=r"^[A-Za-z]+-[A-Za-z0-9-]{1,20}$", description="A job id, such as JOB-ML-01.")]
Version = Annotated[str | None, Query(pattern=r"^(\d{4}|[A-Za-z0-9-]{1,64})$",
                                      description="An older CV: the year it was updated, or its doc id.")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRequest(Strict):
    question: Text
    history: list[Text] = Field(default_factory=list, max_length=10, description="The earlier questions, oldest first.")
    previous: list[DocId] = Field(default_factory=list, max_length=20,
                                  description="The doc ids behind the last answer, in rank order: what 'he' or 'them' means.")


class AskRequest(SearchRequest):
    generate: bool = Field(True, description="False: retrieval only, no LLM call.")


LongText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]   # a pasted job ad
ChunkId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}#(?:\d{1,4}|title)$")]
ConversationId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]    # an id, never a word: it is written into traces


class ChatTurn(Strict):
    question: LongText
    answer: Annotated[str, StringConstraints(max_length=6000)] = Field("", description="The answer shown for it.")
    cited: list[ChunkId] = Field(default_factory=list, max_length=40,
                                 description="The ids of the passages behind that answer, in the order it numbers them.")


class ChatRequest(Strict):
    question: LongText
    turns: list[ChatTurn] = Field(default_factory=list, max_length=10, description="The earlier turns, oldest first.")
    conversation: ConversationId | None = Field(None, description="An id the caller makes up for this conversation (32 hex "
                                                "characters). It changes no answer: a trace groups the turns by it.")


class Hit(BaseModel):
    model_config = ConfigDict(extra="allow")            # a hit also carries its chunk id and its indexed text

    doc_id: str
    source: str
    section: str
    text: str
    meta: dict
    rank: int
    score: float | None = None
    via: str = ""


class Answer(BaseModel):
    question: str
    query: str
    how: str
    route: str
    filters: str
    hits: list[Hit]
    refused: bool
    relevance: float | None
    prompt: str
    answer: str | None
    timings: dict[str, float]
    scope: list[str]
    refusal_reason: str | None
    steps: list[str]
    attempts: int
    llm_calls: int
    fallbacks: list[str]
