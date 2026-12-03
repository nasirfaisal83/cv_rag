"""One question, start to finish. Every feature is a flag, so each can be measured on its own.

  ask(question, history, previous) = prepare (steps 1-2) → search (3-6) → answer (7)
    1. rewrite      follow-up → stand-alone query               (query.rewrite)
       memory       "the above / them / he" → search only the CVs retrieved for the previous answer;
                    "anyone else / other candidates" → search everyone but them
    2. filters      current version + city / years              (filters.Filters, query.extract_filters)
    3. route        "which candidates …" → graph, else search   (graph)
    4. search       hybrid (vector + BM25, RRF) or vector only  (retrieval)
    5. rerank       cross-encoder reorders the pool, keeps K
    6. refuse?      best cross-encoder score below the threshold → "I don't know"
    7. answer       grounded prompt: only the numbered passages, cite [n]
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import time
import weakref
from dataclasses import asdict, dataclass, field, replace

from . import models, timeline
from .chunking import chunk_documents
from .documents import load_folder
from .filters import Filters
from .graph import build_graph, candidates_with, entities_in, is_list_question
from .index import BM25, VectorStore, hold, let_go, load_chunks, prune_on_exit, take_current, unlock_index
from .policy import check_question, sanitize_answer
from .query import continues_away, extract_filters, is_follow_up, last_stand_alone, refers_back, rewrite
from .retrieval import Retriever

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The project folder's data/ and index/, unless CV_RAG_DATA_DIR / CV_RAG_INDEX_DIR say otherwise (the container: /data, /index).
DATA_DIR = pathlib.Path(os.getenv("CV_RAG_DATA_DIR") or ROOT / "data").expanduser()
INDEX_DIR = pathlib.Path(os.getenv("CV_RAG_INDEX_DIR") or ROOT / "index").expanduser()
REFUSAL = "I don't know based on the CVs."
SYSTEM_PROMPT = ("You are a recruiting assistant. Answer ONLY from the numbered CV passages. Cite every fact "
                 f"like [1]. If the passages do not contain the answer, reply exactly: \"{REFUSAL}\" "
                 "Be brief.")
NAIVE_CHUNK, NAIVE_OVERLAP = 800, 100


@dataclass
class Config:
    name: str = "full"
    chunking: str = "sections"   # "naive" = fixed 800 chars / 100 overlap, no prefix · "sections" = CV sections + name prefix
    hybrid: bool = True          # BM25 + vector merged by RRF (else vector only)
    rerank: bool = True          # cross-encoder over a pool of `pool`, keep `k`
    filters: bool = True         # current version only, and city / years read from the question
    graph: bool = True           # "which candidates …" answered from the graph (all matches)
    refuse: bool = True          # refuse when the best cross-encoder score < refuse_below
    rewrite: bool = True         # follow-ups: rewrite with history, and scope "the above / them / he" to the previous results
    k: int = 3
    pool: int = 20
    # Not a rung of the ladder: the engine that finds the candidate passages. Every rung has the same value, and
    # `compare --backend opensearch` runs the whole ladder on the other one. local = Chroma + the keyword index in memory.
    backend: str = field(default_factory=lambda: (os.getenv("CV_RAG_SEARCH") or "local").strip().lower())
    refuse_below: float = -7.5   # cross-encoder logit; chosen on eval/questions.json (see README: "Why does the cross-encoder both rerank and decide refusals?")


def _preset(name, **flags) -> Config:
    base = dict(chunking="naive", hybrid=False, rerank=False, filters=False, graph=False, refuse=False, rewrite=False)
    return Config(name=name, **{**base, **flags})


# The ablation ladder: each preset adds ONE feature to the previous one, so the eval table shows what each one buys.
LADDER = [
    _preset("naive"),
    _preset("+sections", chunking="sections"),
    _preset("+follow-ups", chunking="sections", rewrite=True),
    _preset("+hybrid", chunking="sections", rewrite=True, hybrid=True),
    _preset("+rerank", chunking="sections", rewrite=True, hybrid=True, rerank=True),
    _preset("+filters", chunking="sections", rewrite=True, hybrid=True, rerank=True, filters=True),
    _preset("+graph", chunking="sections", rewrite=True, hybrid=True, rerank=True, filters=True, graph=True),
    Config(name="full"),
]
PRESETS = {c.name: c for c in LADDER}


@dataclass
class Result:
    question: str
    query: str
    how: str                       # how the query was produced
    route: str                     # "graph" | "hybrid" | "vector" | "none" (not searched) | "cv" (the agent fetched whole CVs)
    #                                | "match" (the agent ranked candidates for a job post)
    filters: str                   # human-readable description
    hits: list = field(default_factory=list)
    refused: bool = False
    relevance: float | None = None  # best cross-encoder score (the refusal signal)
    prompt: str = ""
    answer: str | None = None
    timings: dict = field(default_factory=dict)
    scope: list = field(default_factory=list)   # doc_ids the search was limited to (conversation memory), if any
    refusal_reason: str | None = None           # why `refused` is True: "low_relevance" | "nothing_found" | "policy",
    #                                             and from the agent: "out_of_scope" | "not_relevant"
    # Filled only by the agent (services/agents); the plain pipeline leaves them empty.
    steps: list = field(default_factory=list)       # the path taken: ["guardrail: search", "retrieve: hybrid", …]
    attempts: int = 0                               # how many searches were run
    llm_calls: int = 0                              # how many times the LLM was called for this question
    fallbacks: list = field(default_factory=list)   # where the LLM failed and a rule took over: ["guardrail: invalid_json"]

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Prepared:
    """A question after prepare(): what will be searched, and under which filters. Decided once, never changed after."""
    question: str
    query: str                      # the stand-alone query: a rewritten follow-up, else the question as typed
    how: str                        # how the query was produced
    scope: list = field(default_factory=list)       # conversation memory: the doc_ids the search is limited to
    filters: Filters | None = None
    timings: dict = field(default_factory=dict)
    blocked: str | None = None      # the fairness rule refused this question: the text to answer with. Nothing is searched.


@dataclass
class Retrieval:
    """One search() for a prepared question: where the hits came from, and whether they are good enough to answer from."""
    route: str                      # "graph" | "hybrid" | "vector" | "none" (a blocked question)
    hits: list = field(default_factory=list)        # kept even when refused, so a caller can look at what was found
    entities: list = field(default_factory=list)    # the graph entities behind a graph route
    relevance: float | None = None  # best cross-encoder score against the stand-alone query; None when no gate ran
    refused: bool = False
    refusal_reason: str | None = None
    query: str = ""                 # the words the candidates were fetched with
    timings: dict = field(default_factory=dict)


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def list_answer(hits: list[dict], entities: list[tuple[str, str]]) -> str:
    """For graph-routed list questions the answer IS the list: every candidate, with the line that proves it.
    An LLM (especially a small one) drops names when asked to enumerate; structure doesn't."""
    label = " + ".join(e[1] for e in entities)
    lines = []
    for h in hits:
        text, low = h["text"], h["text"].lower()
        pos = next((low.find(e[1]) for e in entities if e[0] == "skill" and low.find(e[1]) >= 0), -1)
        quote = text[max(0, pos - 60):pos + 70].strip() if pos >= 0 else text[:120].strip()
        lines.append(f"- **{h['meta'].get('name', h['doc_id'])}** ({h['source']} › {h['section']}): “…{quote}…”")
    return f"{len(hits)} candidates match “{label}”:\n" + "\n".join(lines)


def build_prompt(question: str, hits: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i}] ({h['meta'].get('name', h['doc_id'])} · {h['source']} › {h['section']}) {h['text']}"
                      for i, h in enumerate(hits, 1))
    return f"CV passages:\n{ctx}\n\nQuestion: {question}"


class Pipeline:
    def __init__(self, config: Config | None = None, index_dir=INDEX_DIR, embedder=None, reranker=None, llm=None):
        self.cfg = config or Config()
        self.index_dir = pathlib.Path(index_dir)
        self.home = take_current(self.index_dir)    # the version in use, locked BEFORE anything is loaded: it cannot be
        self.version = int(self.home.name)          # deleted under this pipeline, and it never changes under it
        prune_on_exit(self.index_dir)
        try:
            self.embedder = embedder or models.get_embedder()
            self._reranker, self._llm = reranker, llm
            self.chunks = load_chunks(self.home / self.cfg.chunking)
            # Changes whenever the index changes: what a cache key or a trace needs to know which index answered.
            self.fingerprint = hashlib.sha256((self.home / self.cfg.chunking / "chunks.json").read_bytes()).hexdigest()[:16]
            if self.cfg.backend == "local":
                self.store, keywords = VectorStore(self.home / self.cfg.chunking, self.embedder).open(self.chunks), BM25(self.chunks)
            elif self.cfg.backend == "opensearch":  # the same chunks; the first step of a search is OpenSearch's
                from .index import index_id
                from .services.opensearch.client import engines
                self.store, keywords = engines(index_id(self.index_dir), self.version, self.cfg.chunking, self.chunks, self.embedder)
                key = hold(self.home, f"opensearch-{self.cfg.chunking}")      # holds the version as a Chroma store would
                self._let_go = weakref.finalize(self, let_go, key)
            else:
                raise ValueError(f"Config.backend (CV_RAG_SEARCH) is {self.cfg.backend!r}: it can be 'local' or 'opensearch'")
        except BaseException:
            unlock_index(self.home)                 # it could not be opened: do not keep others out of it
            raise
        self.graph = build_graph(self.chunks)
        self.cities = sorted({c["meta"]["location"] for c in self.chunks if c["meta"].get("location")})
        self.retriever = Retriever(self.store, keywords, graph=self.graph)

    @property
    def reranker(self):
        self._reranker = self._reranker or models.get_reranker()
        self.retriever.reranker = self._reranker
        return self._reranker

    @property
    def llm(self):
        self._llm = self._llm or models.get_llm()
        return self._llm

    # ---------------------------------------------------------------- indexing (both chunkings, so the ablation can compare them)
    @staticmethod
    def index(data_dir=DATA_DIR, index_dir=INDEX_DIR, embedder=None) -> dict:
        """The full rebuild: a new version of the index from nothing, every chunk embedded again. The work is in
        services/ingestion.py, which `ingest` shares: that one reuses the vectors of what did not change."""
        from .services.ingestion import ingest      # here, not at the top: ingestion.py imports this module
        return ingest(data_dir, index_dir, embedder, reuse=False, force=True)

    def warm_up(self) -> None:
        """Load the models this config needs, so the first question's time is not measured as model loading."""
        self.store.find("warm up", 1)
        if self.cfg.rerank or self.cfg.refuse:
            self.reranker.score("warm up", ["warm up"])

    # ---------------------------------------------------------------- one question, in three steps
    # ask() = prepare → search → answer. They are separate so that a caller (an agent, an API) can search more than
    # once for one question, or answer from only some of the hits, without re-implementing any of the rules.
    def ask(self, question: str, history: list[str] | tuple = (), generate: bool = True,
            previous: list[str] | tuple = (), llm=None) -> Result:
        """`history`: the earlier questions. `previous`: the doc_ids retrieved for the last answer (conversation memory).
        `llm`: an LLM to use in place of the pipeline's own (the API hands in one that counts its calls)."""
        prepared = self.prepare(question, history, previous, self.rewriter(question, history, previous, generate, llm))
        return self.answer(prepared, self.search(prepared), generate, llm)

    def rewriter(self, question: str, history, previous, generate: bool = True, llm=None):
        """The LLM that prepare() should rewrite this follow-up with, or None when the rules are enough.
        The LLM is only touched when a rewrite will really be asked of it: `self.llm` loads the model."""
        wants_llm = bool(generate and self.cfg.rewrite and self._context(history) and is_follow_up(question)
                         and not self._scope(question, previous) and not check_question(question))
        return (llm or self.llm) if wants_llm else None

    @staticmethod
    def _context(history) -> list[str]:
        """The earlier questions a follow-up may take its meaning from: not the ones the fairness rule refused.
        Such a question was never answered, and "and the youngest?" after it must not inherit what it asked for."""
        return [past for past in history if not check_question(past)]

    def _scope(self, question: str, previous) -> list[str]:
        """Conversation memory: the CVs behind the previous answer that this question points back at ([] = none)."""
        back = refers_back(question) if previous and self.cfg.rewrite else None
        scope = list(dict.fromkeys(previous))           # previous = doc_ids in rank order, so [0] is the last answer's top CV
        return scope[:1] if back == "one" else scope if back == "many" else []

    def _away(self, question: str, previous, history=()) -> list[str]:
        """Conversation memory the other way round: the CVs that a question asking for someone ELSE ("is there anyone
        else?", "besides them") must leave out ([] = none). Only when it continues the earlier question
        (query.continues_away): "Is there anyone else who knows Kafka?" after a list of Python people asks something
        new. Every CV of a person already shown is left out, an older one too, so that nobody comes back."""
        if not previous or not self.cfg.rewrite or not continues_away(question, last_stand_alone(self._context(history))):
            return []
        shown = list(dict.fromkeys(previous))
        owner = {c["doc_id"]: c["meta"].get("candidate_id") for c in self.chunks}
        people = {owner.get(d) for d in shown} - {None}
        return shown + sorted(d for d, who in owner.items() if who in people and d not in shown)

    @timeline.step("prepare")
    def prepare(self, question: str, history: list[str] | tuple = (), previous: list[str] | tuple = (), llm=None,
                query: str | None = None) -> Prepared:
        """Everything decided before any search, computed once per question: the memory scope, the stand-alone query
        (and how it was produced) and the filters. `llm` is used only to rewrite a follow-up; None means the rules.
        `query`: a stand-alone query that a caller has already decided and checked (the agent, when its LLM saw a
        follow-up that the rules missed). It is used in place of a rewrite; the fairness rule still runs on it."""
        cfg, t = self.cfg, time.perf_counter()
        blocked = check_question(question)
        if blocked:          # the fairness rule runs first, on every path: nothing is rewritten, filtered or searched
            return Prepared(question, question, "not searched (policy)", [], None, {"rewrite_ms": _ms(t)}, blocked)
        scope = self._scope(question, previous)
        if scope:            # memory resolves "he / them / the above": search the raw question inside those CVs, no rewrite needed
            query, how = question, "memory: searched within the previous results"
        else:
            if query is not None and cfg.rewrite:
                how = "llm (a follow-up the agent saw)"
            else:
                query, how = rewrite(self._context(history), question, llm) if cfg.rewrite else (question, "off")
            blocked = check_question(query) if query != question else None
            if blocked:      # the follow-up became a question the fairness rule refuses: the rule holds for what is SEARCHED
                return Prepared(question, question, "not searched (policy)", [], None, {"rewrite_ms": _ms(t)}, blocked)
        stated = extract_filters(query, self.cities)
        earlier = last_stand_alone(self._context(history)) if how.startswith("rules") else None
        if earlier:          # a rule rewrite keeps the earlier question's words, not its "in Haifa" or "5+ years"
            stated = {**extract_filters(earlier, self.cities), **stated}
        filters = Filters(**stated) if cfg.filters else None
        if scope:
            filters = replace(filters, doc_id=scope) if filters else Filters(current_only=False, doc_id=scope)
        away = [] if scope else self._away(question, previous, history)
        if away:             # "anyone else?": the people of the previous answer are left out, by the filter rule itself
            filters = replace(filters, exclude=tuple(away)) if filters else Filters(current_only=False, exclude=tuple(away))
        return Prepared(question, query, how, scope, filters, {"rewrite_ms": _ms(t)})

    @timeline.step("search")
    def search(self, prepared: Prepared, query: str | None = None, entities: list | None = None,
               route: str | None = None) -> Retrieval:
        """Find the passages for a prepared question. With no optional argument this is what ask() has always done.
        The three arguments exist for a caller that tries again (an agent):
          query     other words to FETCH candidates with. Reranking and the refusal gate still judge against the
                    stand-alone query, so a retry is not a second chance on easier wording.
          entities  graph entities [(kind, name), …] decided by the caller: go straight to the graph with them.
                    If the graph finds nobody, it falls through to search, as it always has.
          route     "graph" or "search": repeat the route of an earlier attempt instead of deciding again.
        The filters and the scope come from `prepared` and cannot be changed here.
        """
        if prepared.blocked:
            return Retrieval("none", refused=True, refusal_reason="policy", query=prepared.query)
        cfg, times, t = self.cfg, {}, time.perf_counter()
        judge, fetch, filters = prepared.query, query or prepared.query, prepared.filters
        hits, found = [], []
        if cfg.graph and route != "search":
            if entities is not None:
                found = list(entities)
            elif route == "graph" or is_list_question(judge, bool(filters and (filters.city or filters.min_years is not None))):
                found = entities_in(self.graph, judge)
            if found:
                hits = self.retriever.graph_hits(fetch, found, filters)
                holders = {d for _, d in candidates_with(self.graph, found)}
                if not hits and holders and filters and holders <= set(filters.excluded()):
                    # "Which other candidates know Kubernetes?" when all of them were just shown: nobody else. Falling
                    # through to search would answer with job posts and people who do not have it.
                    return Retrieval("graph", [], list(found), None, True, "nothing_found", fetch,
                                     {"search_ms": _ms(t)})
        kind = "graph" if hits else "hybrid" if cfg.hybrid else "vector"
        if not hits:
            pool = cfg.pool if cfg.rerank else cfg.k
            hits = self.retriever.hybrid(fetch, pool, filters) if cfg.hybrid else self.retriever.vector(fetch, pool, filters)
            times["search_ms"], t = _ms(t), time.perf_counter()
            if cfg.rerank:
                self.reranker
                hits = self.retriever.rerank(judge, hits, cfg.k)
                times["rerank_ms"], t = _ms(t), time.perf_counter()
        else:
            times["search_ms"], t = _ms(t), time.perf_counter()
        relevance, refused, reason = None, False, None
        if cfg.refuse:
            if kind == "graph" or prepared.scope:
                refused = not hits          # structure found the people (graph) or memory did (scope): the passages ARE about them;
            elif hits:                      # the grounded prompt handles "not in these passages"
                self.reranker
                relevance = self.retriever.best_relevance(judge, hits)
                refused = relevance < cfg.refuse_below
            else:
                refused = True              # nothing retrieved (a filter matched nothing): no score, and nothing to answer from
            reason = None if not refused else "low_relevance" if hits else "nothing_found"
            times["refuse_ms"] = _ms(t)
        return Retrieval(kind, hits, found if kind == "graph" else [], relevance, refused, reason, fetch, times)

    @staticmethod
    def will_ask_llm(retrieval: Retrieval, generate: bool = True) -> bool:
        """Whether answer() will call the LLM for this search: not for a refusal, a list from the graph, or nothing found.
        For a caller that must know before it starts (the API reserves the call). A test keeps it equal to what happens."""
        return bool(generate and not retrieval.refused and retrieval.route != "graph" and retrieval.hits)

    def answer(self, prepared: Prepared, retrieval: Retrieval, generate: bool = True, llm=None,
               keep: list[int] | None = None) -> Result:
        """Write the answer from what search found. The prompt carries the stand-alone query and the kept hits.
        `keep`: positions (from 0) of the hits to answer from, when a caller has judged them; None keeps them all.
        Result.hits are the kept hits in order, so [n] in an answer is always the n-th hit."""
        for kind, value in self.answer_events(prepared, retrieval, generate, llm, keep):
            if kind == "done":
                return value

    def answer_events(self, prepared: Prepared, retrieval: Retrieval, generate: bool = True, llm=None,
                      keep: list[int] | None = None, stream: bool = False):
        """The events of _answer_events (see there), reported as one step, "answer", to the timeline of the running
        question when there is one: just before "done" (whoever gets "done" writes the trace at once), or, when the
        answer fails or its reader leaves, as this ends. The timeline is read once, here (timeline.py, rule 2)."""
        watch = timeline.current()
        began, told = (watch.now() if watch else 0), False
        try:
            for kind, value in self._answer_events(prepared, retrieval, generate, llm, keep, stream):
                if kind == "done" and watch:
                    watch.add("step", "answer", began)
                    told = True
                yield kind, value
        finally:
            if watch and not told:                  # the LLM's call has ended by now, and lies inside this step
                watch.add("step", "answer", began)

    def _answer_events(self, prepared: Prepared, retrieval: Retrieval, generate: bool = True, llm=None,
                       keep: list[int] | None = None, stream: bool = False):
        """answer(), step by step: yields ("text", the answer so far) while it is being written, then ("done", Result).
        With `stream` the LLM is read piece by piece, and every "text" is the WHOLE answer so far, already sanitized:
        a reader replaces what it shows, and never shows a piece that the rules have not seen. An answer that is not
        written by the LLM (a refusal, a list from the graph, the cited passages) is one "text". Without `stream`
        there is only "done". The rules live here once: answer() is the last event."""
        t, times = time.perf_counter(), {**prepared.timings, **retrieval.timings}
        shown = None                                                 # the last "text" that was sent
        stood_in = []                                                # where something stood in for the LLM (never silent)
        hits, refused, route = retrieval.hits, retrieval.refused, retrieval.route
        if keep is not None:
            hits = [dict(retrieval.hits[i], rank=n) for n, i in enumerate(keep, 1)]
        prompt = "" if refused or not hits else build_prompt(prepared.query, hits)   # the stand-alone question: rewritten follow-up, else as typed
        answer = None
        if refused:
            answer = prepared.blocked or REFUSAL
        elif generate and route == "graph":
            answer = list_answer(hits, retrieval.entities)           # the list comes from the graph, not from the LLM
            times["answer_ms"] = _ms(t)
        elif generate and hits:
            if stream:
                written = ""
                for piece in (llm or self.llm).stream(SYSTEM_PROMPT, prompt, 300):
                    written += piece
                    shown = sanitize_answer(written, hits)
                    yield "text", shown
                answer = written
            else:
                answer = (llm or self.llm).chat(SYSTEM_PROMPT, prompt, 300)
            answer = (answer or "").strip() or None                  # the same text whether it came whole or in pieces
            if answer is None:                                       # no LLM (CV_RAG_LLM=none), or it wrote nothing: show the evidence
                if getattr(llm or self.llm, "name", "none") != "none":
                    stood_in = ["answer: empty_reply"]               # an LLM was asked and said nothing: the answer of a bad moment
                answer = "\n".join(f"[{i}] {h['meta'].get('name', h['doc_id'])} ({h['source']} › {h['section']}): "
                                   f"{h['text'][:200]}…" for i, h in enumerate(hits, 1))
            times["answer_ms"] = _ms(t)
        elif generate:
            answer = REFUSAL
        answer = sanitize_answer(answer, hits)                       # every answer form: LLM text, cited passages, lists
        times["total_ms"] = sum(times.values())
        relevance = None if retrieval.relevance is None else round(retrieval.relevance, 2)
        if stream and answer is not None and answer != shown:
            yield "text", answer                                     # not written piece by piece, or changed by the last step
        yield "done", Result(prepared.question, prepared.query, prepared.how, route,
                             prepared.filters.describe() if prepared.filters else "off", [] if refused else hits, refused,
                             relevance, prompt, answer, times, list(prepared.scope), retrieval.refusal_reason,
                             fallbacks=stood_in)


def naive_chunks(docs) -> list[dict]:
    """The baseline everyone starts with: fixed-size windows over the whole text, no section, no name prefix."""
    import re
    from .chunking import chunk_metadata
    out = []
    for d in docs:
        text, start, i = re.sub(r"\s+", " ", d.text).strip(), 0, 0
        while start < len(text):
            piece = text[start:start + NAIVE_CHUNK]
            out.append({"id": f"{d.doc_id}#{i}", "doc_id": d.doc_id, "source": d.source, "section": "", "text": piece,
                        "context": piece, "meta": chunk_metadata(d, "")})
            start, i = start + NAIVE_CHUNK - NAIVE_OVERLAP, i + 1
    return out
