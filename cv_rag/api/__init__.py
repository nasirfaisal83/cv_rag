"""The HTTP API: the same pipeline and the same agent, for other programs.

    main.py          create_app(): what is built once, and what wraps every request
    dependencies.py  what one request needs: the holder, a valid key, a free slot, a share of the LLM budget
    schemas.py       what a request may contain (anything else is refused) and what an answer looks like
    limits.py        the rate limit, the daily LLM budget, the envelope around every request
    errors.py        every failure as the same small JSON object, never the text of an exception
    routers/         health · search · ask (and stream) · agentic_ask · cvs

Three rules it keeps:
  - A key on every data endpoint. CVs are personal data, so nothing is read without one.
  - No feature flags in a request. A caller cannot switch a filter off: the API runs the pipeline it was started with.
  - Nothing is decided here. Every answer comes from Pipeline.ask / answer_events or AgenticRAG.ask, and every
    document from the Database, so the API can be compared with them field by field (`eval --via-api`).
"""
