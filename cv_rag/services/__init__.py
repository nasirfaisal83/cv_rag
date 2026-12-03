"""What is built around the retrieval engine: one module per capability.

The engine modules one level up decide how a question is searched and answered, and the ladder measures them.
The modules in here give the engine a place to live: a database for whole CVs today; an agent, tracing, a cache
and ingestion later. Each can be read, tested and replaced on its own.
"""
