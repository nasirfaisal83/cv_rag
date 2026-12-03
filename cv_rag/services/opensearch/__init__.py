"""OpenSearch as a second engine for the first step of a search: finding the candidate passages.

    index_config.py   one OpenSearch index per chunking and per index version: its analyzer reproduces index.tokenize,
                      its BM25 uses our k1 and b, its vectors are the same 384 numbers Chroma has
    query_builder.py  the two queries, as plain dicts: a vector search and a keyword search, each with the filter inside
    client.py         the connection (TLS checked against our own certificate authority), and the two engine objects
                      that the Retriever asks, exactly as it asks Chroma and the in-memory keyword index

Everything after the first step stays in Python and is shared by both engines: merging the two lists, the reranker,
the refusal gate, the graph, the agent. So `compare --backend opensearch` measures the search engine and nothing else.
"""
