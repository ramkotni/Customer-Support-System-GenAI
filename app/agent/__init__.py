"""Phase 3 — the agent: a model behind a gateway, plus the harness around it.

Layout (built incrementally; see docs/agent-harness-draft.md):

    models.py       the multi-provider model gateway   <- built
    prompts/        system prompt                       (next)
    tools/          12 API tools + the retrieval tool    (next)
    rag/            KB ingestion + vector store          (next)
    harness/        ReAct loop, scratchpad, compaction, decision log
    responder.py    implements the Phase 2 ChatResponder protocol
"""
