"""The harness: everything around the model that makes it an agent.

    scratchpad.py     short-term memory for one run
    budget.py         token accounting against the model's context window
    compaction.py     context engineering — the two compression triggers
    decision_log.py   human-readable record of what the agent decided
    loop.py           the ReAct loop and its exit criteria
"""
