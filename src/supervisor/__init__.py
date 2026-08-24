"""Supervisor — the quality gate before a specialist's response reaches
the customer. orchestrator/graph.py's supervisor_node creates its own
instance per call rather than sharing one centrally — but the LLM call
inside `evaluate()` stays just as independent either way: fresh context,
its own system prompt, no shared history with the specialist's own
reasoning. Who owns the call site and whether the judgment is independent
are separate questions.
"""
