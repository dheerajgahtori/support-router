"""Resolution — the terminal output shape for a completed conversation.
Pulled out as its own module (rather than living inside orchestrator/) so
it's visible from outside as its own boundary: whatever produced an
answer — Billing today, other specialists later — the caller only ever
needs to know this one shape, not each specialist's internals.
"""
