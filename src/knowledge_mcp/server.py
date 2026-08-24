"""Mocked knowledge base — stands in for a real OpenSearch cluster doing
hybrid (keyword + vector) search over policy documents and historical
precedent. TODO(production): replace DOCUMENTS + search() with an actual
OpenSearch index/query; every other layer only depends on search()'s
signature, not this implementation.

This is shared across every specialist agent (billing, account,
technical, escalation) — not domain-specific like billing_mcp/server.py.
category narrows to the specialist domain when the caller knows it;
doc_type narrows to "policy" vs "precedent".
"""

from __future__ import annotations

DOCUMENTS: list[dict] = [
    {
        "id": "policy-billing-duplicate-charge",
        "type": "policy",
        "category": "billing",
        "title": "Duplicate charge credit policy",
        "text": (
            "Customers are entitled to a full credit for any duplicate charge — an "
            "invoice charging the same service, amount, and billing period as an "
            "earlier invoice. Eligibility must be verified via calculate_refund "
            "before a credit is issued."
        ),
    },
    {
        "id": "policy-billing-refund-timeline",
        "type": "policy",
        "category": "billing",
        "title": "Refund processing timeline",
        "text": (
            "Approved billing credits are reflected in the customer's account "
            "balance immediately; funds returned to a payment method take 3-5 "
            "business days."
        ),
    },
    {
        "id": "precedent-billing-partial-month",
        "type": "precedent",
        "category": "billing",
        "title": "Partial-month proration precedent",
        "text": (
            "Past cases: mid-cycle plan downgrades are prorated to the day of "
            "change, not the full billing period."
        ),
    },
    {
        "id": "policy-account-plan-inquiry",
        "type": "policy",
        "category": "account",
        "title": "Plan and pricing inquiry policy",
        "text": (
            "Customers may ask what plan they are currently on and what they are "
            "paying at any time; current plan, monthly price, and account tenure "
            "are read directly from the account record and require no additional "
            "verification beyond the account ID already on file."
        ),
    },
    {
        "id": "policy-account-cancellation",
        "type": "policy",
        "category": "account",
        "title": "Cancellation notice policy",
        "text": (
            "Account cancellations take effect at the end of the current billing "
            "cycle; no partial-month refund is issued for the cycle in progress."
        ),
    },
    {
        "id": "policy-escalation-safety",
        "type": "policy",
        "category": "escalation",
        "title": "Safety escalation policy",
        "text": (
            "Any report involving physical safety, threats, or harassment must be "
            "escalated to a human agent immediately, regardless of confidence in "
            "the underlying request category."
        ),
    },
    {
        "id": "policy-technical-outage-credit",
        "type": "policy",
        "category": "technical",
        "title": "Service outage credit policy",
        "text": (
            "Customers experiencing a verified service outage longer than 24 "
            "hours are entitled to a pro-rated credit for the affected period."
        ),
    },
]


_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "has", "have", "had", "not",
    "you", "your", "this", "that", "with", "from", "please", "can", "could",
    "would", "should", "will", "been", "being", "about", "which", "when",
    "what", "who", "how", "get", "got", "any", "all", "out", "into",
}


def search(query: str, doc_type: str | None = None, category: str | None = None, limit: int = 3) -> list[dict]:
    """Real keyword-overlap ranking standing in for OpenSearch's hybrid
    keyword+vector scoring. Filters first by doc_type/category if given,
    then ranks the remainder by term overlap with query.

    Found live: filtering only by length (>2 chars) let stopwords like
    "for"/"and"/"has"/"been" count as matches — those appear in nearly
    every document, so an unrelated doc that only matched on stopwords
    could outrank (or push out of the top `limit`) the one doc that
    actually matched on a meaningful term. Confirmed this was actively
    breaking things: a technical query matched a billing "duplicate
    charge" policy doc purely on "for"/"and", and injecting that
    irrelevant context into intake's classification prompt made the model
    omit a required field ~75% of the time in a live repro. Stopwords are
    excluded from scoring entirely now.
    """
    # TODO(production): a threshold on raw keyword-overlap count can't
    # actually solve relevance ranking — tried it (score/len(terms) >= a
    # minimum ratio) and it backfired: real customer phrasing rarely
    # shares vocabulary with a policy doc's wording at all (e.g. "I was
    # double-charged" only scores 1 against the doc that says "duplicate
    # charge" — same score as several unrelated docs), so any count-based
    # bar either lets noise through or excludes genuine matches, and there
    # was no threshold that did both. This is exactly what a reranker is
    # for in a real RAG pipeline: retrieve a wider candidate set cheaply
    # (this keyword search, or real OpenSearch's hybrid search), then run
    # a cross-encoder or LLM-based reranker over (query, doc) pairs to
    # score actual semantic relevance — something that can tell "duplicate
    # charge" and "double-charged" are the same concept, which no amount
    # of keyword-count tuning can. Deliberately not implemented for this
    # demo (adds a real model call per search); noted here so the gap is a
    # documented decision, not an oversight. Until then, intake's prompt
    # is written to stay reliable even when retrieved context is noisy or
    # irrelevant, rather than trusting retrieval quality — see
    # intake_service/service.py's INTAKE_SYSTEM_PROMPT.
    terms = {t.lower() for t in query.split() if len(t) > 2} - _STOPWORDS
    scored = []
    for doc in DOCUMENTS:
        if doc_type and doc["type"] != doc_type:
            continue
        if category and doc["category"] != category:
            continue
        haystack = f"{doc['title']} {doc['text']}".lower()
        score = sum(1 for t in terms if t in haystack)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:limit]]
