"""fetch_reference_docs against the real knowledge-mcp server — no LLM
call, no API key required. Exists specifically to pin the single-result
unwrapping quirk found live: this MCP SDK version serializes a
single-element list return as a bare dict, not a one-item JSON array."""

from bedrock.gateway import fetch_reference_docs


def testfetch_reference_docs_always_returns_a_list_even_for_a_single_match():
    docs = fetch_reference_docs(query="duplicate charge invoice credit", category="billing")
    assert isinstance(docs, list)
    assert docs
    assert all(isinstance(d, dict) for d in docs)
    assert docs[0]["id"] == "policy-billing-duplicate-charge"


def testfetch_reference_docs_returns_empty_list_for_no_match():
    docs = fetch_reference_docs(query="xyzxyz nonsense query with no overlap", category="billing")
    assert docs == []
