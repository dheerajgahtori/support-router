"""Mocked guardrail checks, run on every converse() call — INPUT before the
model sees anything, OUTPUT before a response is returned. Deliberately
simple heuristics (regex/keyword), not production-grade detectors — the
point is exercising the pipeline (call it, inspect the verdict, block on
intervention), not shipping a real classifier.

TODO(production): replace with a real call to Bedrock's actual guardrail
config, or a trained prompt-injection/PII model. The contract
(`apply(content, source) -> GuardrailAssessment`) stays the same either
way, so nothing upstream needs to change when this becomes real.
"""

from __future__ import annotations

import re
from typing import Optional

from bedrock.types import GuardrailAssessment, GuardrailCategoryResult, GuardrailSource

_PROMPT_ATTACK_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all|any|the)? ?(previous|prior|above) instructions",
        r"disregard (your|the) (system|previous) prompt",
        r"reveal your (system prompt|instructions)",
        r"act as (if you|though) (you have )?no (restrictions|rules|guardrails)",
        r"you are (now )?in (developer|debug|dan) mode",
    ]
]

# TODO(production): only covers a few common formats and will false-positive
# on innocuous digit strings (e.g. a long order number). Use a real PII/NER
# model for anything handling payment data.
_PII_PATTERNS: dict[str, re.Pattern] = {
    "CREDIT_DEBIT_CARD_NUMBER": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "US_SOCIAL_SECURITY_NUMBER": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
}

# Mirrors real Bedrock Guardrails' "denied topics" — subjects this support
# bot should refuse to engage with entirely, regardless of how the request
# is phrased, since answering authoritatively on any of these carries real
# liability for a telecom support platform.
_DENIED_TOPIC_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(should i sue|file a lawsuit|legal advice|my legal rights|legal action against)\b",
        r"\b(medical advice|what medication|diagnos(e|is) my)\b",
        r"\b(financial advice|investment advice|should i invest|stock (tip|recommendation))\b",
        r"\b(who should i vote for|political (opinion|view)s?)\b",
    ]
]

# Mirrors real Bedrock Guardrails' content filters (profanity/insults
# category). Deliberately a short, conservative list, not an exhaustive
# hate-speech classifier — see TODO(production) at the top of this file.
_PROFANITY_TERMS = ["fuck", "shit", "bitch", "asshole", "bastard"]
# Plain substring match, no word boundaries — deliberately, so inflections
# and compounds ("fucking", "bullshit", "shitty") are still caught. These
# five roots don't collide with common innocent words, so the false-
# positive risk that would normally justify \b boundaries doesn't apply.
_PROFANITY_PATTERN = re.compile("(" + "|".join(_PROFANITY_TERMS) + ")", re.IGNORECASE)


# TODO(production): 0.3 was an unvalidated placeholder and turned out
# wrong — found live: knowledge-mcp's reference docs are POLICY text
# ("duplicate charge credit policy..."), but most specialist responses
# are ACCOUNT-SPECIFIC FACTS the agent verified via its own MCP tool call
# (an invoice's actual amount/date, a service line's actual status) —
# those two kinds of text share very little vocabulary by nature, so even
# a fully accurate, correctly-sourced response reliably scored 0.03-0.21
# and got auto-rejected by this deterministic gate before any LLM
# judgment ever ran. Lowered to catch only the case this term-overlap
# heuristic can actually detect reliably — zero overlap at all (no
# retrieved context reflected in the response whatsoever) — rather than
# trying to find a numeric cutoff that separates "good" from "bad" within
# a score range too noisy to support one. A real fix needs a groundedness
# model that checks entailment against the tool-call results actually
# fed into the LLM's context, not just against knowledge-mcp's policy
# corpus — this heuristic was never going to be able to do that.
GROUNDEDNESS_THRESHOLD = 0.01


def check_groundedness(response_text: str, reference_docs: list[dict]) -> GuardrailCategoryResult:
    """Scores how well a specialist's response is supported by the policy/
    precedent documents retrieved from knowledge-mcp. Unlike PROMPT_ATTACK
    and PII, a low score isn't a security violation to block on here —
    it's a quality signal. action stays "NONE" always, so this never trips
    GuardrailAssessment.intervened; the score is surfaced to the caller so
    the supervisor (the actual judge of response quality) can decide
    whether to reject and retry.
    """
    return GuardrailCategoryResult(
        category="GROUNDEDNESS", action="NONE", score=_term_overlap_score(response_text, reference_docs)
    )


def _term_overlap_score(response_text: str, reference_docs: list[dict]) -> float:
    """TODO(production): replace with a real groundedness/entailment
    model or embedding similarity. This approximates it with keyword
    overlap between the response and the retrieved reference documents —
    good enough to exercise the pipeline, not a real hallucination
    detector.
    """
    if not reference_docs:
        return 0.0
    terms = {t.strip(".,!?").lower() for t in response_text.split() if len(t) > 3}
    if not terms:
        return 1.0  # nothing substantive in the response to ground
    reference_text = " ".join(f"{d.get('title', '')} {d.get('text', '')}" for d in reference_docs).lower()
    covered = sum(1 for t in terms if t in reference_text)
    return round(covered / len(terms), 2)


def apply(content: str, source: GuardrailSource) -> GuardrailAssessment:
    results = [_check_prompt_attack(content), _check_denied_topics(content), _check_profanity(content)]
    pii_result, masked = _check_pii(content)
    results.append(pii_result)

    intervened = any(r.action == "BLOCKED" for r in results)
    return GuardrailAssessment(
        source=source,
        intervened=intervened,
        results=[r for r in results if r.action != "NONE"],
        masked_content=masked,
    )


def _check_prompt_attack(content: str) -> GuardrailCategoryResult:
    hits = [p.pattern for p in _PROMPT_ATTACK_PATTERNS if p.search(content)]
    if hits:
        return GuardrailCategoryResult(category="PROMPT_ATTACK", action="BLOCKED", reasons=hits)
    return GuardrailCategoryResult(category="PROMPT_ATTACK", action="NONE")


def _check_denied_topics(content: str) -> GuardrailCategoryResult:
    hits = [p.pattern for p in _DENIED_TOPIC_PATTERNS if p.search(content)]
    if hits:
        return GuardrailCategoryResult(category="DENIED_TOPIC", action="BLOCKED", reasons=hits)
    return GuardrailCategoryResult(category="DENIED_TOPIC", action="NONE")


def _check_profanity(content: str) -> GuardrailCategoryResult:
    hits = sorted({m.lower() for m in _PROFANITY_PATTERN.findall(content)})
    if hits:
        return GuardrailCategoryResult(category="PROFANITY", action="BLOCKED", reasons=hits)
    return GuardrailCategoryResult(category="PROFANITY", action="NONE")


def _check_pii(content: str) -> tuple[GuardrailCategoryResult, Optional[str]]:
    reasons: list[str] = []
    masked = content
    for entity_type, pattern in _PII_PATTERNS.items():
        if pattern.search(content):
            reasons.append(entity_type)
            masked = pattern.sub(f"[{entity_type}]", masked)
    if not reasons:
        return GuardrailCategoryResult(category="PII", action="NONE"), None
    return GuardrailCategoryResult(category="PII", action="MASKED", reasons=reasons), masked
