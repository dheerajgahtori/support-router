"""BedrockRuntimeGateway — the only thing a caller talks to. Every call
runs the INPUT guardrail before the model sees anything and the OUTPUT
guardrail before a response is returned; callers can't skip this.

Structured output is obtained via forced tool-choice (LangChain's
`.with_structured_output()` on Claude models works this way under the
hood — it's not a free-text-then-parse convenience), matching how real
Bedrock structured output actually works: converse() has no native
`response_format`, so a synthetic tool shaped like the target schema gets
forced and the tool-call arguments become the result.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Optional, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from bedrock import guardrails
from bedrock.config import settings
from bedrock.errors import GuardrailInterventionError, ModelInvocationError, StructuredOutputParseError
from bedrock.usage import tracker

T = TypeVar("T", bound=BaseModel)


class BedrockRuntimeGateway:
    def __init__(self, temperature: float = 0.0):
        self._temperature = temperature

    def converse_structured(self, output_model: type[T], system: str, user_text: str) -> T:
        input_assessment = guardrails.apply(user_text, source="INPUT")
        if input_assessment.intervened:
            raise GuardrailInterventionError(input_assessment)
        if input_assessment.masked_content is not None:
            user_text = input_assessment.masked_content

        # TODO(production): wrap this call in retry-with-backoff and a
        # circuit breaker — a transient provider error or rate limit
        # currently propagates straight up as ModelInvocationError instead
        # of being retried, and nothing stops repeated calls to an
        # already-unhealthy provider. Left as a placeholder deliberately:
        # the demo path below should be validated end-to-end first.
        #
        # include_raw=True: without it, with_structured_output() discards
        # the underlying AIMessage entirely and returns only the parsed
        # model — no usage_metadata left to read tokens from. With it, a
        # parse failure also stops being a raised exception and becomes an
        # inline `parsing_error` field instead — handled explicitly below.
        llm = _get_chat_model(self._temperature).with_structured_output(output_model, include_raw=True)
        started = time.perf_counter()
        try:
            raw_result = llm.invoke([SystemMessage(system), HumanMessage(user_text)])
        except Exception as exc:
            raise ModelInvocationError(str(exc)) from exc
        duration_ms = (time.perf_counter() - started) * 1000

        if raw_result["parsing_error"] is not None:
            raise StructuredOutputParseError(str(raw_result["parsing_error"]))

        result: T = raw_result["parsed"]
        _record_usage(f"converse_structured({output_model.__name__})", raw_result["raw"], duration_ms)

        # Output guardrail runs against the structured result's own text
        # representation — there's no free-text response to check here
        # the way there would be for a plain converse() call.
        output_assessment = guardrails.apply(result.model_dump_json(), source="OUTPUT")
        if output_assessment.intervened:
            raise GuardrailInterventionError(output_assessment)

        return result

    def converse_with_tools(
        self, system: str, messages: list[BaseMessage], tools: list[dict], category: Optional[str] = None
    ) -> BaseMessage:
        """One tool-calling turn. The caller (a specialist agent) owns the
        multi-round loop — append the returned AIMessage plus any
        ToolMessage results to `messages` and call this again. Keeping the
        loop in the caller, not here, mirrors the original design: this
        gateway is a single-call primitive, not an agent runtime.

        `tools` are plain MCP-shaped schema dicts (name/description/
        input_schema), e.g. billing_mcp.client.list_tools() — not
        LangChain BaseTool objects. bind_tools() accepts these directly
        (verified against the installed langchain-anthropic version); no
        @tool-wrapper layer needed between an MCP client's tool discovery
        and the LLM call. Tool *execution* is the caller's job — call the
        matching MCP client's call_tool(name, args) after inspecting
        ai_msg.tool_calls, same as before.

        `category` (e.g. "billing") narrows the knowledge-mcp groundedness
        lookup to that domain when the caller knows it; optional so this
        stays backward compatible.

        TODO(production): same retry/circuit-breaker gap as
        converse_structured — nothing here is retried on a transient
        failure yet.
        """
        latest_human_text = next(
            (m.content for m in reversed(messages) if isinstance(m, HumanMessage) and isinstance(m.content, str)), ""
        )
        if latest_human_text:
            input_assessment = guardrails.apply(latest_human_text, source="INPUT")
            if input_assessment.intervened:
                raise GuardrailInterventionError(input_assessment)

        llm = _get_chat_model(self._temperature)
        if tools:
            llm = llm.bind_tools(tools)
        started = time.perf_counter()
        try:
            ai_msg = llm.invoke([SystemMessage(system), *messages])
        except Exception as exc:
            raise ModelInvocationError(str(exc)) from exc
        _record_usage("converse_with_tools", ai_msg, (time.perf_counter() - started) * 1000)

        output_text = extract_text(ai_msg.content)
        if output_text:
            output_assessment = guardrails.apply(output_text, source="OUTPUT")
            if output_assessment.intervened:
                raise GuardrailInterventionError(output_assessment)

        # Groundedness only makes sense for the specialist's actual
        # customer-facing answer, not an intermediate "let me check that"
        # turn that's about to call a tool — so this only runs once the
        # model has stopped calling tools.
        if output_text and not getattr(ai_msg, "tool_calls", None):
            reference_docs = fetch_reference_docs(query=latest_human_text or output_text, category=category)
            groundedness = guardrails.check_groundedness(output_text, reference_docs)
            sources = [d.get("id") for d in reference_docs]
            ai_msg.additional_kwargs["groundedness_score"] = groundedness.score
            ai_msg.additional_kwargs["groundedness_sources"] = sources
            print(f"  [bedrock] groundedness={groundedness.score:.2f} sources={sources or 'none'}")

        return ai_msg


def extract_text(content) -> str:
    """Normalize LangChain message content across providers. Claude
    returns a plain string for text-only responses; Gemini returns a list
    of content blocks mixing text with provider-specific metadata (e.g.
    thought signatures) even when there's no tool call. Callers that need
    the response as plain text (e.g. billing_agent building its final
    response string) should go through this rather than reading
    `.content` directly.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def _record_usage(call: str, message: BaseMessage, duration_ms: float) -> None:
    """Every real .invoke() (structured or tool-calling) funnels through
    here — the one place that reads usage_metadata and feeds the process-
    wide tracker, so every caller's console output and the final
    per-conversation summary (see usage.tracker.summary()) share one
    source of truth instead of each call site formatting its own line.
    """
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    tracker.record(call=call, input_tokens=input_tokens, output_tokens=output_tokens, duration_ms=duration_ms)
    print(f"  [bedrock] {call} — {duration_ms:.0f}ms — tokens in={input_tokens} out={output_tokens}")


def fetch_reference_docs(query: str, category: Optional[str] = None) -> list[dict]:
    """Pulls groundedness/context docs from the shared knowledge-mcp
    server. Public — used internally by converse_with_tools's OUTPUT-side
    groundedness check, and directly by intake_service to ground the
    classification prompt itself (see intake_service/service.py).

    Fails open (returns []) rather than failing the caller's whole turn —
    a knowledge-mcp outage should degrade gracefully (an ungrounded score,
    or classification without extra context), not crash the request.

    TODO(production): this spawns knowledge-mcp as a fresh subprocess on
    every final-answer turn (see knowledge_mcp/mcp_client.py's own TODO) —
    fine for a demo, not for a real deployment. Also uses asyncio.run(),
    which will raise if this is ever called from inside an already-running
    event loop (e.g. once specialist nodes become async) — revisit then.
    """
    try:
        from knowledge_mcp import mcp_client

        async def _search():
            async with mcp_client.connect() as session:
                result = await session.call_tool("search_policy", {"query": query, "category": category})
                return mcp_client.tool_result_text(result)

        text = asyncio.run(_search())
        parsed = json.loads(text)
        # This MCP SDK version unwraps a single-element list return into
        # just the bare dict when serializing — same quirk already seen
        # with billing-mcp's tool schemas. Normalize back to a list here
        # so every caller downstream can assume list[dict].
        return [parsed] if isinstance(parsed, dict) else parsed
    except Exception as exc:
        print(f"  [bedrock] groundedness lookup failed, scoring as ungrounded — {exc}")
        return []


def _get_chat_model(temperature: float):
    if settings.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # temperature omitted deliberately: claude-sonnet-5 rejects it
        # outright ("temperature is deprecated for this model") rather
        # than silently ignoring it the way Gemini's fixed-sampling
        # models do — passing it here is a 400, not a no-op.
        return ChatAnthropic(model=settings.model, anthropic_api_key=settings.anthropic_api_key)

    if settings.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.model, google_api_key=settings.google_api_key, temperature=temperature)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.model, api_key=settings.openai_api_key, temperature=temperature)
