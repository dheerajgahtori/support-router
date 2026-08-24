# support-router

A multi-agent customer support system for a telecom provider, built on LangGraph. One customer message can genuinely need more than one specialist at once (a duplicate charge *and* an outage *and* a plan question, in one sentence) — this system classifies, fans out to however many specialists actually apply, retries each one independently against its own quality gate, and joins the results into one typed response.

Full design walkthrough, live transcripts, and requirement-by-requirement verification: **[Support_Router_Review.pdf](./Support_Router_Review.pdf)** (in this repo).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# then edit .env and set ONE of: ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY

python demo_graph.py "My account is acc-1001. What plan am I currently on and what am I paying?" --key demo-key-acc-1001
```

`--list-keys` shows the available demo identities (`demo-key-acc-1001`, `demo-key-acc-2002`, `demo-key-suspended`). Every run is a single customer message in, one structured `ResolutionOutput` out — see the PDF's "Run it yourself" appendix for four ready-to-paste scenarios (happy path, supervisor reject→retry, 3-way parallel dispatch, human-in-the-loop escalation).

### Running the tests

```bash
pytest
```

106 tests total. Most (100) are deterministic — no LLM calls, no network — and run in well under a minute. A handful are marked to skip automatically unless a real provider key is set in `.env`, since they exercise actual model calls end-to-end (real reject→retry cycles, real parallel dispatch, real interrupt/resume).

## Architecture

Two enforced boundaries, then two graph layers.

```mermaid
flowchart LR
    C(["Customer message"]) --> GW["Gateway\nauthenticate + rate-limit"]
    GW -->|signed token| IN["Intake Service\nclassify + safety_flag"]
    IN --> RT{{"route_after_intake\nfans out to 1+ categories"}}

    RT --> B["billing"]
    RT --> T["technical"]
    RT --> A["account"]
    RT --> E["escalation"]

    B --> SB["supervisor_billing"]
    T --> ST["supervisor_technical"]
    A --> SA["supervisor_account"]
    E --> SE["supervisor_escalation"]

    SB -->|"rejected, under cap"| B
    ST -->|"rejected, under cap"| T
    SA -->|"rejected, under cap"| A
    SE -->|"safety_flag=True"| HITL(["human review\ninterrupt() / resume"])
    HITL --> SE

    SB -->|"approved / cap reached"| RES["resolution_node\ndefer=True, joins all"]
    ST -->|"approved / cap reached"| RES
    SA -->|"approved / cap reached"| RES
    SE -->|"approved"| RES

    RES --> OUT(["ResolutionOutput\nmasked + typed"])
```

**Gateway** is the system's sole enforced entry point — nothing reaches Intake, the Router, or a specialist except by Gateway forwarding a request after `authenticate_and_authorize()` succeeds. Intake classifies (and can flag `safety_flag`/low confidence, which forces escalation) before forwarding to the Router.

**The Router is one pure function** (`route_after_intake`, in `orchestrator/router.py`) reading Intake's classification — no LLM call, no branching logic hidden anywhere else. It returns a *list* of categories, not one: when a message genuinely needs more than one specialist, LangGraph fires every listed node in the same superstep, each running its own independent retry loop against its own dedicated supervisor.

**Two graph layers, not one:**
- **Outer** (`orchestrator/graph.py`) owns routing, the per-specialist retry cycle, and joining results. Every specialist has its *own* supervisor node and retry loop (`make_supervisor_node(name)` — a factory, not a shared node), so two specialists in flight never share a routing decision or a state key.
- **Inner** — each of billing/technical/account has its own reasoning subgraph (`reason ↔ dispatch_tools`), retrying individual tool calls within one attempt. Escalation has no inner subgraph; it never branches, so there's no loop to control.

Two different cycles for two different things: the outer retry re-does an entire specialist attempt against a quality gate (`MAX_ATTEMPTS`); the inner retry re-does one tool call within that attempt (`MAX_TOOL_ROUNDS`). Neither is unbounded.

**Escalation is the one node with a human in the loop.** `route_after_intake` forces escalation for two different reasons — a real `safety_flag`, or plain low confidence — and they're treated differently: a low-confidence hand-off still auto-approves in one call, but `safety_flag=True` pauses `supervisor_escalation` on a genuine LangGraph `interrupt()`. State persists to a durable `SqliteSaver` checkpointer, and a separate human decision (`escalation_review/service.py`, never through Gateway — a human operator isn't the authenticated customer) resumes the exact paused conversation via `Command(resume=...)`.

## Design decisions

- **Quality gate: cheap and deterministic before expensive and fuzzy.** `Supervisor.evaluate()` checks (1) required fields collected, (2) a groundedness score against a threshold, (3) a hard credit-amount cap — all free, reproducible, no LLM call — *before* ever spending an LLM judgment call. A destructive action that violates the cap gets reversed immediately, regardless of which gate caught it.
- **A rejected destructive action never stands.** Any rejection — not just a policy-limit violation — triggers `_reverse_destructive_calls()`, keyed by `(specialist, tool_name)`. A rejected *explanation* of an already-executed credit doesn't leave the credit standing.
- **Real MCP protocol, not a shortcut.** Every domain (billing, technical, account, escalation, knowledge) talks to its mock server through the actual MCP SDK (stdio transport, real `list_tools()`/`call_tool()`), not a direct in-process function call — the same shape a real deployment's client code would use.
- **A provider-agnostic LLM gateway.** `bedrock/gateway.py` mirrors AWS Bedrock's `converse()`/`converse_structured()` shape regardless of which provider is actually configured (Anthropic, OpenAI, or Google) — swapping providers is a `.env` change, not a rewrite.
- **Account-scoped tool calls are checked against the authenticated caller, not trusted from the LLM.** Every specialist's `dispatch_tools_node` refuses any tool call whose own `account_id` doesn't match `state["authenticated_account_id"]` (the Gateway-issued value) before the tool ever runs — closes a real cross-account bypass found during review, verified with a deterministic test (no LLM needed) that a malicious `cancel_account(account_id="acc-2002", ...)` call while authenticated as `acc-1001` never reaches the mock ledger.
- **The account number itself never reaches the customer unmasked.** `resolution_node` runs every customer-facing field through `_mask_account_id()` once, at the actual output boundary — not sprinkled across each specialist's own response-building code — replacing the real value with "account ending in `<last 4>`" everywhere it would otherwise appear, including nested `collected_fields` and reversal notes.
- **Non-deterministic where it has to be, deterministic where it doesn't.** The LLM judge's approve/reject calls are genuinely non-deterministic (the identical scenario can resolve cleanly on one run and escalate on another) — anything relying on a specific outcome (tests, the "reliable" demo scenarios) is built around a deterministic gate instead of hoping the judge feels strict that day.

## Known limitations

Deliberately not fixed, and named here rather than left implicit:

- **MCP servers spawn a fresh subprocess per tool call**, not a long-lived connection-pooled service — fine for a demo, real overhead in production (each domain's `mcp_client.py` carries this as a TODO).
- **`account_id` is stored in plain text** in conversation state and the checkpointer's persisted rows. A real deployment should encrypt it at rest; what actually protects the customer today is narrower — the raw value never reaches them unmasked, and a tool call can't act on an account that isn't theirs, both enforced in code, not by asking the LLM nicely.
- **Destructive-call reversal only has a handler for billing's `issue_credit`.** Technical's `schedule_technician_visit` and account's `change_plan`/`cancel_account` follow the same pattern but don't have reversal handlers built yet — a rejected attempt that used one of those tools reverses nothing, silently (though it's still visible in the audit trail).
- **`SupervisorVerdict.suggested_specialist`** is captured on every verdict but never acted on — no reroute logic reads it yet.
- **Groundedness scoring is a keyword-overlap heuristic**, not a real entailment model — deliberately not replaced with one for this demo (see `bedrock/guardrails.py`'s own TODO). It reliably catches only zero-overlap responses; the threshold (`0.01`) reflects that honestly rather than chasing a numeric cutoff the heuristic can't actually support.
- **Field collection (billing/technical/account) is a plain bounded loop**, not itself a graph — no per-question checkpointing if a crash happens mid-collection.
- **Destructive-action confirmation uses a blocking `ask()` callback** (defaults to terminal `input()`), not a real `interrupt()`/`Command(resume=...)` flow the way escalation's human-in-the-loop review does. Escalation is the one place this was actually built end-to-end.
- **The credit-cap and other business-rule thresholds are hardcoded**, not configurable per account tier or plan.

## Project layout

```
gateway/                                   auth, rate limiting, the system's sole entry point
intake_service/                            classification (category, confidence, safety_flag)
orchestrator/                              the outer graph — routing, retry, resolution, state
{billing,technical,account}_agent/         one specialist each — agent.py (field collection) + graph.py (reasoning subgraph)
escalation_agent/                          hand-off drafting, no reasoning loop
escalation_review/                         the human-in-the-loop resume surface
supervisor/                                the quality gate (deterministic checks + LLM judge)
resolution/                                the typed output model
{billing,technical,account,escalation,knowledge}_mcp/   mock domain servers + real MCP clients
bedrock/                                   provider-agnostic LLM gateway + mocked guardrails
agent_common/                              shared node-building factory for the 3 similarly-shaped specialists
mcp_common/                                shared MCP response-normalization helpers
```
