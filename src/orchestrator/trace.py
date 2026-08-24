"""Process-wide structured decision trace: which outer-graph routing
decision fired and why, and which node executed and what it decided.
Distinct from bedrock/usage.py's token accounting (that's cost, this is
control flow) and from the raw stdout prints scattered through
gateway.py/*_mcp clients (those are per-LLM-call/per-tool-call; this is
per-graph-step, one line per routing decision or node firing). Same
"process scope IS request scope" shape as UsageTracker — one
gateway.service.handle() call is one customer interaction, so a
module-level accumulator is enough here too; a real service would scope
this per-request-id instead.

This is the layer LangSmith tracing (see bedrock/config.py) doesn't give
you on its own: LangSmith needs an API key and traces LLM/Runnable calls,
not a plain-English "why did the graph go here" log. This trace is
always on, has zero external dependency, and is printed at the end of
every request regardless of whether LangSmith is configured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class TraceEvent:
    step: str  # "route" (a routing decision) or "node" (a node actually ran)
    name: str  # e.g. "billing", "supervisor", "resolution"
    reason: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))


@dataclass
class DecisionTrace:
    events: list[TraceEvent] = field(default_factory=list)

    def record(self, step: str, name: str, reason: str) -> None:
        self.events.append(TraceEvent(step=step, name=name, reason=reason))

    def summary(self) -> str:
        if not self.events:
            return "  (no trace events recorded)"
        return "\n".join(f"  {i:>2}. [{e.step:<5}] {e.name:<12} {e.reason}" for i, e in enumerate(self.events, start=1))

    def reset(self) -> None:
        self.events.clear()


tracer = DecisionTrace()
