"""Process-wide token usage tracker. One gateway.service.handle() call is
one customer interaction, so process scope IS request scope here — a real
service would scope this per-request-id instead, but a module-level
accumulator is enough at this project's scale and keeps every caller
(bedrock/gateway.py) simple: call record(), nothing to thread through
state or pass between functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UsageRecord:
    call: str
    input_tokens: int
    output_tokens: int
    duration_ms: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageTracker:
    records: list[UsageRecord] = field(default_factory=list)

    def record(self, call: str, input_tokens: int, output_tokens: int, duration_ms: float) -> None:
        self.records.append(UsageRecord(call, input_tokens, output_tokens, duration_ms))

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    def summary(self) -> str:
        if not self.records:
            return "  (no LLM calls recorded)"
        lines = [
            f"  {r.call:<32} in={r.input_tokens:>5} out={r.output_tokens:>5} total={r.total_tokens:>5} ({r.duration_ms:.0f}ms)"
            for r in self.records
        ]
        lines.append(f"  {'TOTAL':<32} {'calls=' + str(len(self.records)):>10} total_tokens={self.total_tokens}")
        return "\n".join(lines)

    def reset(self) -> None:
        self.records.clear()


tracker = UsageTracker()
