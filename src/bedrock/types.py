"""Guardrail result shapes. Kept minimal — only what guardrails.py and
gateway.py actually construct today. Add Message/ToolUseBlock/ConverseResponse
envelopes back when a caller needs raw converse() (not just
converse_structured()) or tool-calling support.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

GuardrailSource = Literal["INPUT", "OUTPUT"]
GuardrailAction = Literal["NONE", "BLOCKED", "MASKED"]


class GuardrailCategoryResult(BaseModel):
    category: str
    action: GuardrailAction
    reasons: list[str] = Field(default_factory=list)
    score: Optional[float] = None  # only GROUNDEDNESS sets this today


class GuardrailAssessment(BaseModel):
    source: GuardrailSource
    intervened: bool
    results: list[GuardrailCategoryResult] = Field(default_factory=list)
    masked_content: Optional[str] = None
