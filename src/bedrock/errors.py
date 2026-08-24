from __future__ import annotations

from bedrock.types import GuardrailAssessment


class BedrockError(Exception):
    """Base class for every error this package raises."""


class ModelInvocationError(BedrockError):
    """The underlying provider failed in a way retries won't fix."""


class GuardrailInterventionError(BedrockError):
    def __init__(self, assessment: GuardrailAssessment):
        self.assessment = assessment
        reasons = "; ".join(r for result in assessment.results for r in result.reasons)
        super().__init__(f"Guardrail intervened on {assessment.source}: {reasons}")


class StructuredOutputParseError(BedrockError):
    """The model's response didn't validate against the requested schema."""
