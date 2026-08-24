"""Mocked Bedrock backend — the one shared LLM interface every caller
(Intake Service today; specialists and the supervisor later) reaches the
same way, mirroring AWS Bedrock's `converse()` API shape. Guardrails run
on every call, unconditionally — callers don't opt in.

In real production this package wouldn't exist at all: every service
would independently use `boto3`'s `bedrock-runtime` client with ambient
AWS credentials, the same way any AWS SDK call works — no shared custom
package needed, since Bedrock is an external managed API both services
call directly. This package exists only because we're mocking Bedrock
for local development; treat it as scaffolding, not as the target shape
of the real inter-service dependency.
"""
