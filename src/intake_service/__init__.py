"""Intake Service — a standalone process in Approach A (see
ARCHITECTURE.md / APPROACHES.md). Classifies a customer message.
Trusts the Gateway's signed token for caller identity rather than
re-authenticating from scratch; its own job is classification only.
"""
