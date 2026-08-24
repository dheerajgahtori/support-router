"""API Gateway — edge of the system. Authenticates the caller, checks
coarse entitlement, rate-limits, and issues a signed identity token.
Deliberately content-agnostic: never reads customer_message, only the
caller's credentials. See ARCHITECTURE.md / APPROACHES.md for the design
this implements (Approach A — intake as a separate standalone service).
"""
