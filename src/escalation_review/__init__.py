"""Human-in-the-loop review surface for safety-flagged escalations. Not
reachable from Gateway, Intake, or the Router — a genuinely separate
caller (a human operator, not a customer) with a different trust
boundary, so it gets its own package rather than a branch inside
gateway/service.py. See orchestrator/graph.py's escalation branch of
make_supervisor_node for where the pause this resumes actually happens.
"""
