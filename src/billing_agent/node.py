"""billing's node for the outer orchestrator graph. Built from the shared
factory in agent_common/ — billing/technical/account all share the
identical one-attempt-in/one-draft-out shape, judged by the outer graph's
own supervisor_node (see agent_common/__init__.py for why that's a shared
factory instead of three hand-copies).

Adding a new specialist that follows this same shape is: an agent.py with
handle()/REQUIRED_FIELDS, a node.py like this one, and one entry in
orchestrator/graph.py's SPECIALIST_HANDLERS — nothing else in the graph
changes.
"""

from __future__ import annotations

from agent_common import build_specialist_node
from billing_agent.agent import REQUIRED_FIELDS, handle

node = build_specialist_node("billing", handle, REQUIRED_FIELDS)
