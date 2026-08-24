"""technical's node for the outer orchestrator graph. Built from the
shared factory in agent_common/ — see billing_agent/node.py for why this
is a one-liner and not a hand-copy.
"""

from __future__ import annotations

from agent_common import build_specialist_node
from technical_agent.agent import REQUIRED_FIELDS, handle

node = build_specialist_node("technical", handle, REQUIRED_FIELDS)
