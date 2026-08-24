"""account's node for the outer orchestrator graph. Built from the shared
factory in agent_common/ — see billing_agent/node.py for why this is a
one-liner and not a hand-copy.
"""

from __future__ import annotations

from account_agent.agent import REQUIRED_FIELDS, handle
from agent_common import build_specialist_node

node = build_specialist_node("account", handle, REQUIRED_FIELDS)
