"""Test-suite-wide fixtures.

billing_mcp/account_mcp's mock ledgers now persist to a file across
process boundaries (see billing_mcp/server.py::reset_ledger()'s
docstring for why — every real tool call runs in its own subprocess
after the switch to the real MCP protocol, so an in-memory dict alone
wouldn't survive between calls within one conversation). That same
persistence means a mutation from one test (e.g. a change_plan) would
otherwise leak into the next test that expects pristine account data —
found live: test_multiple_calls_within_one_session started failing
because an earlier test's mutation was still on disk. Reset both before
every test, same "start pristine" guarantee demo_graph.py already gives
each live run.
"""

import pytest

from account_mcp.server import reset_ledger as _reset_account_ledger
from billing_mcp.server import reset_ledger as _reset_billing_ledger


@pytest.fixture(autouse=True)
def _reset_mock_ledgers():
    _reset_billing_ledger()
    _reset_account_ledger()
    yield
    _reset_billing_ledger()
    _reset_account_ledger()
