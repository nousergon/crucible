"""`identifier_candidates` matches a custom-bus EventBridge rule's physical id.

The 2026-12-21 acceptance run reported TradingFaultWakeRule untagged although it
carries `system=crucible-v2`: CloudFormation names a rule on a custom bus
`<bus>|<name>`, a spelling the suffix forms never produced.
"""

from crucible.tags import identifier_candidates

ACCOUNT = "123456789012"


def test_a_custom_bus_rule_matches_its_bus_pipe_name_physical_id() -> None:
    arn = f"arn:aws:events:us-east-1:{ACCOUNT}:rule/alerts-bus/a-rule"
    assert "alerts-bus|a-rule" in identifier_candidates(arn)


def test_a_default_bus_rule_keeps_its_name() -> None:
    arn = f"arn:aws:events:us-east-1:{ACCOUNT}:rule/a-rule"
    assert identifier_candidates(arn) == {arn, "a-rule", "rule/a-rule"}


def test_a_non_events_arn_gains_no_pipe_form() -> None:
    arn = f"arn:aws:logs:us-east-1:{ACCOUNT}:log-group/a/b"
    assert not any("|" in c for c in identifier_candidates(arn))
