"""The local compiler against the §1.7 ground-truth compilation.

Night 0's RULES_UPDATE carries two rules, and the Rule Language shows what they must
compile to. The local compiler has to reproduce that exactly, because the money
delivery's expected response depends on it.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compiler import compile_with_local  # noqa: E402

#: What §1.7 says the rules of Night 0 compile to.
GROUND_TRUTH = {
    "R-ATO-02": {
        "id": "R-ATO-02",
        "when": {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        "then": {
            "decision": "DECLINE",
            "reason": "ACCOUNT_TAKEOVER",
            "freeze": True,
        },
        "stop": True,
    },
    "R-ATO-03": {
        "id": "R-ATO-03",
        "when": {
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        },
        "then": {
            "decision": "HOLD",
            "reason": "ACCOUNT_TAKEOVER",
            "freeze": False,
        },
        "stop": False,
    },
}

#: The rule of the SESSION_START ruleset (R-1), said in other words. §1.7 shows the
#: text and what it means; the two must compile to the same rule.
R1_RULE = {
    "id": "R-ATO-02",
    "when": {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {
                "any": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                ]
            },
        ]
    },
    "then": {
        "decision": "DECLINE",
        "reason": "ACCOUNT_TAKEOVER",
        "freeze": True,
    },
    "stop": True,
}


def _night0_rules() -> tuple[list[dict], list[dict]]:
    """The rules of Night 0: the ones of SESSION_START and the ones of RULES_UPDATE."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "Night_Watch_Night_0.json"), encoding="utf-8") as fh:
        fixture = json.load(fh)
    start_rules: list[dict] = []
    update_rules: list[dict] = []
    for delivery in fixture["deliveries"]:
        event = delivery.get("event", delivery)
        if event.get("type") == "SESSION_START":
            start_rules = event["config"]["rules"]["rules"]
        elif event.get("type") == "RULES_UPDATE":
            update_rules = event["rules"]["rules"]
    return start_rules, update_rules


def main() -> int:
    failures = 0
    start_rules, update_rules = _night0_rules()

    # The ruleset of SESSION_START: §1.7 shows the text and what it means.
    for rule in start_rules:
        actual = compile_with_local(rule["text"], rule["id"])
        if actual == R1_RULE:
            print(f"PASS  {rule['id']} (the ruleset of SESSION_START)")
        else:
            failures += 1
            print(f"FAIL  {rule['id']} (the ruleset of SESSION_START)")
            print("  expected:", json.dumps(R1_RULE, sort_keys=True))
            print("  actual  :", json.dumps(actual, sort_keys=True))

    # The ruleset of RULES_UPDATE: §1.7 shows what the two rules mean.
    for rule in update_rules:
        rule_id = rule["id"]
        expected = GROUND_TRUTH.get(rule_id)
        if expected is None:
            print(f"SKIP  {rule_id}: no ground truth")
            continue
        actual = compile_with_local(rule["text"], rule_id)
        if actual == expected:
            print(f"PASS  {rule_id}")
        else:
            failures += 1
            print(f"FAIL  {rule_id}")
            print("  expected:", json.dumps(expected, sort_keys=True))
            print("  actual  :", json.dumps(actual, sort_keys=True))
    print(f"\nFAIL: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
