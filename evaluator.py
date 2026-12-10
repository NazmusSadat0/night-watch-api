"""The rule engine (Rule Language §1.2, §1.3, §1.4).

Evaluates the live ruleset against one event and reports the decision, the reason, the
matched rule ids and the freeze flag.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from facts import MISSING, event_path

#: The operators of §1.4.
OPERATORS = frozenset(
    {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
)


def _is_number(value: Any) -> bool:
    """JSON numbers. Booleans are not numbers (§1.4)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same_type(a: Any, b: Any) -> bool:
    """True when a and b have the same JSON type, so that they can be compared."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, bool):
        return True
    if isinstance(a, str) != isinstance(b, str):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return True
    if isinstance(a, str) and isinstance(b, str):
        return True
    return type(a) is type(b)


def _normalize(text: str) -> str:
    """NFC normalization and lower-casing, for contains_any (§1.4)."""
    return unicodedata.normalize("NFC", text).lower()


def compare(fact_value: Any, op: str, expected: Any) -> bool:
    """Evaluate one leaf.

    §1.4: for every operator except is_missing, the leaf is false if the fact is
    missing, null, or of a type the operator or value does not accept. This includes
    neq and not_in.
    """
    if op == "is_missing":
        return fact_value is MISSING or fact_value is None

    if fact_value is MISSING or fact_value is None:
        return False

    if op in ("eq", "neq"):
        if not _same_type(fact_value, expected):
            return False
        result = fact_value == expected
        return result if op == "eq" else not result

    if op in ("gt", "gte", "lt", "lte"):
        if not _is_number(fact_value) or not _is_number(expected):
            return False
        if op == "gt":
            return fact_value > expected
        if op == "gte":
            return fact_value >= expected
        if op == "lt":
            return fact_value < expected
        return fact_value <= expected

    if op in ("in", "not_in"):
        if not isinstance(expected, list):
            return False
        # "In in and not_in, an element of a different type never equals the fact."
        found = any(
            _same_type(fact_value, element) and fact_value == element
            for element in expected
        )
        return found if op == "in" else not found

    if op == "contains_any":
        if not isinstance(fact_value, str):
            return False
        if not isinstance(expected, list):
            return False
        haystack = _normalize(fact_value)
        # "the fact contains at least one element as a substring"
        for element in expected:
            if not isinstance(element, str):
                continue
            if _normalize(element) in haystack:
                return True
        return False

    # An operator the language does not define is false, not an error.
    return False


def evaluate_condition(condition: Any, values: dict[str, Any]) -> bool:
    """Evaluate a condition tree.

    §1.3: all is true when every child is true (an empty all is true), any is true
    when at least one child is true (an empty any is false), not is true when the child
    is false.
    """
    if not isinstance(condition, dict):
        return False

    if "all" in condition:
        children = condition.get("all") or []
        return all(evaluate_condition(child, values) for child in children)

    if "any" in condition:
        children = condition.get("any") or []
        return any(evaluate_condition(child, values) for child in children)

    if "not" in condition:
        return not evaluate_condition(condition["not"], values)

    if "fact" in condition:
        keyword = condition["fact"]
        op = condition.get("op")
        expected = condition.get("value")
        if op not in OPERATORS:
            return False
        if keyword in values:
            fact_value = values[keyword]
        else:
            # "Anything the keyword table does not define counts as missing."
            fact_value = MISSING
        return compare(fact_value, op, expected)

    return False


def order_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort enabled rules by priority ascending, ties broken by id ascending.

    §1.2: "Lower is evaluated first. Ties are broken by id in ascending code-point
    order."
    """
    enabled = [rule for rule in rules if rule.get("enabled") is not False]
    return sorted(
        enabled,
        key=lambda rule: (
            rule.get("priority", 0) if isinstance(rule.get("priority"), int) else 0,
            str(rule.get("id", "")),
        ),
    )


class RuleOutcome:
    """The result of running the live ruleset over one event."""

    def __init__(self) -> None:
        self.decision: str | None = None
        self.reason: str | None = None
        self.freeze: bool = False
        self.matched_rules: list[str] = []

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "freeze": self.freeze,
            "matched_rules": list(self.matched_rules),
        }


def evaluate_rules(
    rules: list[dict[str, Any]],
    values: dict[str, Any],
) -> RuleOutcome:
    """Run the ruleset.

    A rule that matches sets the decision and the reason. A later match overrides an
    earlier one, so a rule that says "keep checking the rest" can be overtaken by a
    later rule. A rule that says "don't check any further rules" ends the run.

    `freeze` is sticky: §10.2 step 6 freezes the account when ANY matched DECLINE rule
    asks for it.
    """
    outcome = RuleOutcome()

    for rule in order_rules(rules):
        if not evaluate_condition(rule.get("when"), values):
            continue

        outcome.matched_rules.append(str(rule.get("id", "")))

        then = rule.get("then") or {}
        decision = then.get("decision")
        reason = then.get("reason", "NONE")
        if decision is not None:
            outcome.decision = decision
            outcome.reason = reason
        if then.get("freeze"):
            outcome.freeze = True

        if rule.get("stop"):
            break

    return outcome
