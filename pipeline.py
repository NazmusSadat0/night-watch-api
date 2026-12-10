"""The decision pipeline and the bank's ledger (Problem Statement §10).

Every valid, new money event walks the seven steps of §10.2 in order. The ledger keeps
the balances, the open holds, the frozen accounts and the confirmed fraudsters of one
night.

References: §10.1 money in and money out, §10.2 the decision pipeline, §10.3 HOLD and
analyst capacity, §10.4 analyst verdicts, §10.5 FREEZE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from evaluator import evaluate_rules
from facts import (
    DHAKA,
    MISSING,
    History,
    builtin_facts,
    compute_features,
    event_path,
    facts_read_in_order,
    keywords_read_by,
    parse_ts,
)
from keyword_table import BUILTIN_FACTS

#: The two types that bring money in; every other money type takes money out (§10.1).
MONEY_IN_EVENT_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})

#: The event types that take money out of the customer's account (§10.1).
MONEY_OUT_EVENT_TYPES = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)


def is_money_event(event: dict[str, Any]) -> bool:
    """True when the event carries an amount."""
    return event.get("type") in MONEY_IN_EVENT_TYPES | MONEY_OUT_EVENT_TYPES


def is_money_in(event: dict[str, Any]) -> bool:
    """True when the event brings money in."""
    return event.get("type") in MONEY_IN_EVENT_TYPES


def is_money_out(event: dict[str, Any]) -> bool:
    """True when the event takes money out."""
    return event.get("type") in MONEY_OUT_EVENT_TYPES


# --- Ledger ----------------------------------------------------------------------


@dataclass
class Hold:
    """An open hold: the amount reserved from an account (§10.1)."""

    seq: int
    account_id: str
    amount: int
    ts: datetime
    event_type: str
    #: For an INTERNAL transfer, the account that gets the money if the hold is LEGIT.
    internal_receiver: str | None = None
    resolved: bool = False


@dataclass
class Ledger:
    """The bank's state for one night (§10)."""

    #: account_id -> available balance. The available balance is what is left after
    #: every approved debit, every reserved hold and every credit so far (§10.1).
    balances: dict[str, int] = field(default_factory=dict)
    #: account_id -> the customer who owns it.
    customers: dict[str, str] = field(default_factory=dict)
    #: Frozen accounts. A freeze lasts for the rest of the night (§10.5).
    frozen: set[str] = field(default_factory=set)
    #: Payees the analysts confirmed as fraudsters (§10.4).
    confirmed_fraud: set[str] = field(default_factory=set)
    #: seq -> the open hold of that seq.
    holds: dict[int, Hold] = field(default_factory=dict)
    #: (Dhaka hour) -> the holds the analysts have already taken in that hour.
    holds_by_hour: dict[int, int] = field(default_factory=dict)

    def available(self, account_id: str) -> int | None:
        """The available balance of an account, or None when it is not the bank's."""
        return self.balances.get(account_id)

    def is_frozen(self, account_id: str) -> bool:
        return account_id in self.frozen


# --- Facts for the response ------------------------------------------------------


def _facts_for_response(
    rules: list[dict[str, Any]],
    values: dict[str, Any],
) -> dict[str, Any]:
    """The facts an enabled rule reads, with null for a missing value (§8.2).

    Only built-in facts and features are echoed; event fields never are. The facts
    come in the order the rules mention them, so the explanation and the response
    read the same way.
    """
    read = facts_read_in_order(rules)
    echo: dict[str, Any] = {}
    for keyword in read:
        value = values.get(keyword, MISSING)
        echo[keyword] = None if value is MISSING else value
    return echo


def build_values(
    event: dict[str, Any],
    ledger: Ledger,
    history: History,
    beneficiary_adds: list[dict[str, Any]],
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Every fact and feature the live rules can read, for one event.

    §1.6 item 6: features are only computed for events that reach the rule engine.
    """
    account_id = event.get("account_id")
    balance = ledger.available(account_id) if isinstance(account_id, str) else None

    values: dict[str, Any] = dict(
        builtin_facts(
            event,
            balance=balance,
            confirmed_fraud_payees=frozenset(ledger.confirmed_fraud),
            beneficiary_adds=beneficiary_adds,
        )
    )

    read = keywords_read_by(rules)

    # The event fields the rules read. A path that is absent or null is missing.
    for keyword in read:
        if not keyword.startswith("event."):
            continue
        value = event_path(event, keyword)
        if value is not MISSING:
            values[keyword] = value

    wanted = {keyword for keyword in read if keyword.startswith("f.")}
    values.update(compute_features(wanted, event, history))
    return values


# --- The pipeline ----------------------------------------------------------------


@dataclass
class Decision:
    """The outcome of the pipeline for one money event."""

    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    actions: list[dict[str, Any]]
    facts: dict[str, Any]
    explanation: str
    balance_after: int | None = None
    #: The rule id that asked for a freeze, if any (§10.2 step 6).
    freeze: bool = False


def _render_value(value: Any) -> str:
    """Render a fact's value as JSON, so a boolean reads `true`, not `True`.

    §8.2: the explanation is a human-readable line, not a scored field, but it
    speaks the same language as the rest of the response, so the values are written
    the way JSON writes them.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any],
    note: str = "",
) -> str:
    """A human-readable explanation of the decision (§8.2). It is not scored."""
    head = f"{decision} by {', '.join(matched_rules)}" if matched_rules else decision
    if reason_codes and reason_codes != ["NONE"]:
        head = f"{head} ({', '.join(reason_codes)})"

    if facts:
        rendered = ", ".join(
            f"{key}={_render_value(value)}" for key, value in facts.items()
        )
        head = f"{head}; facts: {rendered}."

    if note:
        head = f"{head} {note}"
    return head


def decide_money_event(
    event: dict[str, Any],
    ledger: Ledger,
    history: History,
    beneficiary_adds: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    default: dict[str, Any],
    hold_capacity_per_hour: int,
) -> Decision:
    """Run the seven steps of §10.2 over one money event.

    The steps are applied to the ledger as they are decided, so that step 7 can set
    the balance and the hold.
    """
    account_id = event.get("account_id")
    amount = event.get("amount")
    if not isinstance(amount, int) or isinstance(amount, bool):
        amount = 0
    event_type = event.get("type", "")

    # --- Step 1: money coming in. Credit the amount; respond APPROVE with ["NONE"].
    if is_money_in(event):
        if isinstance(account_id, str) and account_id in ledger.balances:
            ledger.balances[account_id] += amount
        balance_after = ledger.available(account_id) if isinstance(account_id, str) else None
        return Decision(
            decision="APPROVE",
            reason_codes=["NONE"],
            matched_rules=[],
            actions=[],
            facts={},
            explanation=_explanation(
                "APPROVE", ["NONE"], [], {}, f"Credited {amount} to {account_id}."
            ),
            balance_after=balance_after,
        )

    # --- Step 2: frozen account.
    if isinstance(account_id, str) and ledger.is_frozen(account_id):
        balance_after = ledger.available(account_id)
        return Decision(
            decision="DECLINE",
            reason_codes=["ACCOUNT_FROZEN"],
            matched_rules=[],
            actions=[],
            facts={},
            explanation=_explanation(
                "DECLINE", ["ACCOUNT_FROZEN"], [], {}, f"{account_id} is frozen."
            ),
            balance_after=balance_after,
        )

    # --- Step 3: funds.
    balance = ledger.available(account_id) if isinstance(account_id, str) else None
    if balance is not None and balance < amount:
        return Decision(
            decision="DECLINE",
            reason_codes=["INSUFFICIENT_FUNDS"],
            matched_rules=[],
            actions=[],
            facts={},
            explanation=_explanation(
                "DECLINE",
                ["INSUFFICIENT_FUNDS"],
                [],
                {},
                f"The available balance {balance} is lower than {amount}.",
            ),
            balance_after=balance,
        )

    # --- Step 4: rule engine.
    values = build_values(event, ledger, history, beneficiary_adds, rules)
    outcome = evaluate_rules(rules, values)
    facts = _facts_for_response(rules, values)

    decision = outcome.decision or default.get("decision", "APPROVE")
    reason = outcome.reason or default.get("reason", "NONE")
    reason_codes = [reason] if reason else ["NONE"]

    # --- Step 5: hold capacity.
    if decision == "HOLD":
        ts = parse_ts(event.get("ts"))
        hour = ts.astimezone(DHAKA).hour if ts else None
        used = ledger.holds_by_hour.get(hour, 0) if hour is not None else 0
        if used >= hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]

    # --- Step 6: freeze.
    actions: list[dict[str, Any]] = []
    if decision == "DECLINE" and outcome.freeze and isinstance(account_id, str):
        actions.append({"type": "FREEZE", "account_id": account_id})
        ledger.frozen.add(account_id)

    # --- Step 7: apply and store.
    balance_after = ledger.available(account_id) if isinstance(account_id, str) else None
    if decision == "APPROVE":
        if isinstance(account_id, str) and account_id in ledger.balances:
            ledger.balances[account_id] -= amount
        balance_after = ledger.available(account_id)
        receiver = _internal_receiver(event)
        if receiver and receiver in ledger.balances:
            ledger.balances[receiver] += amount
    elif decision == "HOLD":
        if isinstance(account_id, str) and account_id in ledger.balances:
            ledger.balances[account_id] -= amount
        balance_after = ledger.available(account_id)
        ts = parse_ts(event.get("ts"))
        if ts is not None:
            hour = ts.astimezone(DHAKA).hour
            ledger.holds_by_hour[hour] = ledger.holds_by_hour.get(hour, 0) + 1
        ledger.holds[event["seq"]] = Hold(
            seq=event["seq"],
            account_id=account_id if isinstance(account_id, str) else "",
            amount=amount,
            ts=ts,
            event_type=event_type,
            internal_receiver=_internal_receiver(event),
        )

    return Decision(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=list(outcome.matched_rules),
        actions=actions,
        facts=facts,
        explanation=_explanation(
            decision, reason_codes, outcome.matched_rules, facts
        ),
        balance_after=balance_after,
        freeze=bool(actions),
    )


def _internal_receiver(event: dict[str, Any]) -> str | None:
    """The A- account an INTERNAL transfer pays, when it names one."""
    if event.get("type") != "TRANSFER" or event.get("rail") != "INTERNAL":
        return None
    counterparty = event_path(event, "event.counterparty.account_id")
    if counterparty is MISSING or not isinstance(counterparty, str):
        return None
    return counterparty


# --- Analyst verdicts (§10.4) ----------------------------------------------------


def apply_verdict(
    ledger: Ledger,
    ref_seq: int,
    verdict: str,
    referenced: dict[str, Any] | None,
) -> None:
    """Apply an ANALYST_VERDICT to the night (§10.4).

    `referenced` is the event the verdict names by ref_seq, when the night has it.

    A FRAUD verdict on a TRANSFER also marks the payee as a fraudster, whatever was
    decided about that transfer. A repeated verdict changes nothing more.
    """
    # The payee is told to be a fraudster by a FRAUD verdict on a transfer. The
    # transfer is the one the verdict names, not the verdict itself.
    if verdict == "FRAUD" and referenced is not None:
        if referenced.get("type") == "TRANSFER":
            payee = event_path(referenced, "event.counterparty.account_id")
            if payee is not MISSING and isinstance(payee, str):
                ledger.confirmed_fraud.add(payee)

    hold = ledger.holds.get(ref_seq)
    if hold is None or hold.resolved:
        # The event was not a HOLD, was already resolved, or was never processed.
        return

    hold.resolved = True

    if verdict == "FRAUD":
        # The reserved amount returns to the sender.
        if hold.account_id in ledger.balances:
            ledger.balances[hold.account_id] += hold.amount
        return

    if verdict == "LEGIT":
        # The reservation becomes a final debit; an INTERNAL transfer credits the
        # receiving account.
        if hold.internal_receiver and hold.internal_receiver in ledger.balances:
            ledger.balances[hold.internal_receiver] += hold.amount


# --- Session state ---------------------------------------------------------------


@dataclass
class NightState:
    """Everything one night needs (Problem Statement §6: nights are fully isolated)."""

    session_id: str
    ledger: Ledger = field(default_factory=Ledger)
    #: The rules in force, compiled.
    rules: list[dict[str, Any]] = field(default_factory=list)
    default: dict[str, Any] = field(default_factory=lambda: {"decision": "APPROVE", "reason": "NONE"})
    rules_version: str | None = None
    #: The events already processed, in seq order (§1.6 item 1).
    history: History = field(default_factory=lambda: History(events=[]))
    #: The BENEFICIARY_ADD events of the night.
    beneficiary_adds: list[dict[str, Any]] = field(default_factory=list)
    #: seq -> the event of that seq, so a verdict can find the event it names.
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    hold_capacity_per_hour: int = 0
    gap_timeout_ms: int = 1500

    def record(self, event: dict[str, Any]) -> None:
        """Add an event to the night's history (§1.6 item 1)."""
        self.history.events.append(event)
        seq = event.get("seq")
        if isinstance(seq, int):
            self.events_by_seq[seq] = event
        if event.get("type") == "BENEFICIARY_ADD":
            self.beneficiary_adds.append(event)
