"""The behaviours of the service that Night 0 does not exercise.

Night 0 has one money event and no errors, so it says nothing about idempotency, the
409s, the 400s, holds, analyst verdicts, freezes, internal transfers or the
isolation of two nights. This suite covers them, driving the app in-process.

Standalone script — stdlib plus the app's own modules, no pytest:

    ./.venv/Scripts/python.exe test_behaviour.py

References: §6 how a night is run, §8.2 response schema, §8.4 error responses,
§10.1 money in and money out, §10.2 the decision pipeline, §10.3 HOLD and analyst
capacity, §10.4 analyst verdicts, §10.5 FREEZE.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient  # noqa: E402

import main as service  # noqa: E402

# --- Fixtures --------------------------------------------------------------------


def base_event(seq: int, event_type: str, ts: str, **extra: Any) -> dict[str, Any]:
    """One event with the envelope the service expects."""
    event: dict[str, Any] = {
        "session_id": "S-TEST",
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": ts,
    }
    event.update(extra)
    return event


def session_start(
    session_id: str = "S-TEST",
    *,
    rules: dict[str, Any] | None = None,
    accounts: list[dict[str, Any]] | None = None,
    hold_capacity_per_hour: int = 5,
) -> dict[str, Any]:
    """A SESSION_START that opens a night."""
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": 1500,
            "accounts": accounts
            if accounts is not None
            else [{"account_id": "A-1", "customer_id": "C-1", "balance": 80000}],
            "rules": rules
            if rules is not None
            else {
                "version": "R-T",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


CUSTOMER = {
    "id": "C-1",
    "segment": "SALARIED",
    "age_band": "26-35",
    "account_age_days": 1460,
    "last_active_days": 1,
    "avg_monthly_out": 30000,
    "home_geo": "Dhaka",
}


def transfer(seq: int, amount: int, ts: str, **extra: Any) -> dict[str, Any]:
    """A TRANSFER of a new payee."""
    event = base_event(
        seq,
        "TRANSFER",
        ts,
        customer=dict(CUSTOMER),
        account_id="A-1",
        amount=amount,
        rail="NPSB",
        device_id="D-1",
        geo="Dhaka",
        counterparty={
            "account_id": "X-9",
            "bank": "Eastern Bank",
            "name": "Somebody",
            "first_seen": None,
        },
    )
    event.update(extra)
    return event


# --- The suite -------------------------------------------------------------------


class Suite:
    """A tiny test harness: a name, a check and the failures it collected."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"PASS  {name}")
        else:
            self.failed += 1
            self.failures.append(f"{name}: {detail}")
            print(f"FAIL  {name}")
            if detail:
                print(f"      {detail}")

    def equal(self, name: str, actual: Any, expected: Any) -> None:
        self.check(
            name,
            actual == expected,
            f"expected {expected!r}, got {actual!r}",
        )

    def report(self) -> int:
        print()
        print("=" * 57)
        print(f"PASS: {self.passed}   FAIL: {self.failed}")
        for failure in self.failures:
            print(f"  - {failure}")
        print("=" * 57)
        return 1 if self.failed else 0


def fresh_client() -> TestClient:
    """A client whose service has never seen any session."""
    service._nights.clear()
    return TestClient(service.app)


# --- The tests -------------------------------------------------------------------


def test_validation(suite: Suite) -> None:
    """§8.4 — every error code, and that a 400 changes no state."""
    client = fresh_client()

    response = client.post(
        "/decide", content=b"{not json", headers={"content-type": "application/json"}
    )
    suite.equal("MALFORMED_JSON status", response.status_code, 400)
    suite.equal("MALFORMED_JSON body", response.json(), {"error": "MALFORMED_JSON"})

    response = client.post("/decide", json=["not", "an", "object"])
    suite.equal("MALFORMED_JSON (array) status", response.status_code, 400)

    response = client.post("/decide", json={"session_id": "S-X", "seq": 1})
    suite.equal("MISSING_FIELD status", response.status_code, 400)
    suite.equal("MISSING_FIELD body", response.json(), {"error": "MISSING_FIELD"})

    response = client.post(
        "/decide",
        json={
            "session_id": "S-X",
            "seq": 1,
            "type": "NOT_A_TYPE",
        },
    )
    suite.equal("UNKNOWN_TYPE status", response.status_code, 400)
    suite.equal("UNKNOWN_TYPE body", response.json(), {"error": "UNKNOWN_TYPE"})

    response = client.post(
        "/decide",
        json={
            "session_id": "S-X",
            "seq": 1,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": CUSTOMER,
            "account_id": "A-1",
            "amount": 0,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-9"},
        },
    )
    suite.equal("INVALID_FIELD (amount 0) status", response.status_code, 400)
    suite.equal("INVALID_FIELD (amount 0) body", response.json(), {"error": "INVALID_FIELD"})

    response = client.post(
        "/decide",
        json={
            "session_id": "S-X",
            "seq": 1,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": CUSTOMER,
            "account_id": "A-1",
            "amount": 100,
            "rail": "CARRIER_PIGEON",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-9"},
        },
    )
    suite.equal("INVALID_FIELD (rail) status", response.status_code, 400)

    response = client.post(
        "/decide",
        json={
            "session_id": "S-X",
            "seq": 1,
            "type": "LOGIN",
            "ts": "not a timestamp",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": CUSTOMER,
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": True,
        },
    )
    suite.equal("INVALID_FIELD (timestamp) status", response.status_code, 400)

    # An event of a session that never started.
    response = client.post(
        "/decide",
        json={
            "session_id": "S-NEVER",
            "seq": 2,
            "type": "LOGIN",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "customer": CUSTOMER,
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": True,
        },
    )
    suite.equal("UNKNOWN_SESSION status", response.status_code, 400)
    suite.equal("UNKNOWN_SESSION body", response.json(), {"error": "UNKNOWN_SESSION"})

    # A money event of an account the night does not have.
    client.post("/decide", json=session_start())
    response = client.post(
        "/decide",
        json=transfer(2, 100, "2026-12-10T22:10:00+06:00", account_id="A-999"),
    )
    suite.equal("UNKNOWN_ACCOUNT status", response.status_code, 400)
    suite.equal("UNKNOWN_ACCOUNT body", response.json(), {"error": "UNKNOWN_ACCOUNT"})

    # §8.4: an invalid event changes no state and does not take its seq's turn. The
    # valid event with that seq is still accepted afterwards.
    response = client.post("/decide", json=transfer(2, 100, "2026-12-10T22:10:00+06:00"))
    suite.equal("a 400 takes no turn", response.status_code, 200)


def test_idempotency(suite: Suite) -> None:
    """§6 — a duplicate repeats the first answer; a different payload is a mismatch."""
    client = fresh_client()
    client.post("/decide", json=session_start())
    client.post("/decide", json=transfer(2, 1000, "2026-12-10T22:10:00+06:00"))

    event = transfer(3, 2000, "2026-12-10T22:20:00+06:00")
    first = client.post("/decide", json=event)
    second = client.post("/decide", json=event)
    suite.equal("a duplicate is answered again", second.status_code, 200)
    suite.equal("a duplicate repeats the answer", second.json(), first.json())

    other = transfer(3, 3000, "2026-12-10T22:20:00+06:00")
    response = client.post("/decide", json=other)
    suite.equal("PAYLOAD_MISMATCH status", response.status_code, 409)
    suite.equal("PAYLOAD_MISMATCH body", response.json(), {"error": "PAYLOAD_MISMATCH"})


def test_stale_seq(suite: Suite) -> None:
    """§8.4 — an event that arrives after the night moved past its seq is stale."""
    client = fresh_client()
    client.post("/decide", json=session_start())
    client.post("/decide", json=transfer(2, 1000, "2026-12-10T22:10:00+06:00"))
    client.post("/decide", json=transfer(3, 2000, "2026-12-10T22:20:00+06:00"))

    # seq 4 is missing, so seq 5 gives up after the gap timeout and the night moves
    # on. A late copy of seq 4 is stale.
    client.post("/decide", json=transfer(5, 3000, "2026-12-10T22:40:00+06:00"))
    late = client.post("/decide", json=transfer(4, 2500, "2026-12-10T22:30:00+06:00"))
    suite.equal("STALE_SEQ status", late.status_code, 409)
    suite.equal("STALE_SEQ body", late.json(), {"error": "STALE_SEQ"})


def test_money_in(suite: Suite) -> None:
    """§10.1 step 1 — money coming in is credited and approved, rules or not."""
    client = fresh_client()
    client.post("/decide", json=session_start())
    response = client.post(
        "/decide",
        json=base_event(
            2,
            "SALARY_CREDIT",
            "2026-12-10T23:00:00+06:00",
            customer=dict(CUSTOMER),
            account_id="A-1",
            amount=5000,
            source="ACME Corp",
        ),
    )
    body = response.json()
    suite.equal("money in status", response.status_code, 200)
    suite.equal("money in decision", body["decision"], "APPROVE")
    suite.equal("money in reason_codes", body["reason_codes"], ["NONE"])
    suite.equal("money in matched_rules", body["matched_rules"], [])
    suite.equal("money in balance_after", body["balance_after"], 85000)
    suite.check(
        "money in has an explanation", isinstance(body.get("explanation"), str), repr(body)
    )


def test_insufficient_funds(suite: Suite) -> None:
    """§10.2 step 3 — a debit larger than the available balance is declined."""
    client = fresh_client()
    client.post(
        "/decide",
        json=session_start(
            accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 100}]
        ),
    )
    response = client.post("/decide", json=transfer(2, 500, "2026-12-10T22:10:00+06:00"))
    body = response.json()
    suite.equal("insufficient funds decision", body["decision"], "DECLINE")
    suite.equal("insufficient funds reason", body["reason_codes"], ["INSUFFICIENT_FUNDS"])
    suite.equal("insufficient funds matched_rules", body["matched_rules"], [])
    suite.equal("insufficient funds balance_after", body["balance_after"], 100)


def test_hold_and_verdicts(suite: Suite) -> None:
    """§10.3 and §10.4 — a hold reserves the money; a verdict resolves it."""
    rules = {
        "version": "R-H",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "Hold it for the analysts as mule activity, and keep checking the rest.",
            }
        ],
    }
    client = fresh_client()
    client.post("/decide", json=session_start(rules=rules))

    response = client.post("/decide", json=transfer(2, 30000, "2026-12-10T22:10:00+06:00"))
    body = response.json()
    suite.equal("hold decision", body["decision"], "HOLD")
    suite.equal("hold reason", body["reason_codes"], ["MULE_ACTIVITY"])
    suite.equal("hold matched_rules", body["matched_rules"], ["R-HOLD"])
    suite.equal("a hold reserves the amount", body["balance_after"], 50000)

    # The hold is still open: a LEGIT verdict captures it.
    response = client.post(
        "/decide",
        json=base_event(
            3,
            "ANALYST_VERDICT",
            "2026-12-10T22:30:00+06:00",
            ref_seq=2,
            verdict="LEGIT",
        ),
    )
    suite.equal("a verdict is acked", response.json()["decision"], "ACK")
    night = service._nights["S-TEST"]
    suite.equal("a LEGIT verdict captures the hold", night.state.ledger.balances["A-1"], 50000)

    # A second hold, then a FRAUD verdict: the reserved amount comes back.
    client.post("/decide", json=transfer(4, 10000, "2026-12-10T22:40:00+06:00"))
    suite.equal("the second hold reserves", night.state.ledger.balances["A-1"], 40000)
    client.post(
        "/decide",
        json=base_event(
            5,
            "ANALYST_VERDICT",
            "2026-12-10T22:50:00+06:00",
            ref_seq=4,
            verdict="FRAUD",
        ),
    )
    suite.equal("a FRAUD verdict releases the hold", night.state.ledger.balances["A-1"], 50000)
    suite.check(
        "a FRAUD verdict marks the payee as a fraudster",
        "X-9" in night.state.ledger.confirmed_fraud,
        repr(night.state.ledger.confirmed_fraud),
    )


def test_hold_capacity(suite: Suite) -> None:
    """§10.3 — the analysts take at most hold_capacity_per_hour holds per hour."""
    rules = {
        "version": "R-H",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "Hold it for the analysts as mule activity, and keep checking the rest.",
            }
        ],
    }
    client = fresh_client()
    client.post(
        "/decide",
        json=session_start(
            rules=rules,
            accounts=[
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 100000},
            ],
            hold_capacity_per_hour=1,
        ),
    )

    def transfer_for(seq: int, account: str, ts: str) -> dict[str, Any]:
        event = transfer(seq, 1000, ts, account_id=account)
        event["customer"] = {**CUSTOMER, "id": "C-2" if account == "A-2" else "C-1"}
        return event

    first = client.post("/decide", json=transfer_for(2, "A-1", "2026-12-10T22:10:00+06:00"))
    suite.equal("the first hold of the hour is a hold", first.json()["decision"], "HOLD")

    second = client.post("/decide", json=transfer_for(3, "A-2", "2026-12-10T22:20:00+06:00"))
    body = second.json()
    suite.equal("the second hold becomes an approve", body["decision"], "APPROVE")
    suite.equal("the capacity reason", body["reason_codes"], ["HOLD_CAPACITY_EXCEEDED"])
    suite.equal("the matched rules do not change", body["matched_rules"], ["R-HOLD"])

    # The next hour has its own capacity.
    third = client.post("/decide", json=transfer_for(4, "A-2", "2026-12-10T23:10:00+06:00"))
    suite.equal("the next hour has capacity again", third.json()["decision"], "HOLD")


def test_freeze(suite: Suite) -> None:
    """§10.2 step 6 and §10.5 — a freeze lasts for the rest of the night."""
    rules = {
        "version": "R-F",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-FREEZE",
                "priority": 10,
                "enabled": True,
                "text": (
                    "Decline it as an account takeover and freeze the account "
                    "and don't check any further rules."
                ),
            }
        ],
    }
    client = fresh_client()
    client.post("/decide", json=session_start(rules=rules))

    response = client.post("/decide", json=transfer(2, 1000, "2026-12-10T22:10:00+06:00"))
    body = response.json()
    suite.equal("a freeze decision", body["decision"], "DECLINE")
    suite.equal("a freeze reason", body["reason_codes"], ["ACCOUNT_TAKEOVER"])
    suite.equal(
        "a freeze action",
        body["actions"],
        [{"type": "FREEZE", "account_id": "A-1"}],
    )

    # The next money-out event of the frozen account is declined at step 2.
    response = client.post("/decide", json=transfer(3, 1000, "2026-12-10T22:20:00+06:00"))
    body = response.json()
    suite.equal("a frozen account is declined", body["decision"], "DECLINE")
    suite.equal("a frozen account's reason", body["reason_codes"], ["ACCOUNT_FROZEN"])
    suite.equal("a frozen account has no actions", body["actions"], [])

    # Money coming in is not affected by a freeze.
    response = client.post(
        "/decide",
        json=base_event(
            4,
            "REMITTANCE_IN",
            "2026-12-10T22:30:00+06:00",
            customer=dict(CUSTOMER),
            account_id="A-1",
            amount=700,
            source_country="BD",
        ),
    )
    body = response.json()
    suite.equal("money into a frozen account is approved", body["decision"], "APPROVE")
    # The two declined transfers moved no money, so the balance is still 80000.
    suite.equal("money into a frozen account is credited", body["balance_after"], 80700)


def test_internal_transfer(suite: Suite) -> None:
    """§10.1 — an approved INTERNAL transfer credits the receiving account."""
    client = fresh_client()
    client.post(
        "/decide",
        json=session_start(
            accounts=[
                {"account_id": "A-1", "customer_id": "C-1", "balance": 80000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
            ]
        ),
    )
    event = transfer(2, 5000, "2026-12-10T22:10:00+06:00")
    event["rail"] = "INTERNAL"
    event["counterparty"] = {"account_id": "A-2", "bank": "Byte City Bank", "name": "C-2"}
    response = client.post("/decide", json=event)
    body = response.json()
    suite.equal("an internal transfer is approved", body["decision"], "APPROVE")
    suite.equal("the sender is debited", body["balance_after"], 75000)

    night = service._nights["S-TEST"]
    suite.equal("the receiver is credited", night.state.ledger.balances["A-2"], 5000)

    # An INTERNAL transfer to an account the night does not have is rejected.
    event = transfer(3, 5000, "2026-12-10T22:20:00+06:00")
    event["rail"] = "INTERNAL"
    event["counterparty"] = {"account_id": "A-777", "bank": "Byte City Bank", "name": "X"}
    response = client.post("/decide", json=event)
    suite.equal("an unknown internal receiver is rejected", response.status_code, 400)
    suite.equal("the error code", response.json(), {"error": "UNKNOWN_ACCOUNT"})


def test_isolation(suite: Suite) -> None:
    """§6 — two nights share nothing."""
    client = fresh_client()
    client.post(
        "/decide",
        json=session_start(
            "S-ONE",
            accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 80000}],
        ),
    )
    client.post(
        "/decide",
        json=transfer(2, 1000, "2026-12-10T22:10:00+06:00", session_id="S-ONE"),
    )

    client.post(
        "/decide",
        json=session_start(
            "S-TWO",
            accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 500}],
        ),
    )
    response = client.post(
        "/decide",
        json={
            "session_id": "S-TWO",
            "seq": 2,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "customer": CUSTOMER,
            "account_id": "A-1",
            "amount": 1000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-9", "first_seen": None},
        },
    )
    body = response.json()
    suite.equal(
        "the second night has its own balance",
        body["reason_codes"],
        ["INSUFFICIENT_FUNDS"],
    )
    suite.equal("the first night kept its balance", service._nights["S-ONE"].state.ledger.balances["A-1"], 79000)


def test_rules_update_and_features(suite: Suite) -> None:
    """§1.6 — the facts of the response are the ones the live rules read."""
    rules = {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-ATO-02",
                "priority": 10,
                "enabled": True,
                "text": (
                    "If the customer's SIM was swapped 60 minutes ago or less, and it's a "
                    "transfer to a payee they have never paid before, and on top of both of "
                    "those either the amount is 50000 Taka or more or the account has already "
                    "sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments "
                    "or bill payments) in the 10 minutes before this one, then decline it as "
                    "an account takeover, freeze the account, and don't check any further rules."
                ),
            }
        ],
    }
    client = fresh_client()
    client.post(
        "/decide",
        json=session_start(
            rules=rules,
            accounts=[
                {"account_id": "A-1", "customer_id": "C-1", "balance": 80000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 80000},
            ],
        ),
    )
    client.post(
        "/decide",
        json=base_event(
            2,
            "SIM_SWAP",
            "2026-12-10T22:05:00+06:00",
            customer=dict(CUSTOMER),
        ),
    )
    response = client.post(
        "/decide", json=transfer(3, 60000, "2026-12-10T22:10:00+06:00")
    )
    body = response.json()
    suite.equal("the rule matched", body["matched_rules"], ["R-ATO-02"])
    suite.equal("the decision", body["decision"], "DECLINE")
    suite.equal("the reason", body["reason_codes"], ["ACCOUNT_TAKEOVER"])
    suite.check(
        "the facts hold only what the rule reads",
        set(body["facts"])
        == {"f.mins_since_sim_swap", "counterparty.is_new", "f.out_count_10m"},
        repr(body["facts"]),
    )
    suite.equal("the minutes since the SIM swap", body["facts"]["f.mins_since_sim_swap"], 5)
    suite.equal("the payee is new", body["facts"]["counterparty.is_new"], True)

    # A RULES_UPDATE puts a new ruleset in force; the old one's facts stop being read.
    # The account A-1 is frozen by the rule above, so the new ruleset is shown on
    # another account.
    client.post(
        "/decide",
        json={
            "session_id": "S-TEST",
            "seq": 4,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:20:00+06:00",
            "received_at": "2026-12-10T22:20:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-NEW",
                        "priority": 10,
                        "enabled": True,
                        "text": "Hold it for the analysts as account takeover, and keep checking the rest.",
                    }
                ],
            },
        },
    )
    response = client.post(
        "/decide",
        json=transfer(
            5,
            1000,
            "2026-12-10T22:30:00+06:00",
            account_id="A-2",
            customer={**CUSTOMER, "id": "C-2"},
        ),
    )
    body = response.json()
    suite.equal("the new rule matched", body["matched_rules"], ["R-NEW"])
    suite.equal(
        "the facts follow the live ruleset",
        set(body["facts"]),
        set(),
    )


def test_compilation_failure(suite: Suite) -> None:
    """§1.8 — a ruleset that cannot be compiled is a 422, and takes its turn."""
    client = fresh_client()
    response = client.post(
        "/decide",
        json={
            "session_id": "S-TEST",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 80000}],
                "rules": {"default": {"decision": "SIDEWAYS", "reason": "NONE"}, "rules": []},
            },
        },
    )
    suite.equal("a bad default is a 422", response.status_code, 422)
    suite.equal("the error code", response.json(), {"error": "COMPILATION_FAILED"})

    # The night still exists, with its config and accounts but no rules.
    response = client.post(
        "/decide",
        json=base_event(
            2,
            "SALARY_CREDIT",
            "2026-12-10T22:10:00+06:00",
            customer=dict(CUSTOMER),
            account_id="A-1",
            amount=100,
            source="ACME",
        ),
    )
    suite.equal("the night goes on", response.status_code, 200)


def test_ack_shape(suite: Suite) -> None:
    """§8.2 — a non-money event gets exactly the plain ACK."""
    client = fresh_client()
    client.post("/decide", json=session_start())
    response = client.post(
        "/decide",
        json=base_event(
            2,
            "LOGIN",
            "2026-12-10T22:10:00+06:00",
            customer=dict(CUSTOMER),
            device_id="D-1",
            geo="Dhaka",
            success=True,
        ),
    )
    suite.equal(
        "the plain ACK",
        response.json(),
        {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []},
    )


def test_out_of_order(suite: Suite) -> None:
    """§6.2 — an event that arrives early waits for the missing one, without
    blocking the requests that follow it."""
    client = fresh_client()
    client.post("/decide", json=session_start())

    # seq 2 arrives before seq 1. It waits for its turn and is answered with 200.
    early = client.post(
        "/decide",
        json=base_event(
            2,
            "LOGIN",
            "2026-12-10T22:10:00+06:00",
            customer=dict(CUSTOMER),
            device_id="D-1",
            geo="Dhaka",
            success=True,
        ),
    )
    suite.equal("an early event is answered", early.status_code, 200)
    suite.equal("an early event is an ACK", early.json()["decision"], "ACK")

    # The night answered the events in seq order.
    night = service._nights["S-TEST"]
    suite.equal(
        "the events are answered in seq order",
        [event["seq"] for event in night.state.history.events],
        [1, 2],
    )

    # The gap timeout expires without the missing event: the night moves on, the
    # event that is already there is answered, and a late copy of the missing seq
    # is stale (§8.4).
    response = client.post("/decide", json=transfer(4, 1000, "2026-12-10T22:30:00+06:00"))
    suite.equal("the event after the gap is answered", response.status_code, 200)

    late = client.post("/decide", json=transfer(3, 1000, "2026-12-10T22:20:00+06:00"))
    suite.equal("a late missing seq is stale", late.status_code, 409)
    suite.equal("the stale code", late.json(), {"error": "STALE_SEQ"})


def main() -> int:
    suite = Suite()
    for test in (
        test_validation,
        test_idempotency,
        test_stale_seq,
        test_out_of_order,
        test_money_in,
        test_insufficient_funds,
        test_hold_and_verdicts,
        test_hold_capacity,
        test_freeze,
        test_internal_transfer,
        test_isolation,
        test_rules_update_and_features,
        test_compilation_failure,
        test_ack_shape,
    ):
        print(f"\n--- {test.__name__} ---")
        test(suite)
    return suite.report()


if __name__ == "__main__":
    sys.exit(main())
