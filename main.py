"""Night Watch — fraud decision service.

The service answers one event with one response (Problem Statement §5). It keeps the
state of every simulated night separately (§6: nights are fully isolated) and runs the
decision pipeline of §10 over the money events.

The rule engine lives in three modules:

* `compiler.py` turns the English of a ruleset into compiled rules (§1.1, §1.7),
* `facts.py` computes the built-in facts and the features (§1.5, §1.6, §2),
* `evaluator.py` runs the compiled rules against one event (§1.2, §1.3, §1.4).

References: §5 API contract, §6 how a night is run, §6.2 timing, §7 request schema,
§8 response schema, §8.4 error responses, §10 bank mechanics, §11 scoring.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from compiler import CompilationError, compile_ruleset
from facts import parse_ts
from pipeline import (
    NightState,
    apply_verdict,
    decide_money_event,
    is_money_event,
    is_money_out,
)

app = FastAPI(title="Night Watch", version="1.0.0")

# --- Event taxonomy (Problem Statement §7.3) -------------------------------------

#: The event types that take money out of the customer's account (§10.1).
MONEY_OUT_EVENT_TYPES = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)

#: The event types that bring money into the customer's account (§10.1).
MONEY_IN_EVENT_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})

#: Every event type that carries an amount.
MONEY_EVENT_TYPES = MONEY_OUT_EVENT_TYPES | MONEY_IN_EVENT_TYPES

#: Every event type the service accepts.
ALL_EVENT_TYPES = MONEY_EVENT_TYPES | frozenset(
    {
        "SESSION_START",
        "SESSION_END",
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "RULES_UPDATE",
        "ANALYST_VERDICT",
    }
)

#: The rails a transfer may travel by (§7.4).
RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})

#: The entry modes a card transaction may have (§7.4).
ENTRY_MODES = frozenset({"ONLINE", "POS"})

#: The verdicts an analyst may give (§7.4).
VERDICTS = frozenset({"FRAUD", "LEGIT"})

#: Fields every event carries (§7.2).
REQUIRED_ENVELOPE_FIELDS = ("session_id", "seq", "type")


# --- Validation (§8.4) ------------------------------------------------------------


def _is_int(value: Any) -> bool:
    """True for a JSON integer. Booleans are not integers."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str(value: Any) -> bool:
    return isinstance(value, str)


def validate_event(event: dict[str, Any]) -> str | None:
    """The error code of the event, or None when it is fine (§8.4).

    "Each invalid test event has exactly one problem", so the checks run in a fixed
    order and the first failure wins.
    """
    for field_name in REQUIRED_ENVELOPE_FIELDS:
        if event.get(field_name) is None:
            return "MISSING_FIELD"

    if not _is_str(event.get("session_id")):
        return "INVALID_FIELD"
    if not _is_int(event.get("seq")):
        return "INVALID_FIELD"

    event_type = event.get("type")
    if not _is_str(event_type):
        return "INVALID_FIELD"
    if event_type not in ALL_EVENT_TYPES:
        return "UNKNOWN_TYPE"

    # A timestamp is YYYY-MM-DDTHH:MM:SS+06:00 (§7.2).
    for stamp in ("ts", "received_at"):
        value = event.get(stamp)
        if value is None:
            continue
        if not _is_str(value) or parse_ts(value) is None:
            return "INVALID_FIELD"

    if event_type in MONEY_EVENT_TYPES:
        amount = event.get("amount")
        if amount is None:
            return "MISSING_FIELD"
        if not _is_int(amount) or amount <= 0:
            return "INVALID_FIELD"
        if event.get("account_id") is None:
            return "MISSING_FIELD"
        if not _is_str(event.get("account_id")):
            return "INVALID_FIELD"

    if event_type == "TRANSFER":
        if event.get("rail") is None:
            return "MISSING_FIELD"
        if not _is_str(event.get("rail")) or event["rail"] not in RAILS:
            return "INVALID_FIELD"
        if event.get("counterparty") is None:
            return "MISSING_FIELD"
        if not isinstance(event["counterparty"], dict):
            return "INVALID_FIELD"
        if event["counterparty"].get("account_id") is None:
            return "MISSING_FIELD"

    if event_type == "CARD_TXN":
        if event.get("card_id") is None:
            return "MISSING_FIELD"
        if not _is_str(event.get("card_id")):
            return "INVALID_FIELD"
        entry_mode = event.get("entry_mode")
        if entry_mode is None:
            return "MISSING_FIELD"
        if not _is_str(entry_mode) or entry_mode not in ENTRY_MODES:
            return "INVALID_FIELD"

    if event_type == "LOGIN":
        if event.get("success") is None:
            return "MISSING_FIELD"
        if not isinstance(event["success"], bool):
            return "INVALID_FIELD"

    if event_type == "ANALYST_VERDICT":
        if event.get("ref_seq") is None:
            return "MISSING_FIELD"
        if not _is_int(event.get("ref_seq")):
            return "INVALID_FIELD"
        verdict = event.get("verdict")
        if verdict is None:
            return "MISSING_FIELD"
        if not _is_str(verdict) or verdict not in VERDICTS:
            return "INVALID_FIELD"

    if event_type == "SESSION_START":
        config = event.get("config")
        if config is None:
            return "MISSING_FIELD"
        if not isinstance(config, dict):
            return "INVALID_FIELD"
        accounts = config.get("accounts")
        if accounts is None:
            return "MISSING_FIELD"
        if not isinstance(accounts, list):
            return "INVALID_FIELD"

    if event_type == "RULES_UPDATE":
        rules = event.get("rules")
        if rules is None:
            return "MISSING_FIELD"
        if not isinstance(rules, dict):
            return "INVALID_FIELD"

    return None


# --- Per-night state (§6: nights are fully isolated) ------------------------------


class Night:
    """One simulated night: its ledger, its rules and its answers.

    The night's events are answered in seq order. An event that arrives early waits
    for its turn; the request that delivered it waits too, but never blocks the
    requests that follow it, so a later event can still arrive and unblock it.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.state = NightState(session_id=session_id)
        #: seq -> the response already given for that seq (§6: a duplicate repeats it).
        self.responses: dict[int, dict[str, Any]] = {}
        #: seq -> the payload seen for that seq, to spot a mismatched duplicate.
        self.payloads: dict[int, str] = {}
        #: seq -> the event waiting for its turn, when it arrived out of order.
        self.pending: dict[int, dict[str, Any]] = {}
        #: seq -> the future waiting for that seq's answer.
        self.futures: dict[int, asyncio.Future[Any]] = {}
        #: The seq the night expects next.
        self.next_seq: int = 1
        #: The lock that keeps one night's decisions in seq order.
        self.lock = asyncio.Lock()

    def account_ids(self) -> set[str]:
        return set(self.state.ledger.balances)


_nights: dict[str, Night] = {}


# --- Response builders (§8) -------------------------------------------------------


def ack_response() -> dict[str, Any]:
    """The correct response for every non-money event (§8.2)."""
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def error_response(status: int, code: str) -> JSONResponse:
    """The error envelope: a status and ``{"error": "<CODE>"}`` (§8.4)."""
    return JSONResponse(status_code=status, content={"error": code})


# --- The night driver -------------------------------------------------------------


def _compile(ruleset: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile a ruleset into the rules and the default (§1.1).

    Raises CompilationError when the ruleset cannot be compiled, which the caller
    answers with 422 (§1.8).
    """
    compiled = compile_ruleset(ruleset)
    rules = compiled.get("rules", [])
    default = compiled.get("default") or {"decision": "APPROVE", "reason": "NONE"}
    return rules, default


def _apply_ruleset(night: Night, ruleset: dict[str, Any]) -> None:
    """Compile a ruleset and put it in force."""
    rules, default = _compile(ruleset)
    night.state.rules = rules
    night.state.default = default
    night.state.rules_version = ruleset.get("version")


def _apply_accounts(night: Night, config: dict[str, Any]) -> None:
    """Put the accounts and the capacity of a session in force."""
    ledger = night.state.ledger
    for account in config.get("accounts") or []:
        if not isinstance(account, dict):
            continue
        account_id = account.get("account_id")
        balance = account.get("balance")
        if not _is_str(account_id) or not _is_int(balance):
            continue
        ledger.balances[account_id] = balance
        customer_id = account.get("customer_id")
        if _is_str(customer_id):
            ledger.customers[account_id] = customer_id

    capacity = config.get("hold_capacity_per_hour")
    if _is_int(capacity):
        night.state.hold_capacity_per_hour = capacity
    gap_timeout = config.get("gap_timeout_ms")
    if _is_int(gap_timeout):
        night.state.gap_timeout_ms = gap_timeout


def _apply_config(night: Night, config: dict[str, Any]) -> None:
    """Put a session's config in force: the accounts, the capacity and the rules."""
    _apply_accounts(night, config)

    ruleset = config.get("rules")
    if isinstance(ruleset, dict):
        _apply_ruleset(night, ruleset)


def _known_account(night: Night, event: dict[str, Any]) -> bool:
    """True when the event names an account of the night (§8.4).

    A money event's account_id, and the counterparty.account_id of an INTERNAL
    transfer, must be in config.accounts.
    """
    account_id = event.get("account_id")
    if not _is_str(account_id) or account_id not in night.account_ids():
        return False
    if event.get("type") == "TRANSFER" and event.get("rail") == "INTERNAL":
        counterparty = event.get("counterparty")
        if isinstance(counterparty, dict):
            receiver = counterparty.get("account_id")
            if not _is_str(receiver) or receiver not in night.account_ids():
                return False
    return True


def _process(night: Night, event: dict[str, Any]) -> dict[str, Any]:
    """Answer one event that has reached its turn, and record what it did."""
    event_type = event["type"]

    if event_type == "SESSION_START":
        try:
            _apply_config(night, event.get("config") or {})
        except CompilationError:
            # §1.8: the night exists with its config and accounts but no rules.
            # The event still takes its seq's turn.
            _apply_accounts(night, event.get("config") or {})
            night.state.record(event)
            return {"__error__": (422, "COMPILATION_FAILED")}
        response = ack_response()

    elif event_type == "RULES_UPDATE":
        try:
            _apply_ruleset(night, event.get("rules") or {})
        except CompilationError:
            # §1.8: the event still takes its seq's turn, and a duplicate of it gets
            # the same 422. The previous ruleset stays in force.
            night.state.record(event)
            return {"__error__": (422, "COMPILATION_FAILED")}
        response = ack_response()

    elif event_type == "ANALYST_VERDICT":
        ref_seq = event.get("ref_seq")
        apply_verdict(
            night.state.ledger,
            ref_seq if isinstance(ref_seq, int) else -1,
            event.get("verdict", ""),
            night.state.events_by_seq.get(ref_seq) if isinstance(ref_seq, int) else None,
        )
        response = ack_response()

    elif is_money_event(event):
        decision = decide_money_event(
            event,
            night.state.ledger,
            night.state.history,
            night.state.beneficiary_adds,
            night.state.rules,
            night.state.default,
            night.state.hold_capacity_per_hour,
        )
        response = {
            "decision": decision.decision,
            "reason_codes": decision.reason_codes,
            "matched_rules": decision.matched_rules,
            "actions": decision.actions,
            "facts": decision.facts,
            "explanation": decision.explanation,
        }
        if decision.balance_after is not None:
            response["balance_after"] = decision.balance_after

    else:
        response = ack_response()

    night.state.record(event)
    return response


def _store(night: Night, event: dict[str, Any], response: dict[str, Any]) -> None:
    """Store the answer under the event's seq, so a duplicate repeats it (§6)."""
    seq = event["seq"]
    night.responses[seq] = response
    night.payloads[seq] = json.dumps(event, sort_keys=True)


def _resolve(night: Night, seq: int, result: Any) -> None:
    """Hand a seq's answer to the request that is waiting for it."""
    future = night.futures.pop(seq, None)
    if future is not None and not future.done():
        future.set_result(result)


def _drain(night: Night) -> None:
    """Answer every event whose turn has come, in seq order."""
    while night.next_seq in night.pending:
        event = night.pending.pop(night.next_seq)
        response = _process(night, event)
        if "__error__" in response:
            status, code = response["__error__"]
            night.responses[event["seq"]] = {"__error__": (status, code)}
            night.payloads[event["seq"]] = json.dumps(event, sort_keys=True)
            _resolve(night, event["seq"], error_response(status, code))
        else:
            _store(night, event, response)
            _resolve(night, event["seq"], response)
        night.next_seq += 1


# --- Routes -----------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    """Readiness probe. The grader waits up to 90 s for this before the first night."""
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> Any:
    """Receive one event and return one response (§5)."""
    raw = await request.body()

    try:
        event = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return error_response(400, "MALFORMED_JSON")

    if not isinstance(event, dict):
        return error_response(400, "MALFORMED_JSON")

    code = validate_event(event)
    if code is not None:
        # §8.4: an invalid event changes no state, is not stored and does not take
        # its seq's turn.
        return error_response(400, code)

    session_id = event["session_id"]
    seq = event["seq"]
    event_type = event["type"]

    if event_type == "SESSION_START":
        night = _nights.get(session_id)
        if night is None:
            night = Night(session_id)
            _nights[session_id] = night
    else:
        night = _nights.get(session_id)
        if night is None:
            return error_response(400, "UNKNOWN_SESSION")

    async with night.lock:
        # §6: a duplicate delivery repeats the answer given the first time, even if
        # the rules have changed since. The same seq with a different payload is a
        # mismatch.
        payload_key = json.dumps(event, sort_keys=True)
        if seq in night.responses:
            if night.payloads.get(seq) == payload_key:
                stored = night.responses[seq]
                if "__error__" in stored:
                    status, error_code = stored["__error__"]
                    return error_response(status, error_code)
                return stored
            return error_response(409, "PAYLOAD_MISMATCH")

        if seq < night.next_seq:
            # The night already moved past this seq without it (§8.4).
            return error_response(409, "STALE_SEQ")

        if event_type != "SESSION_START" and is_money_event(event):
            if not _known_account(night, event):
                return error_response(400, "UNKNOWN_ACCOUNT")

        # The event waits for its turn when it arrives early. The request that
        # delivered it waits for the answer, but the lock is released, so the events
        # that are still missing can arrive and unblock it.
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        night.pending[seq] = event
        night.futures[seq] = future
        _drain(night)

        if future.done():
            return future.result()

    # The night has not reached this event's seq yet. Wait for the missing events,
    # up to the gap timeout (§6.2).
    timeout = night.state.gap_timeout_ms / 1000.0
    try:
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        pass

    async with night.lock:
        if seq in night.responses:
            stored = night.responses[seq]
            if "__error__" in stored:
                status, error_code = stored["__error__"]
                return error_response(status, error_code)
            return stored
        # The gap timed out and this event's turn never came. The night gives up on
        # the seq: a late copy of it is stale (§8.4).
        night.futures.pop(seq, None)
        night.pending.pop(seq, None)
        night.next_seq = max(night.next_seq, seq + 1)
        return error_response(409, "STALE_SEQ")
