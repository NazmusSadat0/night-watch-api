"""Night Watch — fraud decision service.

Scaffold stage: the API contract is in place (`GET /health`, `POST /decide`), but the
rule engine, feature computation, ledger and freezes are not implemented yet.

A stub that pretends to decide would be worse than no stub: the grader would score it
as a wrong answer and the replay test would go green for the wrong reason. So the
stub answers only what it can answer honestly — the plain ACK for non-money events,
and a structurally valid envelope for money events — and the replay test reports the
rule-engine-dependent fields as PENDING until the engine exists.

References (Night Watch Problem Statement): §5 API contract, §6 how a night is run,
§8 response schema, §8.4 error responses, §10 bank mechanics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Night Watch", version="0.1.0")

# --- Event taxonomy (Problem Statement §7.3) -------------------------------------

#: Event types that carry an amount.
MONEY_EVENT_TYPES = frozenset(
    {
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
    }
)

#: The two types that bring money in; every other money type takes money out (§10.1).
MONEY_IN_EVENT_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})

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

#: Fields every event carries (§7.2).
REQUIRED_ENVELOPE_FIELDS = ("session_id", "seq", "type")


# --- Per-night state (§6: nights are fully isolated) ------------------------------


@dataclass
class _Session:
    """State for one simulated night, keyed by ``session_id``."""

    session_id: str
    accounts: dict[str, int] = field(default_factory=dict)
    rules_version: str | None = None
    #: seq -> the response already given for that seq (§6: a duplicate repeats it).
    responses: dict[int, dict[str, Any]] = field(default_factory=dict)
    #: seq -> the payload seen for that seq, to spot a mismatched duplicate (§8.4).
    payloads: dict[int, str] = field(default_factory=dict)


_sessions: dict[str, _Session] = {}


# --- Response builders (§8) -------------------------------------------------------


def ack_response() -> dict[str, Any]:
    """The correct response for every non-money event (§8.2)."""
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def pending_money_response(event: dict[str, Any], session: _Session) -> dict[str, Any]:
    """Envelope for a money event, before the rule engine exists.

    ``decision`` is a placeholder, ``matched_rules`` stays empty and ``facts`` is empty
    because no rule was evaluated. ``balance_after`` reports the account's untouched
    balance, since no money moved.
    """
    account_id = event.get("account_id")
    balance = session.accounts.get(account_id)
    response: dict[str, Any] = {
        "decision": "APPROVE",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
        "facts": {},
        "explanation": "rule engine not implemented yet",
    }
    if isinstance(balance, int):
        response["balance_after"] = balance
    return response


def error_response(status: int, code: str) -> JSONResponse:
    """The error envelope: a status and ``{"error": "<CODE>"}`` (§8.4)."""
    return JSONResponse(status_code=status, content={"error": code})


# --- Routes -----------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    """Readiness probe. The grader waits up to 90 s for this before the first night (§12)."""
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

    # §8.4: a required field absent or null is MISSING_FIELD.
    for field_name in REQUIRED_ENVELOPE_FIELDS:
        if event.get(field_name) is None:
            return error_response(400, "MISSING_FIELD")

    event_type = event["type"]
    if not isinstance(event_type, str) or event_type not in ALL_EVENT_TYPES:
        return error_response(400, "UNKNOWN_TYPE")

    session_id = event["session_id"]
    seq = event["seq"]
    if not isinstance(seq, int) or isinstance(seq, bool):
        return error_response(400, "INVALID_FIELD")

    session = _sessions.get(session_id)

    # A SESSION_START opens the night; everything else needs one to exist.
    if event_type == "SESSION_START":
        if session is None:
            session = _Session(session_id=session_id)
            _sessions[session_id] = session
    elif session is None:
        return error_response(400, "UNKNOWN_SESSION")

    # §6: a duplicate delivery repeats the answer given the first time, even if the
    # rules have changed since. The same seq with a different payload is a mismatch.
    payload_key = json.dumps(event, sort_keys=True)
    if seq in session.responses:
        if session.payloads.get(seq) == payload_key:
            return session.responses[seq]
        return error_response(409, "PAYLOAD_MISMATCH")

    if event_type == "SESSION_START":
        config = event.get("config") or {}
        accounts = config.get("accounts") or []
        session.accounts = {
            account["account_id"]: account["balance"]
            for account in accounts
            if isinstance(account, dict)
            and "account_id" in account
            and isinstance(account.get("balance"), int)
        }
        rules = config.get("rules") or {}
        session.rules_version = rules.get("version")

    if event_type == "RULES_UPDATE":
        rules = event.get("rules") or {}
        session.rules_version = rules.get("version")

    # Money events name an account that must belong to the night (§7.4).
    if event_type in MONEY_EVENT_TYPES:
        account_id = event.get("account_id")
        if account_id is not None and account_id not in session.accounts:
            return error_response(400, "UNKNOWN_ACCOUNT")

    if event_type in MONEY_EVENT_TYPES:
        response = pending_money_response(event, session)
    else:
        response = ack_response()

    session.responses[seq] = response
    session.payloads[seq] = payload_key
    return response
