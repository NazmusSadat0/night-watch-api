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
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from compiler import CompilationError, compile_ruleset, load_dotenv
from facts import parse_ts
from pipeline import (
    NightState,
    apply_verdict,
    decide_money_event,
    is_money_event,
    is_money_out,
)

#: The API keys of the local .env file, when there is one. The file is optional:
#: on Render there is none, and the environment holds the keys instead.
_DOTENV_VARS = load_dotenv()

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


@dataclass
class CompiledRuleset:
    """A ruleset that has been compiled (§1.1)."""

    #: The compiled rules, in the order the evaluator sorts them into.
    rules: list[dict[str, Any]]
    #: The decision a rule that does not match falls back to.
    default: dict[str, Any]


class Night:
    """One simulated night: its ledger, its rules and its answers.

    The night's events are answered in seq order. An event that arrives early waits
    for its turn; the request that delivered it waits too, but never holds the lock
    while it waits, so the missing event can still arrive and unblock it (§6.2).
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.state = NightState(session_id=session_id)
        #: seq -> the response already given for that seq (§6: a duplicate repeats it).
        self.responses: dict[int, dict[str, Any]] = {}
        #: seq -> the payload seen for that seq, to spot a mismatched duplicate.
        self.payloads: dict[int, str] = {}
        #: seq -> the 400 the night answered with for that seq. A 400 does not take
        #: the seq's turn (§8.4), so it is kept here and not in the seen cache: the
        #: requests that wait for that seq are handed the error from here.
        self.errors: dict[int, tuple[int, str]] = {}
        #: seq -> the event waiting for its turn, when it arrived out of order.
        self.pending: dict[int, dict[str, Any]] = {}
        #: The seq the night expects next.
        self.next_seq: int = 1
        #: Bumped every time the night moves: a new event arrives or a seq is
        #: answered. The gap timeout counts the time the night spends *idle*,
        #: waiting for an event that never comes — not the time it spends
        #: working through the events that did arrive (§6.2).
        self.progress: int = 0
        #: How many events the night is working on right now. Compiling a ruleset
        #: takes seconds, and an event that arrived on time is not late while the
        #: night is busy with the events before it, so the gap timeout only runs
        #: while this is zero.
        self.busy: int = 0
        #: seq -> the task that compiles the ruleset the event carries. The
        #: compilation starts when the event arrives, not when its turn comes, so
        #: a ruleset update is compiled while the night is still working through
        #: the events before it (§6.2).
        self.compiling: dict[int, asyncio.Task] = {}
        #: The condition that keeps one night's decisions in seq order. The lock is
        #: only ever held for the short critical sections; a request that waits for
        #: an earlier seq releases it first, so the earlier seq can be processed.
        self.condition = asyncio.Condition()
        #: Only one drain at a time: the night is answered in seq order.
        self.drain_lock = asyncio.Lock()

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


def _answer_for(night: Night, seq: int) -> Any | None:
    """The answer the night has for `seq`, or None when it has none yet.

    The answer is the response body, or the error envelope of an error answer.
    A 400 does not take the seq's turn, so it is not kept in the seen cache and
    is looked up separately (§8.4).
    """
    stored = night.responses.get(seq)
    if stored is not None:
        if "__error__" in stored:
            status, error_code = stored["__error__"]
            return error_response(status, error_code)
        return stored

    error = night.errors.get(seq)
    if error is not None:
        status, error_code = error
        return error_response(status, error_code)

    return None


# --- The night driver -------------------------------------------------------------


async def _compile(ruleset: dict[str, Any]) -> "CompiledRuleset":
    """Compile a ruleset into the rules and the default (§1.1).

    Raises CompilationError when the ruleset cannot be compiled, which the caller
    answers with 422 (§1.8).

    This talks to the LLM, so it is awaited outside the night's lock: a slow
    provider must not hold up the other events of the night.
    """
    compiled = await compile_ruleset(ruleset)
    rules = compiled.get("rules", [])
    default = compiled.get("default") or {"decision": "APPROVE", "reason": "NONE"}
    return CompiledRuleset(rules=rules, default=default)


def _put_ruleset_in_force(
    night: Night,
    ruleset: dict[str, Any],
    compiled: "CompiledRuleset",
) -> None:
    """Put a compiled ruleset in force. The caller holds the night's lock."""
    night.state.rules = compiled.rules
    night.state.default = compiled.default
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


async def _apply_config(night: Night, config: dict[str, Any]) -> None:
    """Put a session's config in force: the accounts, the capacity and the rules."""
    _apply_accounts(night, config)

    ruleset = config.get("rules")
    if isinstance(ruleset, dict):
        await _apply_ruleset(night, ruleset)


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


def _process(
    night: Night,
    event: dict[str, Any],
    compiled: CompiledRuleset | None = None,
) -> dict[str, Any]:
    """Answer one event that has reached its turn, and record what it did.

    `compiled` is the ruleset the event carries, already compiled outside the lock.
    When the compilation failed it is None and the event is answered with 422.
    """
    event_type = event["type"]

    if event_type == "SESSION_START":
        config = event.get("config") or {}
        if compiled is None:
            # §1.8: the night exists with its config and accounts but no rules.
            # The event still takes its seq's turn.
            _apply_accounts(night, config)
            night.state.record(event)
            return {"__error__": (422, "COMPILATION_FAILED")}
        _apply_accounts(night, config)
        _put_ruleset_in_force(night, config.get("rules") or {}, compiled)
        response = ack_response()

    elif event_type == "RULES_UPDATE":
        if compiled is None:
            # §1.8: the event still takes its seq's turn, and a duplicate of it gets
            # the same 422. The previous ruleset stays in force.
            night.state.record(event)
            return {"__error__": (422, "COMPILATION_FAILED")}
        _put_ruleset_in_force(night, event.get("rules") or {}, compiled)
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
        if not _known_account(night, event):
            # §8.4: the account is checked when the event takes its turn, not when
            # it arrives. An event that arrives early does not know the night's
            # accounts yet — they are only known once SESSION_START has been
            # processed — so checking on arrival would reject a good event.
            night.state.record(event)
            return {"__error__": (400, "UNKNOWN_ACCOUNT")}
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


async def _drain(night: Night) -> None:
    """Answer every event whose turn has come, in seq order.

    The ruleset of an event is compiled outside the night's lock, so a slow
    provider does not hold up the other events of the night. The answers
    themselves are produced under the lock, one after the other, so no two
    requests touch the night's state at the same time. The requests that wait for
    an earlier seq are woken up afterwards.

    Only one drain runs at a time: the night is answered in seq order, and two
    drains would race for the same event.
    """
    async with night.drain_lock:
        while True:
            async with night.condition:
                if night.next_seq not in night.pending:
                    night.condition.notify_all()
                    return
                event = night.pending.pop(night.next_seq)
                # The night is busy with this event now. A request that is waiting
                # for an earlier seq must not mistake this for an idle night and
                # give up on an event that is only late by the night's own work.
                night.progress += 1
                night.busy += 1

            # --- Outside the lock: the LLM may take a moment.
            task = night.compiling.pop(event["seq"], None)
            try:
                if task is not None:
                    compiled = await task
                else:
                    compiled = await _compile_event_ruleset(event)
            finally:
                async with night.condition:
                    night.busy -= 1
                    night.progress += 1
                    night.condition.notify_all()

            async with night.condition:
                response = _process(night, event, compiled)
                if "__error__" in response:
                    status, code = response["__error__"]
                    if status == 400:
                        # §8.4: a 400 changes no state, is not stored in the seen
                        # cache and does not take the seq's turn. The night does not
                        # move past the seq; the error is handed to the requests
                        # that are waiting for it.
                        night.errors[event["seq"]] = (status, code)
                    else:
                        night.responses[event["seq"]] = {"__error__": (status, code)}
                        night.payloads[event["seq"]] = json.dumps(event, sort_keys=True)
                        night.next_seq += 1
                else:
                    _store(night, event, response)
                    night.next_seq += 1
                night.progress += 1
                night.condition.notify_all()


async def _compile_event_ruleset(event: dict[str, Any]) -> CompiledRuleset | None:
    """Compile the ruleset an event carries, if it carries one.

    Returns None when the ruleset could not be compiled, which the event is
    answered with 422 (§1.8).
    """
    ruleset = _event_ruleset(event)
    if ruleset is None:
        return None

    try:
        return await _compile(ruleset)
    except CompilationError:
        return None


def _event_ruleset(event: dict[str, Any]) -> dict[str, Any] | None:
    """The ruleset an event carries, or None when it carries none."""
    event_type = event.get("type")
    if event_type == "SESSION_START":
        ruleset = (event.get("config") or {}).get("rules")
    elif event_type == "RULES_UPDATE":
        ruleset = event.get("rules")
    else:
        return None

    return ruleset if isinstance(ruleset, dict) else None


def _start_compiling(night: Night, event: dict[str, Any]) -> None:
    """Start compiling the event's ruleset now, so it is ready on its turn.

    A ruleset update that arrives while the night is still working through the
    events before it is compiled in the background: the wait is spent anyway,
    and the ruleset is ready when the event's turn comes.
    """
    seq = event.get("seq")
    if not isinstance(seq, int) or seq in night.compiling:
        return
    if _event_ruleset(event) is None:
        return

    async def run() -> CompiledRuleset | None:
        try:
            return await _compile_event_ruleset(event)
        except Exception:  # noqa: BLE001 - a failure here is the local fallback's job
            return None

    night.compiling[seq] = asyncio.ensure_future(run())


async def _skip_missing(night: Night, upto: int) -> None:
    """Give up on the seqs between the night's next seq and `upto`, and drain.

    §6.2: when the gap timeout expires, the night moves on without the event that
    never arrived. A late copy of such an event is stale (§8.4).

    Only the seqs that are really missing are given up on. An event that arrived
    out of order is waiting in `pending`, and it is not late — the night was busy
    with the events before it. Skipping such an event would throw away a delivery
    that did arrive, and answer it with 409 when it was never late at all.
    """
    async with night.condition:
        target = night.next_seq
        while target < upto and target not in night.pending:
            target += 1
        if target > night.next_seq:
            night.next_seq = target
            night.progress += 1
    await _drain(night)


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
        # The session's timing and accounts are known as soon as it starts, not
        # when its event takes its turn. The events that arrive before the
        # session's first event is answered have to wait the right amount of
        # time, so the config is applied here (§6.2).
        _apply_accounts(night, event.get("config") or {})
    else:
        night = _nights.get(session_id)
        if night is None:
            return error_response(400, "UNKNOWN_SESSION")

    # §6.2: how long an event waits for the events that are still missing.
    timeout = night.state.gap_timeout_ms / 1000.0
    payload_key = json.dumps(event, sort_keys=True)

    # The wait for an earlier seq must never hold the lock: the request that
    # delivers the missing seq has to be able to take it. So the night is entered
    # and left around every short critical section, and the wait happens in
    # between.
    async with night.condition:
        # §6: a duplicate delivery repeats the answer given the first time, even if
        # the rules have changed since. The same seq with a different payload is a
        # mismatch.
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

        # The event waits for its turn when it arrives early.
        night.pending[seq] = event
        night.progress += 1
        # A ruleset the event carries is compiled while it waits, so the night is
        # not idle at its turn.
        _start_compiling(night, event)

    # The lock is released: the night is drained outside it, because draining may
    # compile a ruleset, and that talks to the LLM.
    await _drain(night)

    async with night.condition:
        answer = _answer_for(night, seq)
        if answer is not None:
            return answer

    # The night has not reached this event's seq yet. Wait for the missing events,
    # up to the gap timeout (§6.2), without holding the lock: the request that
    # delivers the missing seq has to be able to take it.
    #
    # `condition.wait()` releases the lock while it waits, so the missing seq can be
    # processed while this request sleeps.
    #
    # The timeout counts the time the night spends idle. While the night is working
    # through the events that did arrive — compiling a ruleset, say, which takes
    # seconds — the clock is reset, because the missing event is not late, the
    # night is busy. Only an event that never arrives makes the night idle, and
    # that is what the gap timeout is for.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    seen_progress = night.progress

    async with night.condition:
        while True:
            answer = _answer_for(night, seq)
            if answer is not None:
                return answer

            if night.progress != seen_progress:
                # The night moved: another event arrived, another seq was answered,
                # or the night started working on one. It is busy, not idle, so the
                # timeout starts again.
                seen_progress = night.progress
                deadline = loop.time() + timeout
            elif night.busy:
                # The night is compiling a ruleset. An event that arrived on time
                # is not late because the night is busy with the events before it,
                # so the timeout waits for the night to go idle again.
                deadline = loop.time() + timeout

            remaining = deadline - loop.time()
            if remaining <= 0:
                break

            # Wait in short slices rather than one long wait, so that the
            # progress above is looked at often. `condition.wait()` gives the lock
            # up while it waits, so the missing seq can still be processed.
            try:
                await asyncio.wait_for(
                    night.condition.wait(), timeout=min(remaining, 0.05)
                )
            except asyncio.TimeoutError:
                # Either the slice ended or the gap timeout expired. The loop
                # checks both the answer and the deadline again.
                continue

    # The event still has no answer: the night gives up on the seqs that are
    # missing and lets this event take its turn (§6.2). A late copy of a missing
    # seq is stale (§8.4).
    await _skip_missing(night, seq)

    async with night.condition:
        answer = _answer_for(night, seq)
        if answer is not None:
            return answer

        # The event was dropped in the meantime; the night moved past it.
        night.pending.pop(seq, None)
        night.next_seq = max(night.next_seq, seq + 1)
        night.condition.notify_all()
        return error_response(409, "STALE_SEQ")
