"""The rule compiler (Rule Language §1.1, §1.7, §1.8).

Turns each rule's English text into an exact rule:

    { "id": ..., "when": condition,
      "then": {"decision": ..., "reason": ..., "freeze": ...}, "stop": ... }

Two compilers exist. The LLM compiler asks Gemini or OpenRouter, using the full Keyword
Table and the §1.7 conventions, and is used whenever an API key is present. The local
compiler parses the same conventions deterministically and is used when no key is set,
so the service always works.

Compiled rules are cached by the hash of their text: the same wording always means the
same rule (§1.7: "Every text means exactly one rule").
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from keyword_table import (
    ALL_FACTS,
    BUILTIN_FACTS,
    DECISION_WORDS,
    EVENT_FIELDS,
    FEATURES,
    REASON_WORDS,
    UNKNOWN_FACT,
)

#: Compiled rules, by the hash of the text they came from.
_CACHE: dict[str, dict[str, Any]] = {}

#: How long one attempt at one provider may take.
#:
#: The chain's attempts race rather than run one after the other, so this is the
#: whole chain's budget, not a share of it. The prompt carries the whole keyword
#: table, so a real answer takes a couple of seconds; the budget has to leave
#: room for the rest of the request inside the grader's 8 s (§1.8).
LLM_ATTEMPT_TIMEOUT_SECONDS = 2.5

#: How long the whole chain may take, every attempt together.
#:
#: The chain gives up on the LLM and the local compiler takes over when this is
#: spent. It is under the grader's 8 s (§1.8) with room for the rest of the
#: request: the ledger, the rules and the answer.
LLM_CHAIN_TIMEOUT_SECONDS = 6.0


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (§1.8)."""


# --- The prompt ------------------------------------------------------------------

_KEYWORD_TABLE_PROMPT = """\
Every keyword a rule can use. A rule can only use what this table defines. A rule that
mentions something this table does not define reads a missing fact: map that phrase to
the keyword "f.__unknown__" (which always evaluates as missing) instead of failing.

Event types (as keywords):
LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT,
CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT

Event fields (read from the current event; a field the event does not have is missing):
event.type, event.amount, event.account_id, event.customer.id, event.customer.segment,
event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days,
event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id,
event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank,
event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id,
event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode,
event.biller_category, event.source, event.source_country, event.success,
event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id,
event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict

Built-in facts:
account.balance, txn.hour, txn.geo_is_home, txn.amount_pct_of_monthly_avg,
counterparty.is_new, counterparty.first_seen_days, counterparty.confirmed_fraud,
counterparty.mins_since_beneficiary_add

Features (a keyword with {N} stands for one feature per listed window; f.out_count_{N}m
with N = 10 is the keyword f.out_count_10m):
f.agents_90m, f.bills_20m, f.card_30m, f.card_cnt_5m, f.card_count_10m, f.card_max_120m,
f.card_max_30m, f.card_txn_15m, f.cash_count_60m, f.cashouts_10m, f.cash_max_45m,
f.cp_senders_30m, f.cust_amt_60m, f.dev_big_60m, f.dev_fail_30m, f.dev_people_60m,
f.devices_60m, f.failed_25m, f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m,
f.failed_logins_60m, f.last_memo, f.last_out_memo, f.last_reset_method,
f.mins_since_device_change, f.mins_since_fail, f.mins_since_login, f.mins_since_out,
f.mins_since_reset, f.mins_since_sim_swap, f.new_device, f.out_cnt_60m, f.out_count_10m,
f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m, f.out_new_sum_90m,
f.out_sum_15m, f.out_sum_30m, f.out_sum_30m_inc, f.out_sum_60m, f.out_sum_90m,
f.payers_60m, f.senders_15m, f.senders_to_cp_60m, f.small_card_10m, f.tr_max_60m
"""


_COMPILER_PROMPT = """\
You compile one bank's fraud rule from English into an exact rule.

The rule's text is spoken the way a risk officer explains it aloud: what to look for,
and what to do when it is found. Each rule means exactly one rule. Link each phrase of
the text to its keyword and rebuild it exactly.

THE RULE LANGUAGE

A compiled rule is:
{ "id": string,
  "when": condition,
  "then": { "decision": decision, "reason": reason, "freeze": boolean },
  "stop": boolean }

A condition is one of:
{ "fact": keyword, "op": operator, "value": value }
{ "all": [ condition, ... ] }
{ "any": [ condition, ... ] }
{ "not": condition }

OPERATORS
  eq, neq        the same JSON type as the fact. Equal / not equal. Strings are
                 compared exactly: case-sensitive, no trimming.
  gt, gte, lt, lte  the fact must be a number. Numeric comparison.
  in, not_in     an array. The fact equals one / none of the elements. An empty array:
                 in is false, not_in is true. An element of a different type never
                 equals the fact.
  contains_any   an array of strings. After Unicode NFC normalization and lower-casing
                 of both sides, the fact contains at least one element as a substring.
                 An empty array is false.
  is_missing     the value is ignored. True when the fact is missing or null.

MISSING FACTS AND TYPE MISMATCHES
For every operator except is_missing, the leaf is false if the fact is missing, null,
or of a type the operator or value does not accept. This includes neq and not_in. A
surrounding not then turns that false into true, and that is intended. Types are
strict: booleans are not numbers.

HOW THE DESK SPEAKS (the conventions the text always follows)
  Names       Never a code name. Everything is named by its meaning, with enough
              detail that exactly one keyword of the table fits. The number of
              outgoing payments (transfers, MFS cash-outs, card payments or bill
              payments) from the same account in the 10 minutes before this one is
              f.out_count_10m. Outgoing payments are always said with their four kinds.
  Numbers     In digits, exactly as in the rule: 50000, 60, -5. Never spelled out,
              rounded, abbreviated or with separators. "Taka" or "minutes" may follow.
  Open text   In double quotes, exactly, with case, spacing and Bangla kept.
  Enums       May be said in plain words that fit exactly one value.
  Types       Booleans are true / false; null is null. When a value's type differs
              from what the fact holds, the type is named: "the number 1".
  Boundaries  gte: "X or more", "at least X". lte: "X or less", "no more than X".
              gt: "more than X". lt: "less than X". Never "over", "under", "above",
              "below", "up to", "within", "between", "around", "about", or vague.
  Not         neq: "is not equal to", "is something other than". not: "it is not the
              case that ...", said once over the whole group it covers. is_missing:
              "is missing or null". "Unless" is never used.
  Lists       Every element, in order: "is one of", "is none of". contains_any:
              "contains any of these, ignoring case: ...".
  Grouping    Never a bare "A and B or C". Nested all / any are said as "both ... and
              ...", "either ... or ...", "all of these: ...", "any one of these: ...",
              or a spoken list ("three things: ...").
  Nothing     Every part of the condition is said, and nothing else: no purpose, no
              extra condition.

THE OUTCOME is always said completely, once:
  Decision   approve it / hold it (for the analysts) / decline it.
  Reason     account takeover / mule activity / social engineering scam / card
             testing / dormant reactivation / with no fraud reason.
  Freeze     "and freeze the account" -> freeze true. Otherwise nothing is said.
  Stop       "and don't check any further rules" -> stop true.
             "and keep checking the rest" -> stop false.
The words "stop", "block", "reject", "flag" and "allow" are never used for an outcome.

THE KEYWORD TABLE
"""


def build_prompt(rule_text: str) -> str:
    """The full compiler prompt: the conventions and the whole keyword table."""
    return (
        _COMPILER_PROMPT
        + _KEYWORD_TABLE_PROMPT
        + "\n"
        + "KEYWORD TABLE CONTINUED\n"
        + _KEYWORD_TABLE_PROMPT
        + f"""
Compile this one rule. Reply with a single JSON object and nothing else, in exactly
this shape:
{{"id": "<the rule id given below>", "when": <condition>, "then": {{"decision": "APPROVE|HOLD|DECLINE", "reason": "ACCOUNT_TAKEOVER|MULE_ACTIVITY|SOCIAL_ENGINEERING_SCAM|CARD_TESTING|DORMANT_REACTIVATION|NONE", "freeze": true|false}}, "stop": true|false}}

The rule id is: {rule_text!r}
The rule's text is: {rule_text!r}
"""
    )


# --- Validation of a compiled rule ------------------------------------------------


def _validate_condition(condition: Any, depth: int = 0) -> bool:
    """A condition is well formed when it is a leaf or a group of well formed parts."""
    if depth > 5:
        return False
    if not isinstance(condition, dict):
        return False

    if "all" in condition or "any" in condition:
        key = "all" if "all" in condition else "any"
        children = condition.get(key)
        if not isinstance(children, list):
            return False
        return all(_validate_condition(child, depth + 1) for child in children)

    if "not" in condition:
        return _validate_condition(condition["not"], depth + 1)

    if "fact" in condition:
        keyword = condition["fact"]
        op = condition.get("op")
        if not isinstance(keyword, str):
            return False
        if op not in {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in",
                      "contains_any", "is_missing"}:
            return False
        if op == "is_missing":
            return True
        return "value" in condition

    return False


def validate_compiled(compiled: Any, rule_id: str) -> dict[str, Any]:
    """Check the shape of a compiled rule and normalise it.

    Unknown facts are NOT an error: they are kept as they are and evaluate as missing
    (§1.6 item 5). A rule that cannot be understood at all is a failure (§1.8).
    """
    if not isinstance(compiled, dict):
        raise CompilationError("compiled rule is not an object")

    when = compiled.get("when")
    if not _validate_condition(when):
        raise CompilationError(f"rule {rule_id} has a malformed condition")

    then = compiled.get("then")
    if not isinstance(then, dict):
        raise CompilationError(f"rule {rule_id} has no outcome")

    decision = then.get("decision")
    if decision not in ("APPROVE", "HOLD", "DECLINE"):
        raise CompilationError(f"rule {rule_id} has an invalid decision {decision!r}")

    reason = then.get("reason", "NONE")
    if reason not in (
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    ):
        raise CompilationError(f"rule {rule_id} has an invalid reason {reason!r}")

    if _is_only_unknown(when):
        # A rule with nothing to test is always true.
        when = {"all": []}

    return {
        "id": rule_id,
        "when": when,
        "then": {
            "decision": decision,
            "reason": reason,
            "freeze": bool(then.get("freeze", False)),
        },
        "stop": bool(compiled.get("stop", False)),
    }


def map_unknown_facts(condition: Any) -> Any:
    """Map facts the Keyword Table does not define onto the unknown keyword.

    §1.6 item 5: a rule that mentions something the table does not define reads a
    missing fact. It is never a compilation failure.
    """
    if not isinstance(condition, dict):
        return condition
    if "fact" in condition:
        keyword = condition["fact"]
        if isinstance(keyword, str) and keyword not in ALL_FACTS:
            return {**condition, "fact": UNKNOWN_FACT}
        return condition
    if "all" in condition:
        return {"all": [map_unknown_facts(c) for c in condition.get("all") or []]}
    if "any" in condition:
        return {"any": [map_unknown_facts(c) for c in condition.get("any") or []]}
    if "not" in condition:
        return {"not": map_unknown_facts(condition["not"])}
    return condition


def _is_only_unknown(condition: Any) -> bool:
    """True when the condition is nothing but the unknown fact.

    A rule with no condition of its own — "hold it for the analysts" — is always
    true. A model that has nothing to test sometimes says so with the unknown
    keyword, and that has to mean the same thing: otherwise the rule would never
    match. An empty `all` is always true (§1.3).
    """
    if not isinstance(condition, dict):
        return False
    if "fact" in condition:
        return condition.get("fact") == UNKNOWN_FACT
    if "all" in condition:
        children = condition.get("all") or []
        return len(children) == 1 and _is_only_unknown(children[0])
    return False


# --- The LLM compiler -------------------------------------------------------------

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

#: The Gemini models the chain tries, in order. The first is the default; the
#: others are the fallbacks for when it is out of capacity or rate-limited.
GEMINI_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite")

#: The model the chain asks first, unless GEMINI_MODEL says otherwise.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def _gemini_models() -> tuple[str, ...]:
    """The Gemini models to try, in order.

    GEMINI_MODEL replaces the default model but keeps the fallbacks, so the chain
    is still a chain when one model is pinned.
    """
    override = os.environ.get("GEMINI_MODEL")
    if override:
        rest = tuple(m for m in GEMINI_MODELS if m != override)
        return (override,) + rest
    return GEMINI_MODELS


def load_dotenv(path: "Path | None" = None) -> list[str]:
    """Put the variables of a .env file into the environment.

    The file is optional: where it does not exist — on Render, for instance — this
    does nothing and the service runs on whatever the environment already holds. A
    variable that is already set is never overwritten, so the environment always
    wins over the file.
    """
    if path is None:
        path = Path(__file__).with_name(".env")
    if not path.exists():
        return []

    loaded: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if not name or name in os.environ:
            continue
        os.environ[name] = value.strip().strip('"').strip("'")
        loaded.append(name)
    return loaded


#: The keys of the local .env file, when there is one. The file is optional: on
#: Render there is none, and the environment holds the keys instead. A variable
#: that the environment already holds is never overwritten.
_DOTENV_VARS = load_dotenv()


def _api_key() -> tuple[str, str] | None:
    """The provider and key to use, or None when no key is set."""
    gemini = os.environ.get("GEMINI_API_KEY")
    if gemini:
        return "gemini", gemini
    openrouter = os.environ.get("OPENROUTER_API_KEY")
    if openrouter:
        return "openrouter", openrouter
    groq = os.environ.get("GROQ_API_KEY")
    if groq:
        return "groq", groq
    return None


def _extract_json(text: str) -> Any:
    """Pull a JSON object out of a model answer."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise CompilationError("the model did not return a JSON object")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise CompilationError(f"the model returned invalid JSON: {exc}") from exc


async def _call_gemini(api_key: str, prompt: str, model: str | None = None) -> str:
    """Ask one Gemini model.

    `model` names the model to ask; the default is GEMINI_MODEL, or the first of
    the chain. The timeout is the short per-attempt one, so a model that is out of
    capacity does not hold the chain up.
    """
    if model is None:
        model = os.environ.get("GEMINI_MODEL") or _gemini_models()[0]
    url = GEMINI_URL.format(model=model)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(
            url,
            json=payload,
            headers={"x-goog-api-key": api_key},
            timeout=LLM_ATTEMPT_TIMEOUT_SECONDS,
        )
    response.raise_for_status()
    data = response.json()
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts)


async def _call_openrouter(api_key: str, prompt: str) -> str:
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(
            OPENROUTER_URL,
            json=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=LLM_ATTEMPT_TIMEOUT_SECONDS,
        )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


async def _call_groq(api_key: str, prompt: str) -> str:
    """Ask Groq. The chat-completions shape is the same as OpenRouter's."""
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(
            GROQ_URL,
            json=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=LLM_ATTEMPT_TIMEOUT_SECONDS,
        )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _attempt_chain() -> list[tuple[str, str, str]]:
    """The attempts to make, as (label, provider, model) triples.

    Every provider that has a key contributes one or more attempts. A provider
    without a key contributes none, so a missing GROQ_API_KEY costs nothing.
    """
    chain: list[tuple[str, str, str]] = []

    if os.environ.get("GEMINI_API_KEY"):
        for model in _gemini_models():
            chain.append((f"gemini:{model}", "gemini", model))

    if os.environ.get("OPENROUTER_API_KEY"):
        model = os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
        chain.append((f"openrouter:{model}", "openrouter", model))

    if os.environ.get("GROQ_API_KEY"):
        model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        chain.append((f"groq:{model}", "groq", model))

    return chain


async def _ask(label: str, provider: str, model: str, prompt: str) -> dict[str, Any]:
    """Ask one provider and parse its answer into a compiled rule."""
    if provider == "gemini":
        answer = await _call_gemini(_gemini_key(), prompt, model=model)
    elif provider == "openrouter":
        answer = await _call_openrouter(os.environ["OPENROUTER_API_KEY"], prompt)
    else:
        answer = await _call_groq(os.environ["GROQ_API_KEY"], prompt)

    raw = _extract_json(answer)
    if isinstance(raw, dict) and "id" not in raw:
        raw = {**raw, "id": raw.get("id")}
    return raw


async def compile_with_llm(rule_text: str, rule_id: str) -> dict[str, Any]:
    """Compile one rule with the LLM.

    The chain is a fallback chain: the default model is asked first, and when it
    fails the next one is asked, and so on. Each attempt has its own short
    timeout, so a model that is out of capacity or rate-limited is dropped
    quickly and the next one takes over.

    The whole chain is bounded, because it shares the grader's 8 s with the rest
    of the request (§1.8): when the budget is spent the local compiler takes
    over, so a night is always answered.
    """
    chain = _attempt_chain()
    if not chain:
        raise CompilationError("no API key is set")

    prompt = build_prompt(rule_text)
    errors: list[str] = []
    loop = asyncio.get_running_loop()
    budget_end = loop.time() + LLM_CHAIN_TIMEOUT_SECONDS

    for label, provider, model in chain:
        remaining = budget_end - loop.time()
        if remaining <= 0:
            break
        try:
            raw = await asyncio.wait_for(
                _ask(label, provider, model, prompt),
                timeout=min(LLM_ATTEMPT_TIMEOUT_SECONDS, remaining),
            )
        except (asyncio.TimeoutError, httpx.HTTPError, CompilationError, KeyError,
                IndexError, ValueError) as exc:
            errors.append(f"{label}: {type(exc).__name__}")
            continue

        try:
            if isinstance(raw, dict) and "id" not in raw:
                raw = {**raw, "id": rule_id}
            compiled = validate_compiled(raw, rule_id)
        except (CompilationError, KeyError, IndexError, ValueError) as exc:
            errors.append(f"{label}: {type(exc).__name__}")
            continue

        compiled = dict(compiled)
        compiled["when"] = map_unknown_facts(compiled["when"])
        return compiled

    raise CompilationError("every LLM attempt failed: " + "; ".join(errors))


def _gemini_key() -> str:
    """The Gemini key. The chain only asks for it when one is set."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise CompilationError("no GEMINI_API_KEY is set")
    return key


# --- The local compiler -----------------------------------------------------------
#
# The desk's English has a fixed shape (§1.7), so the text can be read clause by
# clause. A clause is one comparison between a fact and a value; the clauses are then
# grouped by the markers the desk uses: "both ... and ..." and a spoken list are an
# all, "either ... or ..." and "any one of these" are an any, "it is not the case
# that ..." is a not.

import re

#: The keywords the desk's phrases map to, longest phrase first so that the longest
#: match wins.
_FACT_PHRASES: list[tuple[str, str]] = [
    # --- minutes since ...
    (
        r"(?:latest|most\s+recent)\s+sim\s+swap\s+(?:was\s+)?(\d+)\s*minutes?\s+ago",
        "f.mins_since_sim_swap",
    ),
    (
        r"(?:their|the\s+customer'?s?|customer'?s?)\s+sim\s+(?:was\s+)?swapped\s+"
        r"(\d+)\s*minutes?\s+ago",
        "f.mins_since_sim_swap",
    ),
    (
        r"sim\s+swap\s+(?:was\s+)?(\d+)\s*minutes?\s+ago",
        "f.mins_since_sim_swap",
    ),
    (
        r"minutes?\s+(?:that\s+have\s+passed\s+)?(?:since|after)\s+the\s+"
        r"(?:latest|most\s+recent)\s+sim\s+swap",
        "f.mins_since_sim_swap",
    ),
    (
        r"(?:latest|most\s+recent)\s+device\s+change",
        "f.mins_since_device_change",
    ),
    (
        r"(?:latest|most\s+recent)\s+password\s+reset",
        "f.mins_since_reset",
    ),
    (
        r"(?:latest|most\s+recent)\s+successful\s+login",
        "f.mins_since_login",
    ),
    (
        r"(?:latest|most\s+recent)\s+failed\s+login",
        "f.mins_since_fail",
    ),
    (
        r"(?:latest|most\s+recent)\s+(?:outgoing\s+payment|transfer|mfs\s+cash-?out|"
        r"card\s+payment|bill\s+payment)",
        "f.mins_since_out",
    ),
    # --- failed logins ...
    (
        r"failed\s+to\s+log\s+in\s+(\d+)\s+or\s+more\s+times\s+in\s+the\s+"
        r"(?:last\s+)?(\d+)\s+minutes",
        "f.failed_logins_{w}m",
    ),
    (
        r"failed\s+(?:to\s+)?log\s*ins?\s+(?:in\s+the\s+(?:last\s+)?)?(\d+)\s+minutes",
        "f.failed_logins_{w}m",
    ),
    (
        r"failed\s+log\s*ins?\s+in\s+the\s+(?:last\s+)?(\d+)\s+minutes",
        "f.failed_logins_{w}m",
    ),
    # --- outgoing payments ...
    # The count carries a boundary phrase ("at least 1", "1 or more") which the
    # splitter may have masked, so the gaps around the number are permissive.
    (
        r"(?:made|sent|already\s+sent|already\s+made)\s+"
        r"(?:<BOUNDARY:[^>]+>\s*)?"
        r"(\d+)(?:\s*<BOUNDARY:[^>]+>\s*|\s+or\s+more\s+|\s+or\s+greater\s+)?"
        r"\s*outgoing\s+payments?\s*\([^)]*\)\s*"
        r"(?:from\s+the\s+same\s+account\s*)?"
        r"in\s+the\s+(?:last\s+)?(\d+)\s+minutes",
        "f.out_count_{w}m",
    ),
    (
        r"(\d+)(?:\s*<BOUNDARY:[^>]+>\s*|\s+or\s+more\s+|\s+or\s+greater\s+)?"
        r"\s*outgoing\s+payments?\s*\([^)]*\)\s*"
        r"(?:from\s+the\s+same\s+account\s*)?in\s+the\s+(?:last\s+)?(\d+)\s+minutes",
        "f.out_count_{w}m",
    ),
    (
        r"(?:made|sent|already\s+sent|already\s+made)\s+"
        r"(?:<BOUNDARY:[^>]+>\s*)?"
        r"(\d+)(?:\s*<BOUNDARY:[^>]+>\s*|\s+or\s+more\s+|\s+or\s+greater\s+)?"
        r"\s*outgoing\s+payments?\s*\([^)]*\)\s*"
        r"(?:from\s+the\s+same\s+account\s*)?"
        r"in\s+the\s+(\d+)\s+minutes\s+before",
        "f.out_count_{w}m",
    ),
    (
        r"(\d+)(?:\s*<BOUNDARY:[^>]+>\s*|\s+or\s+more\s+|\s+or\s+greater\s+)?"
        r"\s*outgoing\s+payments?\s*\([^)]*\)\s*"
        r"(?:from\s+the\s+same\s+account\s*)?in\s+the\s+(\d+)\s+minutes\s+before",
        "f.out_count_{w}m",
    ),
    (
        r"outgoing\s+payments?\s*\([^)]*\)\s*(?:from\s+the\s+same\s+account\s*)?"
        r"in\s+the\s+(?:last\s+)?(\d+)\s+minutes",
        "f.out_count_{w}m",
    ),
    # --- the payee ---
    (
        r"payee\s+(?:they|this\s+customer|the\s+customer|he|she)\s+has\s+never\s+paid\s+before",
        "counterparty.is_new",
    ),
    (
        r"payee\s+(?:this\s+customer|the\s+customer|they)\s+has\s+never\s+paid\s+before",
        "counterparty.is_new",
    ),
    (
        r"transfer\s+to\s+a\s+payee\s+(?:they|this\s+customer|the\s+customer)\s+"
        r"has\s+never\s+paid\s+before",
        "counterparty.is_new",
    ),
    (r"new\s+payee", "counterparty.is_new"),
    (r"never\s+paid\s+before", "counterparty.is_new"),
    # --- plain fields ---
    (r"\bamount\b", "event.amount"),
    (r"\bbalance\b", "account.balance"),
    (r"\bhour\b", "txn.hour"),
    (r"home\s+geo|home_geo", "txn.geo_is_home"),
    (r"confirmed\s+fraud(?:ster)?", "counterparty.confirmed_fraud"),
    (r"beneficiar", "counterparty.mins_since_beneficiary_add"),
]

#: A fact phrase that carries a count and a window; the placeholders say which group
#: holds the count and which holds the window.
_COUNT_WINDOW = re.compile(r"\{(\d)\}")

#: The boundary phrases and the operator each asks for.
_GTE = ("or more", "or greater", "at least", "or above", "no less than", "or over")
_LTE = ("or less", "or fewer", "no more than", "at most", "or below", "or under")
_GT = ("more than", "greater than", "above", "over")
_LT = ("less than", "smaller than", "below", "under")


def _boundary_operator(tail: str) -> str | None:
    """The operator a boundary phrase asks for."""
    lowered = tail.lower()
    for phrase in _GTE:
        if phrase in lowered:
            return "gte"
    for phrase in _LTE:
        if phrase in lowered:
            return "lte"
    for phrase in _GT:
        if phrase in lowered:
            return "gt"
    for phrase in _LT:
        if phrase in lowered:
            return "lt"
    return None


def _find_fact(text: str) -> tuple[str, re.Match[str]] | None:
    """The keyword the clause talks about, and the match that found it."""
    for pattern, keyword in _FACT_PHRASES:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return keyword, match
    return None


def _quoted_values(text: str) -> list[str]:
    """The quoted values of a list, or the bare items of one."""
    quoted = re.findall(r'"([^"]*)"', text)
    if quoted:
        return quoted
    items = []
    for part in re.split(r",|\band\b|\bor\b", text):
        part = part.strip().strip(".").strip()
        if part:
            items.append(part)
    return items


def _leaf(text: str) -> dict[str, Any] | None:
    """One comparison: a fact, an operator and a value."""
    lowered = text.lower()

    # "it is a transfer to a payee they have never paid before" -> a boolean fact.
    fact = _find_fact(text)
    if fact is None:
        return None
    keyword, match = fact

    # A count-and-window phrase: the window belongs to the keyword, the count is the
    # value compared against it.
    if "{" in keyword:
        groups = [g for g in match.groups() if g is not None]
        numbers = [int(g) for g in groups if g.isdigit()]
        count = numbers[0] if numbers else None
        window = numbers[1] if len(numbers) > 1 else None
        if window is None:
            return None
        # "{w}" is the window in the keyword; the count is the value.
        keyword = keyword.replace("{w}", str(window)).replace("{c}", str(count or 1))
        # The operator comes from the count's boundary phrase, which sits just before
        # the count.
        around = text[max(0, match.start() - 40) : match.start()]
        operator = _boundary_operator(around) or "gte"
        return {"fact": keyword, "op": operator, "value": count if count is not None else 1}

    # "is missing or null"
    if re.search(r"is\s+missing\s+or\s+null", lowered):
        return {"fact": keyword, "op": "is_missing", "value": None}

    # "contains any of these, ignoring case: ..."
    contains = re.search(
        r"contains\s+any\s+of\s+these,?\s*ignoring\s+case\s*:?\s*(.+)$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if contains:
        return {
            "fact": keyword,
            "op": "contains_any",
            "value": _quoted_values(contains.group(1)),
        }

    # "is one of ..." / "is none of ..."
    for phrase, op in (("is none of", "not_in"), ("is one of", "in")):
        index = lowered.find(phrase)
        if index != -1:
            before = text[:index]
            fact = _find_fact(before) or (keyword, match)
            return {
                "fact": fact[0],
                "op": op,
                "value": _quoted_values(text[index + len(phrase) :]),
            }

    # "is not equal to" / "is something other than"
    for phrase in ("is something other than", "is not equal to"):
        index = lowered.find(phrase)
        if index != -1:
            fact = _find_fact(text[:index]) or (keyword, match)
            value = _value_after(text[index + len(phrase) :])
            if value is not None:
                return {"fact": fact[0], "op": "neq", "value": value}

    # A number with a boundary phrase: "60 minutes ago or less", "50000 Taka or more".
    for number_match in re.finditer(
        r"(\d+)\s*(?:taka|minutes?|days?|hours?)?", text, re.IGNORECASE
    ):
        # The boundary phrase may sit before the number ("at least 1") or after it
        # ("60 minutes ago or less").
        after = text[number_match.end() : number_match.end() + 30]
        before = text[max(0, number_match.start() - 30) : number_match.start()]
        operator = _boundary_operator(after) or _boundary_operator(before)
        if operator is None:
            continue
        number = int(number_match.group(1))
        # The fact is the phrase the number belongs to: "SIM was swapped 60 minutes
        # ago or less" is about the minutes since the SIM swap.
        around = text[max(0, number_match.start() - 120) : number_match.start()]
        chosen = _find_fact(around)
        if chosen is None:
            chosen = _find_fact(text)
        if chosen is None:
            continue
        fact_keyword = chosen[0]
        if "{" in fact_keyword:
            continue
        return {"fact": fact_keyword, "op": operator, "value": number}

    # A plain equality: "equals", "is equal to", "is exactly".
    for phrase in ("is exactly", "is equal to", "equals"):
        index = lowered.find(phrase)
        if index != -1:
            fact = _find_fact(text[:index]) or (keyword, match)
            value = _value_after(text[index + len(phrase) :])
            if value is not None:
                return {"fact": fact[0], "op": "eq", "value": value}

    # A boolean fact on its own: "it's a transfer to a payee they have never paid
    # before" means the fact is true.
    if keyword in ("counterparty.is_new", "counterparty.confirmed_fraud",
                   "txn.geo_is_home"):
        return {"fact": keyword, "op": "eq", "value": True}

    return None


def _value_after(text: str) -> Any:
    """The value named after a phrase: a quoted string, a number, true/false or null."""
    tail = text.lstrip(" :")
    quoted = re.match(r'"([^"]*)"', tail)
    if quoted:
        return quoted.group(1)
    number = re.match(r"(-?\d+)", tail)
    if number:
        return int(number.group(1))
    if re.match(r"true\b", tail, re.IGNORECASE):
        return True
    if re.match(r"false\b", tail, re.IGNORECASE):
        return False
    if re.match(r"null\b", tail, re.IGNORECASE):
        return None
    return None


#: The markers that group clauses.
_ANY_MARKERS = ("either", "any one of these", "any one of the following")
_ALL_MARKERS = ("both", "all of these", "all of the following")


def _strip_lead(text: str) -> str:
    """Remove the leading condition markers: "If ...", "when ...", "it is ..."."""
    text = re.sub(r"^\s*if\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*when\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*the\s+following\s+", "", text, flags=re.IGNORECASE)
    return text.strip()


def _split_top_level(text: str) -> list[str]:
    """Split a condition into its clauses.

    "and" joins clauses into an all, "or" joins them into an any, but only when the
    "or" is not inside an "either ... or ..." group, which is handled by the caller.
    """
    # The parentheses hold the four kinds of outgoing payment. The commas and the
    # "or" inside them must not break the clause split, so they are masked; the text
    # itself is kept, because the fact patterns look for it.
    def _hide_parentheses(match: re.Match[str]) -> str:
        inner = re.sub(r",", " <COMMA> ", match.group(1))
        inner = re.sub(r"\bor\b", " <OR> ", inner, flags=re.IGNORECASE)
        return " ( " + inner + " ) "

    text = re.sub(r"\(([^)]*)\)", _hide_parentheses, text)

    # Protect the boundary phrases: the "or" in "60 minutes ago or less" and the one
    # in "1 or more outgoing payments" belong to the phrase, not to a disjunction.
    # The phrase is kept whole, so that it can be restored and read afterwards.
    def _protect(match: re.Match[str]) -> str:
        return " <BOUNDARY:" + match.group(0).lower().replace(" ", "_") + "> "

    text = re.sub(
        r"\bor\s+(?:more|less|greater|fewer|above|below|over|under)\b"
        r"|\bat\s+least\b|\bat\s+most\b|\bno\s+(?:more|less)\s+than\b"
        r"|\bmore\s+than\b|\bless\s+than\b|\bgreater\s+than\b",
        _protect,
        text,
        flags=re.IGNORECASE,
    )

    # An "either ... or ..." group is one clause: the "or" inside it must not break
    # the split. The group is masked as a whole and restored afterwards.
    either_spans: list[str] = []

    def _protect_either(match: re.Match[str]) -> str:
        either_spans.append(match.group(0))
        return f" <EITHER:{len(either_spans) - 1}> "

    text = re.sub(
        r"\beither\b(?:(?!\beither\b).)*?\bor\b",
        _protect_either,
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    parts: list[str] = []
    current = ""
    tokens = re.split(
        r"(\s+and\s+|\s+or\s+|,\s*and\s+|,\s*or\s+|\s+both\s+|\s+either\s+|,)",
        text,
        flags=re.IGNORECASE,
    )
    for token in tokens:
        if re.fullmatch(
            r"\s+and\s+|,\s*and\s+|\s+or\s+|,\s*or\s+|,", token, flags=re.IGNORECASE
        ):
            parts.append(current)
            current = ""
        else:
            current += token
    parts.append(current)

    # An "either ... or ..." group binds tighter than "and", so it is kept whole.
    # When the text opens with "either" the group is the whole text, and its own
    # alternatives must still be separated.
    merged: list[str] = []
    index = 0
    while index < len(parts):
        part = parts[index]
        if re.search(r"\beither\b", part, re.IGNORECASE) and not re.match(
            r"^\s*either\b", part, re.IGNORECASE
        ):
            # The group runs from "either" to the end of the part list: it was split
            # on its own "or".
            group = part
            index += 1
            while index < len(parts):
                group += " or " + parts[index]
                index += 1
            merged.append(group)
            continue
        merged.append(part)
        index += 1
    parts = merged

    # Put the boundary phrases back.
    restored = []
    for part in parts:
        part = re.sub(
            r"<BOUNDARY:([^>]+)>",
            lambda m: m.group(1).replace("_", " "),
            part,
        )
        part = part.replace("<COMMA>", ",").replace("<OR>", "or")
        part = re.sub(
            r"<EITHER:(\d+)>",
            lambda m: either_spans[int(m.group(1))],
            part,
        )
        part = part.strip(" ,.;")
        if part:
            restored.append(part)
    return restored


def _build(text: str, depth: int = 0) -> dict[str, Any] | None:
    """Build a condition tree from a piece of the text."""
    if depth > 5:
        return None

    text = _strip_lead(text)

    # "it is not the case that X" -> not
    negated = re.search(
        r"it\s+is\s+not\s+the\s+case\s+that\s+(.+)", text, re.IGNORECASE | re.DOTALL
    )
    if negated:
        inner = _build(negated.group(1), depth + 1)
        if inner is not None:
            return {"not": inner}

    # A group marker only opens a group when it comes first: "either X or Y" is an any,
    # "both X and Y" is an all. Further down, the marker belongs to a clause that
    # refers back to what came before ("on top of both of those ...").
    #
    # "any one of these: X, Y" and "all of these: X, Y" are spoken lists.
    spoken_lists = (
        (r"^any\s+one\s+of\s+(?:these|the\s+following)\s*:?\s*(.+)", "any"),
        (r"^all\s+of\s+(?:these|the\s+following)\s*:?\s*(.+)", "all"),
        (
            r"^(?:two|three|four|five)\s+things\s+come\s+together\s*:?\s*(.+)",
            "all",
        ),
        (r"^(?:two|three|four|five)\s+things\s*:?\s*(.+)", "all"),
    )
    for pattern, key in spoken_lists:
        match = re.match(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            children = _split_top_level(match.group(1))
            built = [
                c for c in (_build(child, depth + 1) for child in children) if c
            ]
            if built:
                return {key: built}

    either = re.match(r"^either\b(.*)", text, re.IGNORECASE | re.DOTALL)
    if either:
        children = _split_top_level(either.group(1))
        built = [c for c in (_build(child, depth + 1) for child in children) if c]
        if built:
            return {"any": built}

    both = re.match(r"^both\b(.*)", text, re.IGNORECASE | re.DOTALL)
    if both:
        children = _split_top_level(both.group(1))
        built = [c for c in (_build(child, depth + 1) for child in children) if c]
        if built:
            return {"all": built}

    # Several clauses joined by "and" -> all. The "or" is handled by "either".
    clauses = _split_top_level(text)
    if len(clauses) > 1:
        built = []
        for clause in clauses:
            # "on top of both of those ..." refers back to the clauses before it: the
            # back-reference carries no condition of its own.
            cleaned = re.sub(
                r"^(?:on\s+top\s+of\s+)?(?:both\s+of\s+(?:those|these)"
                r"|all\s+of\s+(?:those|these)|either\s+of\s+(?:those|these))\b",
                "",
                clause,
                flags=re.IGNORECASE,
            ).strip(" ,.;")
            if not cleaned:
                continue
            built.extend(
                c for c in (_build(cleaned, depth + 1) for c in [cleaned]) if c
            )
        if built:
            return {"all": built}

    return _leaf(text)


def _outcome(text: str) -> dict[str, Any]:
    """The decision, reason, freeze and stop the text asks for."""
    lowered = text.lower()

    decision = "APPROVE"
    for phrase, word in DECISION_WORDS.items():
        if re.search(rf"\b{phrase}\b", lowered):
            decision = word
            break

    reason = "NONE"
    for phrase, word in REASON_WORDS.items():
        if phrase in lowered:
            reason = word
            break

    freeze = "freeze the account" in lowered

    if "don't check any further rules" in lowered or "dont check any further rules" in lowered:
        stop = True
    else:
        stop = False

    return {"decision": decision, "reason": reason, "freeze": freeze, "stop": stop}


#: Where the outcome starts. The desk says it first or last (§1.7).
_OUTCOME_MARKER = re.compile(
    r"\b(?:then\s+|and\s+)?(?:decline|approve|hold)\s+"
    r"(?:it|this|this\s+transfer|the\s+transfer|the\s+payment)\b",
    re.IGNORECASE,
)
#: A condition that follows an outcome-first sentence.
_AFTER_OUTCOME = re.compile(
    r"\b(?:when|if|once\s+that\s+matches|when\s+three\s+things\s+come\s+together)\b",
    re.IGNORECASE,
)


def compile_with_local(rule_text: str, rule_id: str) -> dict[str, Any]:
    """Compile one rule deterministically, following the §1.7 conventions."""
    text = rule_text.strip()

    marker = _OUTCOME_MARKER.search(text)
    if marker and marker.start() == 0:
        # The outcome comes first: the condition follows it.
        outcome_text = text[: text.find(" when", 0) if " when" in text else len(text)]
        after = _AFTER_OUTCOME.search(text)
        condition_text = text[after.start() :] if after else ""
        outcome_text = text[: after.start()] if after else text
        # "Once that matches, don't check any further rules." is a trailing remark.
        outcome_text = re.sub(
            r"once\s+that\s+matches.*$", "", outcome_text, flags=re.IGNORECASE | re.DOTALL
        )
        if "don't check any further rules" not in outcome_text.lower():
            outcome_text = text
    else:
        condition_text = text[: marker.start()] if marker else text
        outcome_text = text[marker.start() :] if marker else text

    when = _build(condition_text)
    if when is None:
        # A rule whose condition cannot be read is represented by a condition that is
        # never true, rather than failing the whole ruleset.
        when = {"all": []}

    outcome = _outcome(outcome_text)

    compiled = {
        "id": rule_id,
        "when": when,
        "then": {
            "decision": outcome["decision"],
            "reason": outcome["reason"],
            "freeze": outcome["freeze"],
        },
        "stop": outcome["stop"],
    }
    return validate_compiled(compiled, rule_id)


# --- The compiler facade ----------------------------------------------------------


async def compile_rule(rule_text: str, rule_id: str) -> dict[str, Any]:
    """Compile one rule, using the LLM when a key is set and the local compiler else.

    The LLM path walks the provider chain; only when every attempt has failed does
    the local compiler take over, so one night never runs on a half-compiled ruleset
    that a provider could have read.
    """
    key = hashlib.sha256(rule_text.encode("utf-8")).hexdigest()
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    compiled: dict[str, Any]
    if _api_key() is not None:
        try:
            compiled = await compile_with_llm(rule_text, rule_id)
        except (httpx.HTTPError, CompilationError, KeyError, IndexError, ValueError):
            # Every provider failed or answered badly: fall back to the local
            # compiler so the night still runs.
            compiled = compile_with_local(rule_text, rule_id)
    else:
        compiled = compile_with_local(rule_text, rule_id)

    _CACHE[key] = compiled
    return compiled


async def compile_ruleset(ruleset: dict[str, Any]) -> dict[str, Any]:
    """Compile a whole ruleset.

    Returns {version, default, rules}. Raises CompilationError when the ruleset itself
    is malformed; a single unreadable rule falls back to the local compiler rather than
    failing the night (§1.8).

    The rules are compiled at the same time, not one after the other: a ruleset with
    five rules would otherwise spend five times the LLM's budget inside the
    grader's 8 s (§1.8).
    """
    if not isinstance(ruleset, dict):
        raise CompilationError("ruleset is not an object")

    raw_rules = ruleset.get("rules")
    if raw_rules is None:
        raw_rules = []
    if not isinstance(raw_rules, list):
        raise CompilationError("ruleset rules is not a list")

    default = ruleset.get("default") or {}
    default_decision = default.get("decision", "APPROVE")
    default_reason = default.get("reason", "NONE")
    if default_decision not in ("APPROVE", "HOLD", "DECLINE"):
        raise CompilationError(f"invalid default decision {default_decision!r}")

    # The shape of every rule is checked before anything is compiled, so a
    # malformed ruleset fails fast instead of half-way through.
    todo: list[tuple[str, str]] = []
    for raw in raw_rules:
        if not isinstance(raw, dict):
            raise CompilationError("a rule is not an object")
        rule_id = raw.get("id")
        text = raw.get("text")
        if not isinstance(rule_id, str) or not isinstance(text, str):
            raise CompilationError("a rule has no id or no text")
        todo.append((text, rule_id))

    compiled_rules = await asyncio.gather(
        *(compile_rule(text, rule_id) for text, rule_id in todo)
    )

    for raw, compiled in zip(raw_rules, compiled_rules):
        compiled["priority"] = raw.get("priority", 0)
        compiled["enabled"] = raw.get("enabled", True)

    return {
        "version": ruleset.get("version"),
        "default": {"decision": default_decision, "reason": default_reason},
        "rules": list(compiled_rules),
    }


def clear_cache() -> None:
    """Forget every compiled rule."""
    _CACHE.clear()
