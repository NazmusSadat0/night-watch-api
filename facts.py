"""Facts and features (Rule Language §1.5, §1.6 and §2).

Computes the eight built-in facts and the features over a night's history. A fact that
does not apply to an event is missing, and a missing fact makes every leaf false except
`is_missing` (§1.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from keyword_table import (
    BUILTIN_FACTS,
    FEATURES,
    UNKNOWN_FACT,
    Feature,
)

#: Bangladesh Standard Time. Every timestamp in the night is sent as +06:00.
DHAKA = timezone(timedelta(hours=6))

#: A missing fact. `None` is a legal JSON value but is treated as missing, so the
#: distinction between "absent" and "null" is not needed here.
MISSING = object()


# --- Time helpers -----------------------------------------------------------------


def parse_ts(value: Any) -> datetime | None:
    """Parse a timestamp of the form YYYY-MM-DDTHH:MM:SS+06:00."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def event_path(event: dict[str, Any], path: str) -> Any:
    """Read a dotted path off an event. Returns MISSING when absent or null.

    §1.5: a path absent from the event, or whose value is null, is missing. An empty
    string is present.

    The `event.` prefix of a keyword is a namespace, not part of the path: the keyword
    `event.customer.segment` reads `customer.segment` of the event.
    """
    if path.startswith("event."):
        path = path[len("event.") :]
    current: Any = event
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return MISSING
        current = current[part]
    if current is None:
        return MISSING
    return current


def _field(event: dict[str, Any], path: str) -> Any:
    """Read a dotted path, returning None when absent or null (for internal use)."""
    value = event_path(event, path)
    return None if value is MISSING else value


# --- History ----------------------------------------------------------------------


@dataclass
class History:
    """The night's processed events, in seq order (§1.6 item 1).

    Every valid, non-duplicate event that reached the engine, whatever decision it got.
    """

    events: list[dict[str, Any]]

    def __iter__(self) -> Iterable[dict[str, Any]]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)


# --- Built-in facts ---------------------------------------------------------------


def _is_money_out(event: dict[str, Any]) -> bool:
    return event.get("type") in (
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
    )


def _is_transfer(event: dict[str, Any]) -> bool:
    return event.get("type") == "TRANSFER"


def builtin_facts(
    event: dict[str, Any],
    *,
    balance: int | None,
    confirmed_fraud_payees: frozenset[str],
    beneficiary_adds: list[dict[str, Any]],
) -> dict[str, Any]:
    """The eight built-in facts, computed for one event.

    A fact that does not apply to the event is MISSING.
    """
    facts: dict[str, Any] = {}

    money_out = _is_money_out(event)
    transfer = _is_transfer(event)

    # account.balance — what the customer could still spend just before this event.
    if money_out:
        facts["account.balance"] = balance if balance is not None else MISSING

    # txn.hour — the hour a clock in Dhaka showed when the event happened.
    if money_out:
        ts = parse_ts(event.get("ts"))
        facts["txn.hour"] = ts.astimezone(DHAKA).hour if ts else MISSING

    # txn.geo_is_home — geo is exactly customer.home_geo.
    if money_out:
        geo = event_path(event, "event.geo")
        home_geo = event_path(event, "event.customer.home_geo")
        if geo is MISSING or home_geo is MISSING:
            facts["txn.geo_is_home"] = MISSING
        else:
            facts["txn.geo_is_home"] = geo == home_geo

    # txn.amount_pct_of_monthly_avg — floor(amount * 100 / max(1, avg_monthly_out)).
    if money_out:
        amount = event_path(event, "event.amount")
        avg = event_path(event, "event.customer.avg_monthly_out")
        if amount is MISSING or avg is MISSING or not isinstance(amount, int):
            facts["txn.amount_pct_of_monthly_avg"] = MISSING
        else:
            facts["txn.amount_pct_of_monthly_avg"] = amount * 100 // max(1, avg)

    # counterparty.is_new — a transfer to a payee the customer has never paid before.
    if transfer:
        first_seen = event_path(event, "event.counterparty.first_seen")
        facts["counterparty.is_new"] = first_seen is MISSING

    # counterparty.first_seen_days — calendar days in Dhaka since the first payment.
    if transfer:
        first_seen = event_path(event, "event.counterparty.first_seen")
        ts = parse_ts(event.get("ts"))
        if first_seen is MISSING or first_seen is None or ts is None:
            facts["counterparty.first_seen_days"] = MISSING
        else:
            first = parse_ts(first_seen)
            if first is None:
                facts["counterparty.first_seen_days"] = MISSING
            else:
                today = ts.astimezone(DHAKA).date()
                then = first.astimezone(DHAKA).date()
                facts["counterparty.first_seen_days"] = (today - then).days

    # counterparty.confirmed_fraud — analysts confirmed this payee as a fraudster.
    if transfer:
        payee = event_path(event, "event.counterparty.account_id")
        if payee is MISSING:
            facts["counterparty.confirmed_fraud"] = MISSING
        else:
            facts["counterparty.confirmed_fraud"] = payee in confirmed_fraud_payees

    # counterparty.mins_since_beneficiary_add — minutes since this payee was added.
    if transfer:
        payee = event_path(event, "event.counterparty.account_id")
        ts = parse_ts(event.get("ts"))
        if payee is MISSING or ts is None:
            facts["counterparty.mins_since_beneficiary_add"] = MISSING
        else:
            latest: datetime | None = None
            for add in beneficiary_adds:
                added_payee = _field(add, "event.beneficiary.account_id")
                if added_payee != payee:
                    continue
                added_ts = parse_ts(add.get("ts"))
                if added_ts is None:
                    continue
                if latest is None or added_ts > latest:
                    latest = added_ts
            if latest is None:
                facts["counterparty.mins_since_beneficiary_add"] = MISSING
            else:
                facts["counterparty.mins_since_beneficiary_add"] = whole_minutes(
                    latest, ts
                )

    # A built-in fact that does not apply is missing, not absent.
    for name in BUILTIN_FACTS:
        facts.setdefault(name, MISSING)

    return facts


def whole_minutes(earlier: datetime, later: datetime) -> int:
    """Whole minutes between two instants, rounded down."""
    return int((later - earlier).total_seconds() // 60)


# --- Features ---------------------------------------------------------------------


def _in_window(event_ts: datetime, current_ts: datetime, window: int) -> bool:
    """True when event_ts lies in [current_ts - W, current_ts]; both ends included."""
    return current_ts - timedelta(minutes=window) <= event_ts <= current_ts


def _distinct_key(value: Any) -> tuple[str, Any]:
    """A hashable key that keeps values of different types apart."""
    return (type(value).__name__, value)


def compute_feature(
    keyword: str,
    event: dict[str, Any],
    history: History,
) -> Any:
    """Compute one feature. Returns MISSING when the feature does not apply.

    §1.6:
      1. History is every valid, non-duplicate event already processed, in seq order.
      3. A past event counts only if it has the same value as the current event at the
         feature's key. If the current event has no value there, the feature is missing.
      4. The window is [t - W, t], both ends included; minutes since are whole minutes.
    """
    feature = FEATURES.get(keyword)
    if feature is None:
        return MISSING

    current_ts = parse_ts(event.get("ts"))
    if current_ts is None:
        return MISSING

    # §1.6 item 3: if the current event has no value at the key, the feature is missing.
    current_key = _field(event, feature.key) if feature.key else None
    if feature.key and current_key is None:
        return MISSING

    candidates: list[dict[str, Any]] = []
    for past in history:
        past_type = past.get("type")
        if past_type not in feature.types:
            continue
        # A past event with no value at the key never counts.
        if feature.key:
            if _field(past, feature.key) != current_key:
                continue
        past_ts = parse_ts(past.get("ts"))
        if past_ts is None:
            continue
        if feature.window is not None:
            if not _in_window(past_ts, current_ts, feature.window):
                continue
        candidates.append(past)

    if feature.kind in ("count", "distinct", "sum"):
        # §1.6 item 1: the current event is not "earlier", so it only counts for the
        # inclusive variants.
        if feature.count_current:
            candidates.append(event)

    # Extra filters.
    if feature.amount_min is not None:
        candidates = [
            p
            for p in candidates
            if isinstance(_field(p, "event.amount"), int)
            and _field(p, "event.amount") >= feature.amount_min
        ]
    if feature.amount_max is not None:
        candidates = [
            p
            for p in candidates
            if isinstance(_field(p, "event.amount"), int)
            and _field(p, "event.amount") <= feature.amount_max
        ]
    if feature.success is not None:
        candidates = [
            p for p in candidates if _field(p, "event.success") is feature.success
        ]
    if feature.first_seen_null:
        candidates = [
            p
            for p in candidates
            if _field(p, "event.counterparty.first_seen") is None
        ]

    if feature.kind == "count":
        return len(candidates)

    if feature.kind == "distinct":
        values = {
            _distinct_key(_field(p, feature.value_field))
            for p in candidates
            if _field(p, feature.value_field) is not None
        }
        return len(values)

    if feature.kind == "sum":
        total = 0
        for past in candidates:
            amount = _field(past, "event.amount")
            if isinstance(amount, int):
                total += amount
        return total

    if feature.kind == "max":
        amounts = [
            amount
            for amount in (_field(p, "event.amount") for p in candidates)
            if isinstance(amount, int)
        ]
        # "Largest" / "Missing if none".
        return max(amounts) if amounts else MISSING

    if feature.kind == "latest":
        # The latest matching earlier event. The history is in seq order and ts is
        # strictly increasing with seq, so the last candidate is the latest.
        if not candidates:
            return MISSING
        latest = candidates[-1]
        value = _field(latest, feature.target_field)
        return value if value is not None else MISSING

    if feature.kind == "mins_since":
        if not candidates:
            return MISSING
        latest = candidates[-1]
        latest_ts = parse_ts(latest.get("ts"))
        if latest_ts is None:
            return MISSING
        return whole_minutes(latest_ts, current_ts)

    return MISSING


def compute_features(
    keywords: Iterable[str],
    event: dict[str, Any],
    history: History,
) -> dict[str, Any]:
    """Compute the features the live rules read."""
    return {keyword: compute_feature(keyword, event, history) for keyword in keywords}


def facts_read_in_order(rules: Iterable[dict[str, Any]]) -> list[str]:
    """The built-in facts and features read by the given compiled rules.

    §8.2: the response carries "the value of every feature and every built-in fact
    that an enabled rule of the live ruleset reads". event.* fields are not facts and
    are never echoed.

    The facts come in the order the rules mention them, so the explanation and the
    response read the same way.
    """
    read: list[str] = []
    for rule in rules:
        for fact in _walk_facts(rule.get("when")):
            if not (fact.startswith("f.") or fact in BUILTIN_FACTS):
                continue
            if fact not in read:
                read.append(fact)
    return read


def keywords_read_by(rules: Iterable[dict[str, Any]]) -> set[str]:
    """Every keyword the given compiled rules read, event fields included.

    The rule engine needs the event fields too; only the response leaves them out.
    """
    read: set[str] = set()
    for rule in rules:
        for fact in _walk_facts(rule.get("when")):
            if fact.startswith("event."):
                read.add(fact)
            elif fact.startswith("f.") or fact in BUILTIN_FACTS:
                read.add(fact)
    return read


def _walk_facts(condition: Any) -> Iterable[str]:
    """Yield every fact name mentioned in a condition tree."""
    if not isinstance(condition, dict):
        return
    if "fact" in condition:
        yield condition["fact"]
    for key in ("all", "any"):
        for child in condition.get(key) or []:
            yield from _walk_facts(child)
    if "not" in condition:
        yield from _walk_facts(condition["not"])
