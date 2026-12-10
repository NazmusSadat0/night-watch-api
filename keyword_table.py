"""The Keyword Table (Rule Language §2) as data.

Everything a rule can read is here: the event fields, the eight built-in facts and
the thirty-six features. A fact that is not in this table is missing, and a rule that
mentions one reads a missing fact rather than raising an error (Rule Language §1.6
item 5, §1.4).

The feature definitions were transcribed from the PDF's Keyword Table. The PDF lays the
keyword column and the definition column out independently, so the pairing below was
checked entry by entry against the definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

# --- Event fields (§2 "Event fields") ----------------------------------------------

#: Event fields, as dotted paths. A path absent from the current event, or whose value
#: is null, is missing. An empty string is present.
EVENT_FIELDS = frozenset(
    {
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    }
)

# --- Built-in facts (§2 "Built-in facts") ------------------------------------------

BUILTIN_FACTS = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)

# --- Features (§2 "Features") ------------------------------------------------------

OUTGOING_TYPES = ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")


@dataclass(frozen=True)
class Feature:
    """One feature of the Keyword Table.

    kind:
        "count"     - number of qualifying past events (0 if none)
        "sum"       - sum of event.amount over qualifying past events (0 if none)
        "max"       - largest event.amount over qualifying past events (missing if none)
        "distinct"  - number of distinct values of a field (0 if none)
        "latest"    - a field of the latest qualifying past event (missing if none)
        "mins_since"- whole minutes since the latest qualifying past event (missing if none)

    key: the field the past event and the current event must share, and which the
    current event must have for the feature to exist at all.
    amount_min / amount_max: extra bounds on event.amount.
    success: require event.success to equal this value.
    first_seen_null: require event.counterparty.first_seen to be missing or null.
    count_current: whether the current event itself counts (it is not "earlier", so
        this only ever applies to the inclusive variants).
    """

    kind: str
    types: Sequence[str]
    window: int | None = None
    key: str | None = None
    value_field: str | None = None
    amount_min: int | None = None
    amount_max: int | None = None
    success: bool | None = None
    first_seen_null: bool = False
    count_current: bool = False
    #: field to read off the matching past event for "latest" / "mins_since".
    target_field: str | None = None


def _f(**kwargs: Any) -> Feature:
    return Feature(**kwargs)


#: Every feature keyword, with its definition.
FEATURES: dict[str, Feature] = {
    # -- agents, bills, cards ------------------------------------------------------
    "f.agents_90m": _f(
        kind="distinct",
        types=("MFS_CASHOUT",),
        window=90,
        key="event.account_id",
        value_field="event.agent_id",
        count_current=True,
    ),
    "f.bills_20m": _f(
        kind="count",
        types=("BILL_PAY",),
        window=20,
        key="event.account_id",
    ),
    "f.card_30m": _f(
        kind="count", types=("CARD_TXN",), window=30, key="event.card_id"
    ),
    "f.card_cnt_5m": _f(
        kind="count", types=("CARD_TXN",), window=5, key="event.card_id"
    ),
    "f.card_count_10m": _f(
        kind="count", types=("CARD_TXN",), window=10, key="event.card_id"
    ),
    "f.card_txn_15m": _f(
        kind="count", types=("CARD_TXN",), window=15, key="event.card_id"
    ),
    "f.card_max_120m": _f(
        kind="max",
        types=("CARD_TXN",),
        window=120,
        key="event.card_id",
        count_current=True,
    ),
    "f.card_max_30m": _f(
        kind="max", types=("CARD_TXN",), window=30, key="event.card_id"
    ),
    # -- cash-outs -----------------------------------------------------------------
    "f.cash_count_60m": _f(
        kind="count", types=("MFS_CASHOUT",), window=60, key="event.customer.id"
    ),
    "f.cashouts_10m": _f(
        kind="count", types=("MFS_CASHOUT",), window=10, key="event.account_id"
    ),
    "f.cash_max_45m": _f(
        kind="max", types=("MFS_CASHOUT",), window=45, key="event.account_id"
    ),
    # -- payees and customers ------------------------------------------------------
    "f.cp_senders_30m": _f(
        kind="distinct",
        types=("TRANSFER",),
        window=30,
        key="event.counterparty.account_id",
        value_field="event.account_id",
        count_current=True,
    ),
    "f.cust_amt_60m": _f(
        kind="sum",
        types=("TRANSFER", "LOGIN"),
        window=60,
        key="event.customer.id",
    ),
    # -- devices -------------------------------------------------------------------
    "f.dev_big_60m": _f(
        kind="count",
        types=("TRANSFER", "MFS_CASHOUT"),
        window=60,
        key="event.device_id",
        amount_min=10000,
    ),
    "f.dev_fail_30m": _f(
        kind="count",
        types=("LOGIN",),
        window=30,
        key="event.device_id",
        success=False,
    ),
    "f.dev_people_60m": _f(
        kind="distinct",
        types=("LOGIN", "TRANSFER"),
        window=60,
        key="event.device_id",
        value_field="event.customer.id",
    ),
    "f.devices_60m": _f(
        kind="distinct",
        types=("LOGIN",),
        window=60,
        key="event.customer.id",
        value_field="event.device_id",
    ),
    # -- failed logins -------------------------------------------------------------
    "f.failed_25m": _f(
        kind="count",
        types=("LOGIN",),
        window=25,
        key="event.customer.id",
        success=False,
    ),
    # "N is 20, 30, 45 or 60; no other window is defined."
    **{
        f"f.failed_logins_{n}m": _f(
            kind="count",
            types=("LOGIN",),
            window=n,
            key="event.customer.id",
            success=False,
        )
        for n in (20, 30, 45, 60)
    },
    # -- latest / minutes since ----------------------------------------------------
    "f.last_memo": _f(
        kind="latest",
        types=("TRANSFER",),
        key="event.account_id",
        target_field="event.memo",
    ),
    "f.last_out_memo": _f(
        kind="latest",
        types=("TRANSFER", "MFS_CASHOUT"),
        key="event.account_id",
        target_field="event.memo",
    ),
    "f.last_reset_method": _f(
        kind="latest",
        types=("PASSWORD_RESET",),
        key="event.customer.id",
        target_field="event.method",
    ),
    "f.mins_since_device_change": _f(
        kind="mins_since",
        types=("DEVICE_CHANGE",),
        key="event.customer.id",
    ),
    "f.mins_since_fail": _f(
        kind="mins_since",
        types=("LOGIN",),
        key="event.customer.id",
        success=False,
    ),
    "f.mins_since_login": _f(
        kind="mins_since",
        types=("LOGIN",),
        key="event.customer.id",
        success=True,
    ),
    "f.mins_since_out": _f(
        kind="mins_since",
        types=OUTGOING_TYPES,
        key="event.account_id",
    ),
    "f.mins_since_reset": _f(
        kind="mins_since",
        types=("PASSWORD_RESET",),
        key="event.customer.id",
    ),
    "f.mins_since_sim_swap": _f(
        kind="mins_since",
        types=("SIM_SWAP",),
        key="event.customer.id",
    ),
    "f.new_device": _f(
        kind="latest",
        types=("DEVICE_CHANGE",),
        key="event.customer.id",
        target_field="event.new_device_id",
    ),
    # -- outgoing payments ---------------------------------------------------------
    "f.out_cnt_60m": _f(
        kind="count", types=OUTGOING_TYPES, window=60, key="event.account_id"
    ),
    # "N is 10, 15, 20, 25 or 30; no other window is defined."
    **{
        f"f.out_count_{n}m": _f(
            kind="count", types=OUTGOING_TYPES, window=n, key="event.account_id"
        )
        for n in (10, 15, 20, 25, 30)
    },
    # "N is 15, 30, 60 or 90; no other window is defined."
    **{
        f"f.out_sum_{n}m": _f(
            kind="sum", types=OUTGOING_TYPES, window=n, key="event.account_id"
        )
        for n in (15, 30, 60, 90)
    },
    "f.out_new_sum_90m": _f(
        kind="sum",
        types=("TRANSFER",),
        window=90,
        key="event.account_id",
        first_seen_null=True,
    ),
    "f.out_sum_30m_inc": _f(
        kind="sum",
        types=OUTGOING_TYPES,
        window=30,
        key="event.account_id",
        count_current=True,
    ),
    # -- payers / senders ----------------------------------------------------------
    "f.payers_60m": _f(
        kind="distinct",
        types=("TRANSFER",),
        window=60,
        key="event.counterparty.account_id",
        value_field="event.account_id",
    ),
    "f.senders_15m": _f(
        kind="distinct",
        types=("TRANSFER",),
        window=15,
        key="event.counterparty.account_id",
        value_field="event.account_id",
        count_current=True,
    ),
    "f.senders_to_cp_60m": _f(
        kind="distinct",
        types=("TRANSFER",),
        window=60,
        key="event.counterparty.account_id",
        value_field="event.account_id",
        count_current=True,
    ),
    # -- cards ---------------------------------------------------------------------
    "f.small_card_10m": _f(
        kind="count",
        types=("CARD_TXN",),
        window=10,
        key="event.card_id",
        amount_max=100,
    ),
    "f.tr_max_60m": _f(
        kind="max", types=("TRANSFER",), window=60, key="event.account_id"
    ),
}

#: The keyword a rule falls back to when it mentions something the table does not
#: define. It is deliberately not in FEATURES, so it always evaluates as missing.
UNKNOWN_FACT = "f.__unknown__"

#: Every keyword a rule may read.
ALL_FACTS = EVENT_FIELDS | BUILTIN_FACTS | frozenset(FEATURES) | {UNKNOWN_FACT}

#: Outcome words (Rule Language §2 "Outcome words").
REASON_WORDS = {
    "account takeover": "ACCOUNT_TAKEOVER",
    "mule activity": "MULE_ACTIVITY",
    "social engineering scam": "SOCIAL_ENGINEERING_SCAM",
    "card testing": "CARD_TESTING",
    "dormant reactivation": "DORMANT_REACTIVATION",
    "no fraud reason": "NONE",
}

DECISION_WORDS = {
    "approve": "APPROVE",
    "hold": "HOLD",
    "decline": "DECLINE",
}


def is_feature(keyword: str) -> bool:
    return keyword in FEATURES


def is_builtin(keyword: str) -> bool:
    return keyword in BUILTIN_FACTS


def is_event_field(keyword: str) -> bool:
    return keyword in EVENT_FIELDS


def is_known(keyword: str) -> bool:
    """True when the Keyword Table defines the keyword."""
    return keyword in ALL_FACTS
