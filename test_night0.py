"""Replay Night 0 against a running Night Watch service and check every answer.

Standalone script — stdlib plus httpx, no pytest. Run the service first:

    ./.venv/Scripts/python.exe -m uvicorn main:app --port 8000
    ./.venv/Scripts/python.exe test_night0.py

The runner reproduces the grader's delivery order (Problem Statement §6): seq-wave
deliveries in seq order, out-of-order waves in the order the night file gives. Night 0
declares one ooo wave with order [4, 3], so seq 4 is delivered before seq 3 even though
the file lists them the other way round. The members of a wave are sent concurrently,
so the service has to hold seq 4 until seq 3 arrives.

Every delivery is graded in full against the fixture: the status, the decision, the
reason codes, the matched rules, the actions, the balance and every value inside the
facts. `explanation` is not graded (§8.2).

References: §6 how a night is run, §6.2 timing, §8 response schema, §11 scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_FIXTURE = Path(__file__).with_name("Night_Watch_Night_0.json")

#: §6.2 — a stagger inside an out-of-order wave is at most 100 ms.
WAVE_STAGGER_SECONDS = 0.1

#: §6.2 — each /decide call is answered within 8 s.
REQUEST_TIMEOUT_SECONDS = 8.0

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

#: §8.1 — the decisions a response may carry.
VALID_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE", "ACK"})

#: Fields the grader checks (§11). `explanation` is not among them (§8.2).
GRADED_FIELDS = (
    "decision",
    "reason_codes",
    "matched_rules",
    "actions",
    "balance_after",
    "facts",
)


# --- Fixture ---------------------------------------------------------------------


def load_fixture(path: Path) -> dict[str, Any]:
    """Load the night file and check it has the shape the runner relies on."""
    try:
        with path.open(encoding="utf-8") as handle:
            fixture = json.load(handle)
    except FileNotFoundError:
        raise SystemExit(f"fixture not found: {path}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"fixture is not valid JSON: {path}: {exc}")

    if not isinstance(fixture, dict) or not isinstance(fixture.get("deliveries"), list):
        raise SystemExit(f"fixture has no deliveries list: {path}")
    return fixture


def compute_delivery_order(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    """Order the deliveries the way the grader sends them.

    Seq-wave deliveries go in ascending seq. An out-of-order wave is delivered as one
    contiguous block, its members permuted by the wave's `order` list; the block is
    anchored at the lowest-seq member.

    A wave member missing from `order` is appended after the ordered members, which
    keeps the wave contiguous. That ordering is unspecified by the file, so it is
    reported as a warning rather than assumed silently.
    """
    deliveries = fixture["deliveries"]
    by_seq: dict[int, dict[str, Any]] = {}
    wave_of_seq: dict[int, str] = {}

    for delivery in deliveries:
        event = delivery.get("event") or {}
        seq = event.get("seq")
        if not isinstance(seq, int):
            raise SystemExit(f"delivery without an integer seq: {delivery!r}")
        if seq in by_seq:
            raise SystemExit(f"fixture repeats seq {seq}")
        by_seq[seq] = delivery
        wave_of_seq[seq] = delivery.get("wave", "seq")

    waves = fixture.get("waves") or []
    ooo_members: dict[str, list[int]] = {}
    ooo_order: dict[str, list[int]] = {}
    wave_id: dict[str, str] = {}

    for wave in waves:
        if wave.get("kind") != "ooo":
            continue
        label = wave.get("id", wave["kind"])
        members = sorted(s for s, w in wave_of_seq.items() if w == label)
        if not members:
            continue
        ooo_members[label] = members
        ooo_order[label] = [s for s in wave.get("order", []) if isinstance(s, int)]
        wave_id[label] = label

    warnings: list[str] = []
    ordered: list[dict[str, Any]] = []
    emitted: set[int] = set()
    block_for_seq: dict[int, str] = {}
    for label, members in ooo_members.items():
        for seq in members:
            block_for_seq[seq] = label

    # Anchor each ooo block at its lowest-seq member and emit the rest in seq order.
    anchors = {members[0]: label for label, members in ooo_members.items()}
    for seq in sorted(by_seq):
        if seq in emitted:
            continue
        if seq in anchors:
            label = anchors[seq]
            members = ooo_members[label]
            order = [s for s in ooo_order[label] if s in members]
            covered = set(order)
            remainder = [s for s in members if s not in covered]
            if remainder:
                warnings.append(
                    f"ooo wave {label!r} does not list seq(s) {remainder} in its order; "
                    "appending them after the ordered members"
                )
            for member in order + remainder:
                ordered.append(by_seq[member])
                emitted.add(member)
        else:
            ordered.append(by_seq[seq])
            emitted.add(seq)

    if emitted != set(by_seq):
        missing = sorted(set(by_seq) - emitted)
        raise SystemExit(f"delivery order lost seq(s): {missing}")

    fixture.setdefault("_warnings", []).extend(warnings)
    fixture["_ordered_deliveries"] = ordered
    return ordered


# --- Comparison ------------------------------------------------------------------


def same_value(actual: Any, expected: Any) -> bool:
    """Type-aware equality: 15 != 15.0 and True != 1."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
    if isinstance(expected, int) and isinstance(actual, int):
        return actual == expected
    if isinstance(expected, float) and isinstance(actual, float):
        return actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return False
    if isinstance(expected, str) and isinstance(actual, str):
        return actual == expected
    return actual == expected


def compare_facts(
    actual: Any, expected: Any
) -> tuple[list[str], list[str]]:
    """Compare the graded facts. Returns (failures, notes).

    §8.2: every value inside `facts` is graded separately; names that are not in the
    keyword table are not graded, so extra keys in the actual body are ignored, but a
    graded key that is missing is a failure.
    """
    failures: list[str] = []
    notes: list[str] = []
    if not isinstance(actual, dict):
        return [f"facts: expected an object, got {type(actual).__name__}"], notes
    for key, expected_value in expected.items():
        if key not in actual:
            failures.append(f"facts.{key}: missing (expected {expected_value!r})")
        elif not same_value(actual[key], expected_value):
            failures.append(
                f"facts.{key}: expected {expected_value!r}, got {actual[key]!r}"
            )
    extra = sorted(set(actual) - set(expected))
    if extra:
        notes.append(f"facts: ignoring not-graded extra key(s) {extra}")
    return failures, notes


def compare_actions(actual: Any, expected: Any) -> list[str]:
    """Compare the actions. Each element is compared on its type and its account."""
    failures: list[str] = []
    if not isinstance(actual, list):
        return [f"actions: expected a list, got {actual!r}"]
    if len(actual) != len(expected):
        return [f"actions: expected {len(expected)} action(s), got {len(actual)}"]
    for index, (actual_action, expected_action) in enumerate(zip(actual, expected)):
        if not isinstance(actual_action, dict):
            failures.append(f"actions[{index}]: expected an object, got {actual_action!r}")
            continue
        if actual_action.get("type") != expected_action.get("type"):
            failures.append(
                f"actions[{index}].type: expected {expected_action.get('type')!r}, "
                f"got {actual_action.get('type')!r}"
            )
        if actual_action.get("account_id") != expected_action.get("account_id"):
            failures.append(
                f"actions[{index}].account_id: expected "
                f"{expected_action.get('account_id')!r}, "
                f"got {actual_action.get('account_id')!r}"
            )
    return failures


def compare_body(
    actual: Any, expected: dict[str, Any], money: bool
) -> tuple[list[str], list[str], list[str]]:
    """Compare a response body against the fixture. Returns (failures, notes).

    §11: every graded field of a response is one check — the status, the decision,
    the reason codes, the matched rules, the actions, the balance and every value
    inside the facts. `explanation` is not graded (§8.2).
    """
    failures: list[str] = []
    notes: list[str] = []

    if not isinstance(actual, dict):
        return [f"body: expected a JSON object, got {type(actual).__name__}"], notes

    for field_name in GRADED_FIELDS:
        if field_name not in expected:
            continue
        if field_name == "facts":
            fact_failures, fact_notes = compare_facts(
                actual.get("facts", {}), expected["facts"]
            )
            failures.extend(fact_failures)
            notes.extend(fact_notes)
            continue
        if field_name == "actions":
            action_failures = compare_actions(
                actual.get("actions"), expected["actions"]
            )
            failures.extend(action_failures)
            continue
        if field_name not in actual:
            failures.append(f"{field_name}: missing (expected {expected[field_name]!r})")
        elif not same_value(actual[field_name], expected[field_name]):
            failures.append(
                f"{field_name}: expected {expected[field_name]!r}, got {actual[field_name]!r}"
            )

    if "explanation" in expected:
        if not isinstance(actual.get("explanation"), str):
            failures.append(
                f"explanation: expected a string, got {actual.get('explanation')!r}"
            )

    return failures, notes


# --- Replay ----------------------------------------------------------------------


def check_health(client: httpx.Client) -> list[str]:
    """Check GET /health. Returns failures; an empty list means the service is ready."""
    try:
        response = client.get("/health")
    except httpx.ConnectError:
        raise SystemExit(
            f"service not reachable at {client.base_url}\n"
            "start it with: ./.venv/Scripts/python.exe -m uvicorn main:app --port 8000"
        )
    except httpx.RequestError as exc:
        raise SystemExit(f"service not reachable at {client.base_url}: {exc}")

    failures: list[str] = []
    if response.status_code != 200:
        failures.append(f"status: expected 200, got {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        failures.append("body: expected JSON")
        return failures
    if body != {"status": "ok"}:
        failures.append(f"body: expected {{'status': 'ok'}}, got {body!r}")
    return failures


def _post(client: httpx.Client, delivery: dict[str, Any]) -> dict[str, Any]:
    """POST one delivery and collect the result."""
    event = delivery["event"]
    wave = delivery.get("wave", "seq")
    try:
        response = client.post("/decide", json=event)
        status = response.status_code
        try:
            body = response.json()
        except ValueError:
            body = None
    except httpx.RequestError as exc:
        status = 0
        body = {"error": f"request failed: {exc}"}

    return {
        "delivery": delivery,
        "event": event,
        "wave": wave,
        "status": status,
        "body": body,
    }


def replay(client: httpx.Client, ordered: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """POST every delivery and collect the result.

    The members of an out-of-order wave are sent at the same time, staggered by at
    most 100 ms (§6.2), so the service has to hold the early one until the missing
    event arrives.
    """
    results: list[dict[str, Any]] = []
    index = 0

    while index < len(ordered):
        wave = ordered[index].get("wave", "seq")
        block: list[dict[str, Any]] = []
        while index < len(ordered) and ordered[index].get("wave", "seq") == wave:
            block.append(ordered[index])
            index += 1

        if wave == "seq" or len(block) == 1:
            for delivery in block:
                results.append(_post(client, delivery))
            continue

        with ThreadPoolExecutor(max_workers=len(block)) as pool:
            futures = []
            for index, delivery in enumerate(block):
                futures.append(pool.submit(_post, client, delivery))
                if index < len(block) - 1:
                    # §6.2: stagger inside an out-of-order wave, at most 100 ms.
                    # The next member of the wave is submitted before the current
                    # one has been answered, so the service has to hold the early
                    # one until the missing event arrives.
                    time.sleep(WAVE_STAGGER_SECONDS)
            results.extend(future.result() for future in futures)

    return results


# --- Report ----------------------------------------------------------------------


def report(fixture: dict[str, Any], results: list[dict[str, Any]]) -> int:
    """Print the report and return the exit code."""
    print(f"=== Night Watch replay: {fixture.get('night')} ===")
    print(f"Base URL: {os.environ.get('NIGHT_WATCH_BASE_URL', DEFAULT_BASE_URL)}")
    order = [r["event"]["seq"] for r in results]
    print(f"Delivery order: {', '.join(str(s) for s in order)}")
    for wave in fixture.get("waves") or []:
        print(f"  wave {wave.get('kind')!r} order {wave.get('order')!r} applied")
    for warning in fixture.get("_warnings") or []:
        print(f"  WARNING: {warning}")
    print()

    passed = failed = 0

    for result in results:
        event = result["event"]
        delivery = result["delivery"]
        expected = delivery.get("body") or {}
        expected_status = delivery.get("status")
        money = event.get("type") in MONEY_EVENT_TYPES

        failures: list[str] = []
        if result["status"] != expected_status:
            failures.append(f"status: expected {expected_status}, got {result['status']}")
        body_failures, notes = compare_body(result["body"], expected, money)
        failures.extend(body_failures)

        label = f"seq={event.get('seq')} {event.get('type')}"
        head = f"[{label:>28}] wave={result['wave']:<4} status={result['status']}"
        if failures:
            failed += 1
            print(f"{head} FAIL")
            print(f"    expected: {json.dumps(expected, sort_keys=True)}")
            print(f"    got     : {json.dumps(result['body'], sort_keys=True)}")
            for failure in failures:
                print(f"    {failure}")
        else:
            passed += 1
            print(f"{head} PASS")
        for note in notes:
            print(f"    note: {note}")

    print()
    print("=" * 57)
    print(f"PASS: {passed}   FAIL: {failed}")
    print("=" * 57)

    return 1 if failed else 0


# --- Entry point -----------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay Night 0 against the service.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("NIGHT_WATCH_BASE_URL", DEFAULT_BASE_URL),
        help="base URL of the service (default: %(default)s)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE,
        help="night file to replay (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    fixture = load_fixture(args.fixture)
    ordered = compute_delivery_order(fixture)

    with httpx.Client(base_url=args.base_url, timeout=REQUEST_TIMEOUT_SECONDS) as client:
        health_failures = check_health(client)
        if health_failures:
            print(f"[health] GET {args.base_url}/health FAIL")
            for failure in health_failures:
                print(f"    {failure}")
            return 1
        print(f"[health] GET {args.base_url}/health -> 200 {json.dumps({'status': 'ok'})} PASS")
        print()

        results = replay(client, ordered)

    return report(fixture, results)


if __name__ == "__main__":
    sys.exit(main())
