"""Check the keyword table of the code against the PDF's keyword table.

The table of the PDF is two columns that the PDF itself lays out independently, so
the extraction pairs the keywords with the definitions in reading order. This script
re-derives those pairs from the extracted text and checks the code against them:

* every feature matches its definition — the event types, the key, the window, the
  filters and whether the current event counts;
* the event fields are exactly the ones of the PDF;
* the built-in facts are exactly the ones of the PDF.

Run it after changing keyword_table.py:

    ./.venv/Scripts/python.exe audit_features.py

The text is taken from the PDF with pdftotext; pass a file instead to use an
extraction of your own.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from keyword_table import BUILTIN_FACTS, EVENT_FIELDS, FEATURES  # noqa: E402

PDF = Path(__file__).with_name("Night_Watch_Rule_Language.pdf")


def extract(pdf: Path) -> str:
    """The text of the PDF, in reading order.

    `pdftotext` without `-layout`: the table of the PDF is two columns that the PDF
    itself lays out independently, and only the reading order pairs a keyword with
    its definition.
    """
    tool = shutil.which("pdftotext") or "/mingw64/bin/pdftotext"
    if not Path(tool).exists():
        raise SystemExit(f"pdftotext not found at {tool}")
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as handle:
        out = Path(handle.name)
    try:
        subprocess.run([tool, str(pdf), str(out)], check=True)
        return out.read_text(encoding="utf-8", errors="replace")
    finally:
        out.unlink(missing_ok=True)

#: The type names the PDF uses, and the event types they stand for.
TYPE_NAMES = {
    "TRANSFER": ("TRANSFER",),
    "MFS_CASHOUT": ("MFS_CASHOUT",),
    "CARD_TXN": ("CARD_TXN",),
    "BILL_PAY": ("BILL_PAY",),
    "LOGIN": ("LOGIN",),
    "SIM_SWAP": ("SIM_SWAP",),
    "DEVICE_CHANGE": ("DEVICE_CHANGE",),
    "PASSWORD_RESET": ("PASSWORD_RESET",),
    "TRANSFER, MFS_CASHOUT": ("TRANSFER", "MFS_CASHOUT"),
    "TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY": (
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
    ),
    "LOGIN, TRANSFER": ("LOGIN", "TRANSFER"),
    "TRANSFER, LOGIN": ("TRANSFER", "LOGIN"),
}

#: The key each definition names, and the field of the code it must be.
KEY_NAMES = {
    "account_id": "event.account_id",
    "card_id": "event.card_id",
    "customer.id": "event.customer.id",
    "counterparty.account_id": "event.counterparty.account_id",
    "device_id": "event.device_id",
}


def pairs(text: str) -> list[tuple[list[str], str]]:
    """Pair the keywords of the table with their definitions, in reading order.

    The table prints a block of keywords, then a block of meanings, and the two
    blocks have the same length: the first keyword belongs to the first meaning,
    the second to the second, and so on.
    """
    lines = text.splitlines()

    # The feature table starts at the "Features" heading and ends where the event
    # types table begins.
    start = next(i for i, line in enumerate(lines) if line.strip() == "Features")
    end = next(
        i
        for i, line in enumerate(lines[start:], start)
        if line.strip() == "Outcome words"
    )
    body = lines[start:end]

    blocks: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None

    for line in body:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in ("Keyword", "Meaning"):
            current = (stripped, [])
            blocks.append(current)
            continue
        if current is None:
            continue
        kind, entries = current
        if kind == "Keyword":
            entries.extend(re.findall(r"f\.[A-Za-z0-9_{}]+", stripped))
        else:
            # A page footer is not part of a definition.
            if stripped.startswith(("RULE LANGUAGE", "BYTE CITY", "WANTED LEVEL")):
                continue
            if re.fullmatch(r"\d+ / \d+", stripped):
                continue
            entries.append(stripped)

    result: list[tuple[list[str], str]] = []
    keywords: list[str] = []
    index = 0
    while index < len(blocks):
        kind, entries = blocks[index]
        if kind == "Keyword":
            keywords = entries
            index += 1
            continue
        # A block of meanings: its definitions pair with the keywords of the last
        # keyword block, in order.
        for position, meaning in enumerate(entries):
            if position >= len(keywords):
                break
            result.append(([keywords[position]], meaning))
        index += 1
    return result


def main() -> int:
    if len(sys.argv) > 1:
        text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    else:
        text = extract(PDF)

    failures = 0
    checked = 0

    for keyword, definition in pairs(text):
        if keyword[0].startswith("f.failed_logins_{"):
            names = [f"f.failed_logins_{n}m" for n in (20, 30, 45, 60)]
        elif keyword[0].startswith("f.out_count_{"):
            names = [f"f.out_count_{n}m" for n in (10, 15, 20, 25, 30)]
        elif keyword[0].startswith("f.out_sum_{"):
            names = [f"f.out_sum_{n}m" for n in (15, 30, 60, 90)]
        else:
            names = [keyword[0]]

        for name in names:
            feature = FEATURES.get(name)
            if feature is None:
                print(f"FAIL  {name}: not in the code")
                failures += 1
                continue
            checked += 1

            # The event types.
            types = _types(definition)
            if types is not None and set(feature.types) != set(types):
                print(f"FAIL  {name}: types {feature.types} != {types}")
                failures += 1

            # The window.
            window = _window(definition)
            if window is not None and feature.window != window:
                print(f"FAIL  {name}: window {feature.window} != {window}")
                failures += 1

            # The key.
            key = _key(definition)
            if key is not None and feature.key != key:
                print(f"FAIL  {name}: key {feature.key} != {key}")
                failures += 1

            # Whether the current event counts.
            counts_current = "The current event also counts" in definition
            if counts_current != feature.count_current:
                print(
                    f"FAIL  {name}: count_current {feature.count_current} != {counts_current}"
                )
                failures += 1

            # The amount filter.
            amount_min = _amount_min(definition)
            if amount_min is not None and feature.amount_min != amount_min:
                print(f"FAIL  {name}: amount_min {feature.amount_min} != {amount_min}")
                failures += 1

            # The success filter.
            success = _success(definition)
            if success is not None and feature.success is not success:
                print(f"FAIL  {name}: success {feature.success} != {success}")
                failures += 1

            # The upper amount bound.
            amount_max = _amount_max(definition)
            if amount_max is not None and feature.amount_max != amount_max:
                print(f"FAIL  {name}: amount_max {feature.amount_max} != {amount_max}")
                failures += 1

            # The "first_seen is missing or null" filter.
            needs_null = "event.counterparty.first_seen is missing or null" in definition
            if needs_null != feature.first_seen_null:
                print(
                    f"FAIL  {name}: first_seen_null {feature.first_seen_null} != {needs_null}"
                )
                failures += 1

    # --- The event fields and the built-in facts are exactly the ones of the PDF.
    lines = text.splitlines()
    fields_start = next(i for i, line in enumerate(lines) if line.strip() == "Event fields")
    facts_start = next(i for i, line in enumerate(lines) if line.strip() == "Built-in facts")
    features_start = next(i for i, line in enumerate(lines) if line.strip() == "Features")

    pdf_fields = _keywords(lines[fields_start:facts_start], r"event\.[A-Za-z0-9_.]+")
    pdf_facts = _keywords(lines[facts_start:features_start], r"[a-z_]+\.[A-Za-z0-9_.]+")

    if pdf_fields != set(EVENT_FIELDS):
        print(f"FAIL  event fields differ: only in the code {sorted(set(EVENT_FIELDS) - pdf_fields)}")
        print(f"      only in the PDF {sorted(pdf_fields - set(EVENT_FIELDS))}")
        failures += 1
    else:
        print(f"PASS  the {len(EVENT_FIELDS)} event fields match the PDF")

    if pdf_facts != set(BUILTIN_FACTS):
        print(f"FAIL  built-in facts differ: only in the code {sorted(set(BUILTIN_FACTS) - pdf_facts)}")
        print(f"      only in the PDF {sorted(pdf_facts - set(BUILTIN_FACTS))}")
        failures += 1
    else:
        print(f"PASS  the {len(BUILTIN_FACTS)} built-in facts match the PDF")

    print(f"\nchecked {checked} feature(s), {failures} failure(s)")
    return 1 if failures else 0


def _keywords(lines: list[str], pattern: str) -> set[str]:
    """The keywords of a block of the table."""
    found: set[str] = set()
    mode: str | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in ("Keyword", "Meaning"):
            mode = stripped
            continue
        if mode == "Keyword":
            found.update(re.findall(pattern, stripped))
    return found


def _types(definition: str) -> tuple[str, ...] | None:
    match = re.search(r"\(([A-Z_, ]+)\)", definition)
    while match:
        candidate = match.group(1).strip()
        if candidate in TYPE_NAMES:
            return TYPE_NAMES[candidate]
        match = re.search(r"\(([A-Z_, ]+)\)", definition[match.end() :])
    return None


def _window(definition: str) -> int | None:
    match = re.search(r"the (\d+) minutes before", definition)
    if match:
        return int(match.group(1))
    match = re.search(r"in the N minutes before", definition)
    return None


def _key(definition: str) -> str | None:
    match = re.search(
        r"of the same (account|card|customer|payee account|device) \(([a-z_.]+)\)",
        definition,
    )
    if not match:
        return None
    return KEY_NAMES.get(match.group(2))


def _amount_min(definition: str) -> int | None:
    match = re.search(r"event\.amount is at least (\d+)", definition)
    return int(match.group(1)) if match else None


def _amount_max(definition: str) -> int | None:
    match = re.search(r"event\.amount is at most (\d+)", definition)
    return int(match.group(1)) if match else None


def _success(definition: str) -> bool | None:
    match = re.search(r"event\.success equals (true|false)", definition)
    if not match:
        return None
    return match.group(1) == "true"


if __name__ == "__main__":
    sys.exit(main())
