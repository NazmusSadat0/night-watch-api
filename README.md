# NIGHT WATCH — Real-Time Banking Fraud Detection API

**NIGHT WATCH** is a stateful, real-time banking fraud-detection microservice built for **Mission 01**. It translates plain-English fraud policies into executable rules using a parallel multi-model Gemini pipeline, resolves out-of-order event streams, and enforces transactional integrity across live account balances, hold capacities, and account freezes.

---

## Table of Contents

- [Overview & Core Capabilities](#overview--core-capabilities)
- [Tech Stack](#tech-stack)
- [System Architecture](#system-architecture)
- [Event Lifecycle & Fraud Engine](#event-lifecycle--fraud-engine)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Local Setup & Running](#local-setup--running)
- [Verification & Test Suites](#verification--test-suites)
- [Deployment & Uptime](#deployment--uptime)

---

## Overview & Core Capabilities

Modern payment rails face two simultaneous challenges: fraud policies change rapidly in plain language, and distributed event streams arrive out of order under network jitter. NIGHT WATCH solves both in a single unified service:

- **Natural-Language Rule Compilation (`compiler.py`)**: Converts human-written fraud rules into structured, deterministic predicates using a parallel Gemini model chain (`gemini-3.5-flash` primary, cascading to `gemini-3.8-flash` and `gemini-3.5-flash-lite`) with in-memory caching and a deterministic local parser fallback.
- **Out-of-Order Event Sequencing (`main.py`)**: Buffers early-arriving events within concurrent waves until missing sequence numbers arrive, guaranteeing strict `seq` execution order without blocking parallel requests.
- **Idempotency & Strict Contract Enforcement**: Replays identical responses for duplicate deliveries (`seq` + identical payload) while rejecting mismatched payloads (`409`), stale sequence numbers (`409`), malformed inputs (`400`), and invalid rule definitions (`422`) without corrupting session turns.
- **Stateful Banking & Ledger Controls**: Maintains isolated per-session state covering account balances, rolling hourly hold capacities, `LEGIT` / `FRAUD` hold capture and release verdicts, account freezes, and internal account-to-account transfers.

---

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Web Framework** | Python, FastAPI, Uvicorn | High-concurrency async/threaded HTTP API and request routing |
| **Validation & Models** | Pydantic | Strict schema validation and typed error responses |
| **LLM Rule Engine** | Google Gemini API (`google-genai`) | Multi-model fallback chain for plain-English rule compilation |
| **Concurrency** | `ThreadPoolExecutor`, `threading` | Parallel rule compilation and thread-safe out-of-order wave synchronization |
| **Testing** | `httpx`, Custom Test Harnesses | Unit, behavioral (`79` cases), LLM fallback, and live replay verification |
| **Hosting & Monitoring** | Render, UptimeRobot | Cloud deployment with 5-minute `/health` keep-alive monitoring |

---

## System Architecture

```mermaid
flowchart LR
    Client["Event Stream / Evaluator"] -->|POST /decide| Gateway["FastAPI Gateway & Schema Validation"]
    Gateway -->|400 / 409 / 422| Err["Immediate Error Response (Turn Preserved)"]
    Gateway -->|Valid Event| Buffer["Sequence & Idempotency Buffer"]

    Buffer -->|SESSION_START / RULES_UPDATE| Compiler["Parallel Rule Compiler"]
    Compiler -->|Primary Chain| Gemini["Gemini Models (3.5-flash -> 3.8-flash -> 3.5-flash-lite)"]
    Compiler -->|Fallback| Local["Deterministic Local Rule Parser"]
    Gemini --> Ruleset["Active Session Policy"]
    Local --> Ruleset

    Buffer -->|In-Order Event| Pipeline["7-Step Banking & Fraud Pipeline"]
    Ruleset --> Pipeline
    Pipeline --> Ledger[("Isolated Session State: Balances, Holds, Freezes, Payees")]
    Pipeline --> Out["Decision Response (APPROVE / HOLD / DECLINE / ACK)"]
```

---

## Event Lifecycle & Fraud Engine

### Supported Event Types

1. **`SESSION_START`**: Initializes an isolated night session, seeds starting account balances, and compiles the initial ruleset.
2. **`LOGIN`**: Records authentication telemetry (device, IP, location, timestamp) into the account's behavioral state.
3. **`SIM_SWAP`**: Logs carrier SIM change events used to compute real-time derived risk facts (e.g., `minutes_since_sim_swap`).
4. **`RULES_UPDATE`**: Atomically compiles and hot-swaps the active fraud ruleset mid-session (returns `422` if a rule cannot be compiled, keeping the prior ruleset intact).
5. **`TRANSFER`**: Evaluates outgoing, incoming, or internal transfers against account status, balances, derived facts, and active rules (`APPROVE`, `HOLD`, or `DECLINE`).
6. **`VERDICT`**: Resolves an existing `HOLD` transaction:
   - `LEGIT`: Captures the reserved funds permanently.
   - `FRAUD`: Releases the reserved funds back to the account and flags the payee as a known fraudster.
7. **`SESSION_END`**: Finalizes and closes the session stream.

### Key Banking & Risk Mechanics

- **Rolling Hourly Hold Capacity**: Each account enforces a maximum number of active holds per hour. If a rule triggers a `HOLD` once capacity is exhausted, the decision degrades cleanly to `APPROVE` with a capacity reason code while preserving matched rule telemetry.
- **Account Freeze Semantics**: When a rule triggers a freeze action, the account is locked against all subsequent outgoing transfers (`DECLINE`), while incoming transfers (`money_in`) continue to be approved and credited.
- **Derived Behavioral Facts**: Fact extraction dynamically tracks only the signals referenced by the live ruleset—such as `minutes_since_sim_swap`, new payee status, and velocity metrics.

---

## API Reference

### `GET /health`

Liveness probe used by evaluators and uptime monitors.

**Response (`200 OK`):**
```json
{
  "status": "ok"
}
```

---

### `POST /decide`

Ingests a single session event, enforces sequence ordering, updates financial state, and returns a fraud decision or acknowledgment.

**Sample Request (`TRANSFER`):**
```json
{
  "session_id": "night-01",
  "seq": 6,
  "type": "TRANSFER",
  "timestamp": "2026-12-10T02:15:00Z",
  "account_id": "ACC-1001",
  "payee_id": "PAYEE-909",
  "amount": 4500.00,
  "rail": "FAST"
}
```

**Sample Response (`200 OK`):**
```json
{
  "session_id": "night-01",
  "seq": 6,
  "decision": "HOLD",
  "reason_codes": ["RULE_MATCH"],
  "matched_rules": ["R-ATO-02"],
  "actions": ["RESERVE_HOLD"],
  "balance_after": 5500.00,
  "explanation": "Transfer held due to recent SIM swap activity prior to transfer."
}
```

### HTTP Status Codes

| Status | Meaning | Behavior |
| :--- | :--- | :--- |
| **`200`** | Processed / Idempotent Replay | Returns decision (`APPROVE`, `HOLD`, `DECLINE`) or `ACK`. Duplicate `seq` with identical payload returns the cached response. |
| **`400`** | Validation Error | `MALFORMED_JSON`, `MISSING_FIELD`, `UNKNOWN_TYPE`, `INVALID_FIELD`, `UNKNOWN_SESSION`, or `UNKNOWN_ACCOUNT`. Does **not** consume a sequence turn. |
| **`409`** | Sequence / Payload Conflict | `STALE_SEQ` (late event behind current sequence cursor) or `PAYLOAD_MISMATCH` (duplicate `seq` with altered body). |
| **`422`** | Rule Compilation Failure | Returned on `SESSION_START` or `RULES_UPDATE` when a rule cannot be compiled; session continues safely with previous rules. |

---

## Project Structure

```text
night-watch-api/
├── main.py                # FastAPI endpoints, wave sequence buffer, and 7-step banking engine
├── compiler.py            # Parallel Gemini fallback chain, caching, and local rule compiler
├── requirements.txt       # Locked Python dependencies
├── test_compiler.py       # Unit tests for rule compilation predicates (12 assertions)
├── test_llm_compiler.py   # Tests for Gemini fallback chain, caching, and parallel execution
├── test_behaviour.py      # Full behavioral test suite covering all edge cases (79 assertions)
└── test_night0.py         # End-to-end Night 0 replay runner against local or live URLs
```

---

## Local Setup & Running

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone <your-repo-url>
   cd night-watch-api
   python -m venv .venv
   source .venv/bin/activate        # Linux / macOS
   .venv\Scripts\Activate.ps1       # Windows PowerShell
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file (gitignored) or export your Gemini API key:
   ```bash
   export GEMINI_API_KEY="your_gemini_api_key"
   ```

4. **Start the API server:**
   ```bash
   uvicorn main:app --port 8000
   ```
   Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

---

## Verification & Test Suites

Run the full verification suite locally with the server running on port `8000`:

```bash
python test_compiler.py       # 12/12 PASS — Rule predicate & AST verification
python test_llm_compiler.py   # LLM fallback, timeout, and cache verification
python test_behaviour.py      # 79/79 PASS — State, holds, freezes, OOO waves, 400/409/422 contracts
python test_night0.py         # 7/7 PASS — Full Night 0 (P-03) end-to-end replay
```

To run the Night 0 replay against a deployed instance:

```bash
NIGHT_WATCH_BASE_URL="[https://night-watch-api.onrender.com](https://night-watch-api.onrender.com)" python test_night0.py
```

---

## Deployment & Uptime

- **Production Base URL:** `https://night-watch-api.onrender.com`
- **Environment Configuration:** `GEMINI_API_KEY` is injected via the Render Web Service **Environment** dashboard.
- **Cold-Start Prevention:** An UptimeRobot HTTP(s) monitor pings `https://night-watch-api.onrender.com/health` every 5 minutes to keep the service warm and responsive for evaluation traffic.
