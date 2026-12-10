# NIGHT WATCH — Real-Time Banking Fraud Detection API

A stateful real-time fraud-detection engine that compiles plain-English banking rules into executable policies, resolves out-of-order transaction streams, and enforces live balance, hold, and account-freeze controls.

## Tech Stack

- **Backend Framework:** Python, FastAPI, Uvicorn, Pydantic
- **AI Rule Compilation:** Google Gemini API (`gemini-3.5-flash` primary, with automatic fallback to `gemini-3.8-flash` and `gemini-3.5-flash-lite`) + deterministic local compiler fallback
- **Concurrency & State:** `ThreadPoolExecutor` parallel compilation, per-session sequence buffering, and in-memory transactional ledger
- **Testing & Deployment:** `httpx`, custom unit/behavioral/replay suites (`94+` assertions), Render Web Service, UptimeRobot

## System Architecture

```mermaid
flowchart LR
    Client["Event Stream / Client"] -->|POST /decide| API["FastAPI Gateway & Validation"]
    API -->|400 / 409 / 422| Reject["Immediate Error Response"]
    API -->|Valid Event| Seq["Sequence & Idempotency Buffer"]
    Seq -->|RULES_UPDATE / SESSION_START| Compiler["Parallel Rule Compiler"]
    Compiler -->|Primary| Gemini["Gemini Multi-Model Chain"]
    Compiler -->|Fallback| Local["Deterministic Local Compiler"]
    Gemini --> Policy["Active Session Ruleset"]
    Local --> Policy
    Seq -->|Ordered Event| Engine["7-Step Banking & Fraud Pipeline"]
    Policy --> Engine
    Engine --> State[("Session State: Balances, Holds, Freezes")]
    Engine --> Decision["Decision Response (APPROVE / HOLD / DECLINE / ACK)"]
