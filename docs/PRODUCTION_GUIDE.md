# Production Deployment & Operations Guide

## 1. Choosing a Session Store

`IntentGraphOrchestrator` accepts any `SessionStore` implementation:

| Store | Best For | Persistence | Concurrency | Memory Bound |
| :--- | :--- | :---: | :---: | :---: |
| `InMemorySessionStore(max_sessions=10_000, ttl_seconds=3600)` | Stateless/sticky sidecars, high throughput, unit tests | Ephemeral | Thread-safe (`RLock`) | Bounded LRU + TTL |
| `SQLiteSessionStore("data/sessions.sqlite3", ttl_seconds=86400)` | Single-node / VM / container deployments surviving pod restarts | Crash-safe WAL SQLite | Thread-safe (`RLock`) | Disk-backed + TTL cleanup |
| Custom `SessionStore` (Redis / PostgreSQL) | Multi-replica horizontal Kubernetes deployments | External DB | Distributed | External TTL |

```python
from intentgraph import IntentGraphOrchestrator, OnnxIntentScorer, SQLiteSessionStore

orch = IntentGraphOrchestrator(
    OnnxIntentScorer("artifacts"),
    session_store=SQLiteSessionStore("/var/lib/intentgraph/sessions.db", ttl_seconds=86400),
)
```

---

## 2. Webhook Idempotency (Preventing Duplicate Mutations)

Messaging platforms (WhatsApp Business API, Telegram, Slack, Meta webhooks) deliver at-least-once and retry on transient 5xx/timeouts. Always pass the upstream message ID as `idempotency_key`:

```python
plan = orch.ingest_turn(
    session_id=user_phone,
    text=incoming_text,
    specs=workflow_specs,
    idempotency_key=webhook_message_id,
)
```

If the same `idempotency_key` arrives again for that session:
- Session state is **not** mutated a second time.
- Turn counter does **not** double-increment.
- `control_actions` reports `{"action": "idempotent_replay", "idempotency_key": ...}`.
- Prometheus counter `intentgraph_idempotent_replays_total` increments.

---

## 3. Conditional Branch Pruning (`SKIPPED`)

When a user links two intents conditionally (*"Cek resi #8812 dulu, kalau emang hilang sekalian ajuin refund"*), `retur_refund` is created with `status=BLOCKED` and `condition="kalau emang hilang"`.

When your worker finishes executing `cek_resi`, pass the evaluated boolean outcome via `condition_outcomes`:

```python
# Case A: Package was delivered (NOT lost) -> prune retur_refund cleanly!
plan = orch.mark_completed(
    session_id,
    "cek_resi",
    result_summary="Package delivered at 14:20",
    condition_outcomes={"retur_refund": False},
)
# retur_refund transitions to IntentStatus.SKIPPED and is removed from active execution waves.

# Case B: Package confirmed lost -> retur_refund transitions to READY!
plan = orch.mark_completed(
    session_id,
    "cek_resi",
    result_summary="Courier confirmed package lost in transit",
    condition_outcomes={"retur_refund": True},
)
```

---

## 4. Partial Failure Isolation & Localized Retry

Never abort an entire 10-intent user session because one downstream API timed out:

```python
# Isolate failure on cek_resi; sibling intents in Wave 0/1 remain READY
orch.mark_failed(session_id, "cek_resi", error_message="Courier API 504 timeout")

# Once upstream recovers, re-enter only the failed node into the active DAG
orch.retry_intent(session_id, "cek_resi")
```

---

## 5. Security & Adversarial Input Controls

`DiscourseClauseDecomposer` enforces deterministic bounds before any regex or ONNX call:
- `max_text_chars=8192` — truncates oversized spam payloads in O(1).
- `max_clauses=32` — caps clause fan-out per turn to bound batch latency.
- Invisible Unicode zero-width (`\u200b`–`\u200f`, `\ufeff`), BiDi override (`\u202a`–`\u202e`), and control characters (`\x00`–`\x1f`) are stripped prior to decomposition and embedding.
- Synthetic `verify_identity` gates (`requires_auth=True`) are injected by the scheduler whenever `auth_verified=False`, and `AUTH_GATE` edges have the highest cycle-breaking strength so contradictory user phrasing can never bypass authentication.

---

## 6. Observability & Prometheus Alerting

The HTTP sidecar exposes:
- `GET /health` — liveness, version, active session count, LLM disambiguator status
- `GET /v1/telemetry` — structured JSON routing counters + `llm_avoided_pct`
- `GET /v1/sessions/{session_id}/events` — append-only audit trail of every state transition
- `GET /metrics` — Prometheus text exposition:
  - `intentgraph_turns_total`
  - `intentgraph_clauses_total{bucket="actionable|ambiguous|irrelevant|control"}`
  - `intentgraph_llm_disambiguations_total`
  - `intentgraph_idempotent_replays_total`
  - `intentgraph_branches_skipped_total`
  - `intentgraph_active_sessions`

Recommended production alert thresholds:
- **Ambiguity spike:** `rate(intentgraph_clauses_total{bucket="ambiguous"}[5m]) / rate(intentgraph_clauses_total[5m]) > 0.25` → indicates newly introduced overlapping `IntentSpec` descriptions that need sharper wording.
- **Idempotent replay storm:** High `intentgraph_idempotent_replays_total` → upstream webhook gateway experiencing timeouts or retry loops.
