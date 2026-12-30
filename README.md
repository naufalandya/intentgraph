# intentgraph

**Sub-2ms Zero-LLM Multi-Intent Decomposer, 4-Way Ambiguity/Noise Triage, Deterministic Dependency DAG Scheduler, and Stateful Dialogue Intent Tracker.**

Real user messages rarely contain a single clean intent. A single WhatsApp or support message often mixes **2 to 10 simultaneous intents**, irrelevant chitchat, vague/underspecified clauses (*"yang kemarin itu gimana ya?"*), conditional logic (*"cek resi dulu, kalau hilang sekalian refund"*), and mid-conversation cancellations (*"eh refund gak jadi"*).

`intentgraph` replaces fragile, slow (`1–5 second`) LLM planning loops with a production-hardened, deterministic **5-pillar CPU pipeline** (`656.5 KB` ONNX heads + `Model2Vec` static multilingual embeddings, zero PyTorch required for inference) featuring thread-safe locking, crash-safe WAL SQLite session persistence, webhook idempotency keys, conditional branch pruning (`SKIPPED`), Prometheus `/metrics`, and an optional confidence-gated LLM disambiguator strictly for `AMBIGUOUS` clauses.

---

## Architecture

```mermaid
flowchart LR
    MSG["Messy Multi-Intent Message\n(1..15+ intents + noise + vague clauses)"] --> DEC["1. Discourse Clause Decomposer\nSplits ID/EN markers + extracts slots\n(ROOT / SEQUENTIAL / CONDITIONAL / CANCEL)"]
    DEC --> ONNX["2. Batched Zero-LLM ONNX Scorer\n1 vectorized CPU pass (~0.6-1.4 ms)\nDual-space cosine + 3-class sentiment"]
    ONNX --> TRI{"3. 4-Way Triage Classifier"}
    TRI -- "IRRELEVANT (OOD/Filler)" --> DROP["dropped_noise\n(audited, never pollutes DAG)"]
    TRI -- "AMBIGUOUS (Vague/Tied)" --> AMB["needs_clarification /\nOptional Stage-2 LLM Disambiguator"]
    TRI -- "CONTROL (Cancel/Prioritize)" --> MUT["Mutate Stateful Tracker\n(CANCELLED / rank=0)"]
    TRI -- "ACTIONABLE" --> TRK["4. Stateful Multi-Turn Tracker\nDedup + Cross-Intent Slot Propagation"]
    MUT --> TRK
    TRK --> DAG["5. Lexicographic Priority DAG Scheduler\nKahn's Algorithm + Auth Auto-Injection\n+ Cycle Breaking + Mutex Detection"]
    DAG --> PLAN["Ordered Execution Plan (1..N)\n+ Parallel Waves (Wave 0..K) + Mermaid"]
```

---

## Verified Benchmarks

### 1. Head-to-Head: 1-to-10 Intent Bilingual DAG Orchestration vs. Local LLMs

Evaluated on [bench_10intent_vs_ollama.py](benchmarks/bench_10intent_vs_ollama.py) (`10` complex scenarios spanning Digital Banking, E-commerce, and Travel with up to **10 simultaneous intents**, irrelevant noise, vague deictic clauses, `depends_on` prerequisites, `requires_auth` gates, and `priority_tier=0..3` ordering rules):

| Engine | Paradigm | Intent Precision | Intent Recall | Intent Micro-F1 | Hard Dependency & Priority Violations | Noise Catch | Ambiguity Catch | Latency `p50` | Latency `p95` | 10-Scenario Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`intentgraph v0.2` (Zero-LLM ONNX + DAG)** | **Zero-LLM ONNX + Kahn DAG** | **`100.0%`** | **`96.55%`** (`56/58`) | **`0.9825`** | **`7.1%`** (`2/28`, **0% on recalled pairs**) | **`5/5` (`100%`)** | **`3/3` (`100%`)** | **`2.26 ms`** | **`3.51 ms`** | **`23.0 ms`** |
| `Ollama llama3.2:3b` (`Q4_K_M`, `2.0 GB`) | Local 3B LLM | `92.16%` | `81.03%` (`47/58`) | `0.8624` | **`67.9%`** (`19/28` violated) | `4/5` (`80%`) | `1/3` (`33%`) | `1,036.05 ms` | `1,661.89 ms` | `11,120.7 ms` |
| `Ollama qwen2.5:7b` (`Q4_K_M`, `4.7 GB`) | Local 7B LLM | `100.0%` | `98.28%` (`57/58`) | `0.9913` | **`60.7%`** (`17/28` violated) | `4/5` (`80%`) | `3/3` (`100%`) | `4,138.54 ms` | `5,688.02 ms` | `40,162.5 ms` |

**Key takeaway:** `intentgraph v0.2` reaches **`0.9825` Micro-F1** (`56/58` recalled vs `57/58` for `qwen2.5:7b`) while cutting hard dependency/auth/priority violations from **`60.7%` down to `7.1%` (`0%` on recalled pairs)** at **`2.26 ms` p50 (`1,831x` faster than `qwen2.5:7b`)**.

### 2. Official Public Multi-Intent SLU Benchmark (`MixSNIPS_clean`, Pure Zero-Shot)

Evaluated directly on all **2,199 real test utterances** from `MixSNIPS_clean/test.txt` (`1,749` multi-intent, 7 classes) with **zero training or fine-tuning on MixSNIPS** ([bench_public_mixsnips.py](benchmarks/bench_public_mixsnips.py)):

| Metric | Result (Pure CPU, Zero-Shot) |
| :--- | :---: |
| Total Test Utterances | `2,199` (`1,749` multi-intent) |
| Precision | **91.36%** |
| Recall | **79.11%** |
| Micro-F1 | **84.80%** |
| Exact-Set Match Accuracy | **62.30%** |
| Latency `p50` / `p95` | **0.645 ms / 0.947 ms** |
| Sustained Throughput | **1,508 utterances/sec** (`1.46 s` total) |

---

## Core Capabilities

1. **Discourse-Aware Atomic Clause Decomposer (`DiscourseClauseDecomposer`)**
   - Splits messy Indonesian, English, and code-switched paragraphs or numbered lists (`1..15+` intents) while protecting decimals (`16.5`) and abbreviations (`Rp. 50.000`, `No. 4491`).
   - Preserves explicit discourse relations (`ROOT`, `PARALLEL`, `SEQUENTIAL`, `CONDITIONAL` with extracted condition text, `CONTROL_CANCEL`, `CONTROL_PRIORITIZE`) and deterministic operational slots (`order_id`, `email`, `phone`, `size`, `party_size`, `amount`, `date_ref`, `city`).
2. **4-Way Triage Classifier (`FourWayTriageEngine`)**
   - **`ACTIONABLE`**: High-confidence match; automatically tracks missing `required_slots` (`WAITING_SLOTS`).
   - **`AMBIGUOUS`**: Catches vague deictics (*"yang kemarin itu gimana ya?"*, *"that thing earlier"*) and competing-intent margin collapse (`margin < 0.055`), generating targeted clarification prompts instead of guessing.
   - **`IRRELEVANT`**: Rejects out-of-domain noise and greetings with full audit reasons.
   - **`CONTROL`**: Detects mid-stream cancellations (*"eh gak jadi refund"*) and reprioritizations (*"yang paling penting blokir kartu dulu"*).
3. **Deterministic Lexicographic Priority DAG & Wave Scheduler (`PriorityDAGScheduler`)**
   - **Auto-injects `verify_identity`** (`AUTH_GATE`) before any `requires_auth=True` intent when `auth_verified=False`.
   - Enforces `depends_on` prerequisites, conditional discourse edges, `mutex_with` conflict detection, and safe cycle breaking (weakest discourse edge broken first; auth/safety edges preserved).
   - Orders ready intents via Kahn's Algorithm + Min-Heap: **Safety/Auth Tier (`0`) → Urgent/Negative Sentiment (`1`) → Read Before Mutate → Critical-Path Depth → Explicit User Rank → Mention Order**.
   - Outputs both `ordered_plan` (`1..N`) and parallel `execution_waves` (`Wave 0..K`) plus Mermaid DAG export (`plan.to_mermaid()`).
4. **Production-Hardened Multi-Turn Stateful Tracker (`IntentGraphOrchestrator`)**
   - Full lifecycle state machine (`PENDING`, `READY`, `WAITING_SLOTS`, `BLOCKED`, `IN_PROGRESS`, `COMPLETED`, `SKIPPED`, `CANCELLED`, `FAILED`) with deterministic `rank_reason` explainability and append-only `SessionEvent` audit log.
   - **Conditional Branch Pruning:** Passing `condition_outcomes={"retur_refund": False}` on `mark_completed("cek_resi")` prunes negated conditional branches cleanly to `SKIPPED`.
   - **Crash-Safe Persistence & Concurrency:** Reentrant locking (`RLock`), bounded LRU+TTL `InMemorySessionStore`, zero-dependency WAL `SQLiteSessionStore`, webhook `idempotency_key` deduplication, localized `retry_intent`, and DoS/Unicode zero-width sanitization (`max_text_chars`, `max_clauses`).
5. **Observability & Optional Confidence-Gated LLM Disambiguator**
   - Native Prometheus `/metrics`, `/v1/telemetry`, `/v1/sessions/{id}/events`, and `OpenAICompatibleDisambiguator` invoked strictly on `AMBIGUOUS` clauses (`0` LLM calls on clear actionable or irrelevant clauses).

---

## Installation

```bash
pip install -e ".[server,dev]"
```

No PyTorch installation is required at runtime — inference runs strictly on `onnxruntime` CPU + `model2vec`.

---

## Quickstart

### 1. Single-Turn Messy Multi-Intent Planning (`~1.4 ms` CPU)

```python
from intentgraph import IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer

orch = IntentGraphOrchestrator(OnnxIntentScorer("artifacts"))
specs = [
    IntentSpec("komplain", "Komplain Pesanan", "Keluhan barang kurang, rusak, atau mengecewakan", priority_tier=1),
    IntentSpec("cek_resi", "Cek Resi", "Lacak posisi paket kurir", priority_tier=2, required_slots=("order_id",)),
    IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian dana refund", priority_tier=2, depends_on=("cek_resi",), is_mutating=True, required_slots=("order_id",)),
    IntentSpec("ganti_alamat", "Ganti Alamat", "Ubah alamat pengiriman akun", priority_tier=2, requires_auth=True, is_mutating=True),
    IntentSpec("cek_promo", "Promo & Voucher", "Tanya promo diskon bulan ini", priority_tier=3),
]

msg = (
    "Halo min, macet banget hari ini. "
    "Barang datang cuma 1 padahal pesan 2, kecewa banget! "
    "Cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. "
    "Sama ganti alamat pengiriman ke Bandung. "
    "Oh ya promo bulan ini apa ya? Terus yang kemarin itu gimana?"
)

plan = orch.plan(msg, specs, auth_verified=False)
print([f"#{n.execution_rank} [W{n.wave_index}] {n.intent_key} ({n.status.value})" for n in plan.ordered_plan])
print("Dropped noise:", [s.span.text for s in plan.irrelevant_spans])
print("Ambiguous:", [(s.span.text, s.clarification_prompt) for s in plan.ambiguous_spans])
print(plan.to_mermaid())
```

### 2. Multi-Turn Stateful Tracking

```python
# Turn 1: Missing order_id -> cek_resi WAITING_SLOTS, ganti_alamat BLOCKED by verify_identity
p1 = orch.ingest_turn("sess-42", "Cek resi paket saya, kalau hilang ajuin refund, sama ganti alamat ke Bandung.", specs)

# Turn 2: User supplies order_id AND cancels refund mid-stream
p2 = orch.ingest_turn("sess-42", "Nomor ordernya #9941. Eh gak jadi refund ya.", specs)

# Turn 3: Complete identity verification -> ganti_alamat immediately unblocks to READY
p3 = orch.mark_completed("sess-42", "verify_identity", result_summary="OTP verified")

# Turn 4: Partial failure isolation -> cek_resi FAILED, ganti_alamat stays READY
p4 = orch.mark_failed("sess-42", "cek_resi", error_message="Courier API 504 timeout")
```

### 3. HTTP Microservice & CLI

```bash
# Start FastAPI server (/v1/plan, /v1/sessions/{id}/turn, /complete, /fail, /retry, /events, /metrics, /v1/telemetry, /health)
intentgraph serve --artifact-dir artifacts --host 127.0.0.1 --port 8091

# CLI planning with Mermaid DAG output
intentgraph plan "Cek saldo dulu lalu transfer dana ke BCA" --specs specs.json --mermaid
```

---

## Testing & Reproducing Benchmarks

```bash
# Full test suite (86 unit, 50 randomized 10-intent DAG property, SQLite persistence, concurrency, adversarial, API & CLI tests)
pytest -v

# Reproduce MixSNIPS_clean (2,199 utterances) zero-shot benchmark
python data/fetch_public_multi_intent.py
python benchmarks/bench_public_mixsnips.py

# Reproduce 1-to-10 intent bilingual DAG stress suite vs local Ollama (llama3.2:3b, qwen2.5:7b)
python benchmarks/bench_10intent_vs_ollama.py
```

Detailed architectural design and R&D analysis: [docs/ARCHITECTURE_AND_RD.md](docs/ARCHITECTURE_AND_RD.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
