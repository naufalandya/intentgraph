# intentgraph

**Deterministic sub-3ms Zero-LLM Multi-Intent Decomposer, 4-Way Ambiguity/Noise Triage, Lexicographic Priority DAG & Wave Scheduler, and Durable Stateful Dialogue Intent Tracker.**

[![CI](https://github.com/naufalandya/intentgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/naufalandya/intentgraph/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

---

## Why It Exists

Single-intent classifiers break the moment a real customer writes a multi-goal message:

> *"Halo min, macet banget hari ini. Kemarin barang datang cuma 1 padahal pesan 2, kecewa banget! Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. Abis itu cek stok jaket hitam ukuran XL, sama ganti alamat pengiriman ke Bandung. Oh ya promo bulan ini apa? Terus yang kemarin itu gimana ya?"*

- **Single-intent routers** pick one class (`komplain`) and silently drop 5 other customer requests.
- **Prompting an LLM (`3B`–`7B`) to decompose & plan** takes **`1–5 seconds` per turn** and—as measured in our benchmarks—**violates `60.7%–88.9%` of hard dependency, auth-gate, and priority ordering constraints** (forgetting `verify_identity`, executing `transfer_dana` before `cek_saldo`, or burying a Tier-0 stolen-card block at rank #10).

`intentgraph` separates **fast neural perception** (`656.5 KB` ONNX heads + `Model2Vec`, pure CPU, zero PyTorch at runtime) from a **deterministic graph-theoretic control plane** (Kahn's Lexicographic Topological Sort, 3-color cycle breaking, auth auto-injection, conditional branch pruning, and crash-safe WAL SQLite state tracking).

Read the full rationale: **[Why IntentGraph Exists](docs/WHY_IT_EXISTS.md)**.

---

## Architecture

```mermaid
flowchart LR
    MSG["Messy Multi-Intent Message\n(1..32 clauses + noise + vague text)"] --> DEC["1. Discourse Clause Decomposer\nBilingual ID/EN splitter + slot extractor\n+ DoS bounds & Unicode sanitization"]
    DEC --> ONNX["2. Batched Zero-LLM ONNX Scorer\n1 vectorized CPU pass (~0.6-2.8 ms)\nDual-space cosine + 3-class sentiment"]
    ONNX --> TRI{"3. 4-Way Triage Classifier"}
    TRI -- "IRRELEVANT (OOD/Filler)" --> DROP["irrelevant_spans\n(audited, excluded from DAG)"]
    TRI -- "AMBIGUOUS (Vague/Tied)" --> AMB["ambiguous_spans /\nOptional Stage-2 LLM Disambiguator"]
    TRI -- "CONTROL (Cancel/Prioritize)" --> MUT["Mutate Stateful Tracker\n(CANCELLED / rank=0)"]
    TRI -- "ACTIONABLE" --> TRK["4. Stateful Multi-Turn Tracker\nRLock + WAL SQLite/LRU + Idempotency\n+ Cross-Intent Slot Propagation"]
    MUT --> TRK
    TRK --> DAG["5. Lexicographic Priority DAG Scheduler\nKahn's Algorithm + Auth Auto-Injection\n+ Safety Preemption + Cycle Breaking"]
    DAG --> PLAN["Ordered Plan (1..N) + rank_reason\n+ Parallel Waves (W0..WK) + Mermaid"]
```

---

## Benchmarks & Scaling Degradation ($K = 1 \dots 10$ Intents)

### 1. Scaling Curve: How Accuracy & Latency Behave from $K = 1$ to $K = 10$ Simultaneous Intents

Measured across 100 bilingual enterprise trials (Banking, E-commerce, Travel) and 30 matched head-to-head trials against local Ollama LLMs ([full study & charts](docs/SCALING_BENCHMARK.md)):

| $K$ Intents | `intentgraph` F1 | `intentgraph` DAG Violations | `intentgraph` `p50` | `llama3.2:3b` F1 | `llama3.2:3b` Violations | `llama3.2:3b` `p50` | `qwen2.5:7b` F1 | `qwen2.5:7b` Violations | `qwen2.5:7b` `p50` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **1.000** | **0.0%** | **1.41 ms** | `0.750` | `100.0%` | `370 ms` | `1.000` | `100.0%` | `802 ms` |
| **2** | **1.000** | **0.0%** | **1.76 ms** | `1.000` | `100.0%` | `327 ms` | `1.000` | `100.0%` | `1,085 ms` |
| **3** | **1.000** | **0.0%** | **1.40 ms** | `0.889` | `100.0%` | `406 ms` | `0.889` | `100.0%` | `1,201 ms` |
| **5** | **1.000** | **0.0%** | **2.02 ms** | `0.966` | `80.0%` | `557 ms` | `1.000` | `80.0%` | `2,152 ms` |
| **7** | **1.000** | **0.0%** | **2.52 ms** | `0.884` | `81.8%` | `758 ms` | `1.000` | `81.8%` | `2,674 ms` |
| **8** | **1.000** | **0.0%** | **2.66 ms** | `0.750` | `88.9%` | `1,176 ms` | `0.979` | `88.9%` | `2,907 ms` |
| **10** | **1.000** | **0.0%** | **2.81 ms** | `1.000` | `70.6%` | `1,094 ms` | `0.983` | `82.4%` | `3,513 ms` |

*(Full 10-row $K = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10$ table and latency chart in [docs/SCALING_BENCHMARK.md](docs/SCALING_BENCHMARK.md).)*

### 2. Unpunctuated Noisy Multi-Intent Degradation (`MixSNIPS_clean`, 2,199 Real Utterances, Pure Zero-Shot)

Evaluated directly on all **2,199 real test utterances** from `MixSNIPS_clean/test.txt` (zero fine-tuning on MixSNIPS):

| Intent Count | Utterances | Precision | Recall | Micro-F1 | Exact-Set Match | `p50` CPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$K = 1$** | `450` | `88.68%` | `85.33%` | **86.98%** | `85.33%` | `0.395 ms` |
| **$K = 2$** | `1,249` | `91.08%` | `81.79%` | **86.18%** | `65.09%` | `0.670 ms` |
| **$K = 3$** | `500` | `92.86%` | `72.80%` | **81.61%** | `34.60%` | `0.814 ms` |
| **Overall (`1–3`)** | **`2,199`** | **`91.36%`** | **`79.11%`** | **`84.80%`** | **`62.30%`** | **`0.667 ms`** (`1,437 req/s`) |

### 3. Messy Mixed-Noise + Ambiguity + Hard-DAG Stress Suite (1–10 Intents)

Evaluated on [bench_10intent_vs_ollama.py](benchmarks/bench_10intent_vs_ollama.py) (`10` adversarial multi-domain scenarios mixing up to 10 intents, OOD noise, vague deictics, cross-lingual EN/ID, and hard auth/dependency rules):

| Engine | Precision | Recall | Micro-F1 | Hard Constraint Violations | Noise Catch | Ambiguity Catch | `p50` Latency | `p95` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`intentgraph v0.2` (Zero-LLM ONNX + DAG)** | **`100.0%`** | **`96.55%`** (`56/58`) | **`0.9825`** | **`7.1%`** (`2/28`, **0% on recalled pairs**) | **`5/5` (`100%`)** | **`3/3` (`100%`)** | **`2.26 ms`** | **`3.51 ms`** |
| `Ollama llama3.2:3b` (`Q4_K_M`, `2.0 GB`) | `92.16%` | `81.03%` (`47/58`) | `0.8624` | `67.9%` (`19/28`) | `4/5` (`80%`) | `1/3` (`33%`) | `1,036.05 ms` | `1,661.89 ms` |
| `Ollama qwen2.5:7b` (`Q4_K_M`, `4.7 GB`) | `100.0%` | `98.28%` (`57/58`) | `0.9913` | `60.7%` (`17/28`) | `4/5` (`80%`) | `3/3` (`100%`) | `4,138.54 ms` | `5,688.02 ms` |

---

## Core Capabilities

- **Discourse-Aware Atomic Clause Decomposition:** Splits bilingual Indonesian/English paragraphs and numbered lists (`1..32` clauses) while preserving decimals (`16.5`), abbreviations (`Rp. 50.000`, `No. 4491`), interrogative `"check if"`, adverbial `"naik terus"`, discourse relations (`ROOT`, `PARALLEL`, `SEQUENTIAL`, `CONDITIONAL` with extracted `condition_text`, `CONTROL_CANCEL`, `CONTROL_PRIORITIZE`), and operational slots (`order_id`, `email`, `phone`, `size`, `party_size`, `amount`, `date_ref`, `city`).
- **4-Way Triage:** Cleanly separates `ACTIONABLE` (with missing `required_slots` detection), `AMBIGUOUS` (deictic underspecification & competing-intent margin collapse with clarification prompts), `IRRELEVANT` (OOD noise & greetings), and `CONTROL` (mid-stream cancel/reprioritize).
- **Lexicographic Priority DAG & Parallel Wave Scheduler:** Auto-injects `verify_identity` (`AUTH_GATE`) before `requires_auth=True` intents, enforces `depends_on` & conditional edges, enforces Safety Preemption (soft `"lalu"` never delays Tier-0 emergencies behind Tier-3 promos), detects `mutex_with` conflicts, breaks cycles safely, emits `rank_reason` explainability, and exports Mermaid diagrams (`plan.to_mermaid()`).
- **Production-Hardened Stateful Tracker:** Thread-safe `RLock`, bounded LRU+TTL `InMemorySessionStore`, crash-safe WAL `SQLiteSessionStore`, webhook `idempotency_key` deduplication, conditional branch pruning (`IntentStatus.SKIPPED`), localized failure isolation & `retry_intent`, append-only `SessionEvent` audit log, and Prometheus `/metrics`.
- **Open Intent Discovery (`OpenIntentDiscoverer`):** Pure-NumPy spherical cosine-graph clustering over accumulated OOD logs (`orch.ood_buffer` / `POST /v1/discover`) to surface emerging unlabeled intents with TF-IDF keywords and ready-to-register `IntentSpec` suggestions.
- **Pluggable Slot Extraction (`SlotExtractor`):** Built-in extensible `RegexSlotExtractor` plus `CompositeSlotExtractor` port for plugging in GLiNER ONNX, spaCy, or custom domain NER.
- **Sub-50ms Zero-Config Auto-Calibration (`TriageCalibrator.fit()`):** Optimizes `min_cosine_floor` and `ambiguity_margin` in one batched ONNX pass (`POST /v1/calibrate`) from a handful of labeled examples—zero neural retraining required.
- **Optional Stage-2 LLM Disambiguator:** Plug in `OpenAICompatibleDisambiguator` (`Ollama`, `vLLM`, `OpenAI`, `LiteLLM`) invoked strictly on `AMBIGUOUS` spans.

---

## Installation

```bash
pip install -e ".[server,dev]"
```

Zero PyTorch required at runtime — inference runs strictly on `onnxruntime` CPU + `model2vec`.

---

## Quickstart

### 1. Single-Turn Multi-Intent DAG Planning (`~2 ms` CPU)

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
for node in plan.ordered_plan:
    print(f"#{node.execution_rank} [W{node.wave_index}] {node.intent_key:16s} ({node.status.value}) | {node.rank_reason}")
print("Dropped noise:", [s.span.text for s in plan.irrelevant_spans])
print("Ambiguous:", [(s.span.text, s.clarification_prompt) for s in plan.ambiguous_spans])
print(plan.to_mermaid())
```

#### Actual Output (`2.392 ms` CPU, Zero-LLM)

```json
{
  "ordered_plan": [
    { "execution_rank": 1, "wave_index": 0, "intent_key": "verify_identity", "status": "ready",   "rank_reason": "tier=0; wave=0; auto_auth_gate; critical_path_depth=1" },
    { "execution_rank": 2, "wave_index": 0, "intent_key": "komplain",        "status": "ready",   "rank_reason": "tier=1; wave=0; urgent_negative_sentiment" },
    { "execution_rank": 3, "wave_index": 0, "intent_key": "cek_resi",        "status": "ready",   "rank_reason": "tier=2; wave=0; urgent_negative_sentiment; critical_path_depth=2", "slots": { "order_id": "8812", "city": "Bandung" } },
    { "execution_rank": 4, "wave_index": 1, "intent_key": "retur_refund",    "status": "blocked", "rank_reason": "tier=2; wave=1; urgent_negative_sentiment; critical_path_depth=1; blocked_by=[cek_resi](if:kalau emang hilang)" },
    { "execution_rank": 5, "wave_index": 2, "intent_key": "stok_ukuran",     "status": "blocked", "rank_reason": "tier=2; wave=2; blocked_by=[retur_refund]" },
    { "execution_rank": 6, "wave_index": 1, "intent_key": "ganti_alamat",    "status": "blocked", "rank_reason": "tier=2; wave=1; blocked_by=[verify_identity]" },
    { "execution_rank": 7, "wave_index": 0, "intent_key": "cek_promo",       "status": "ready",   "rank_reason": "tier=3; wave=0" }
  ],
  "execution_waves": [
    { "wave_index": 0, "intent_keys": ["verify_identity", "komplain", "cek_resi", "cek_promo"], "parallelizable": true },
    { "wave_index": 1, "intent_keys": ["retur_refund", "ganti_alamat"], "parallelizable": true },
    { "wave_index": 2, "intent_keys": ["stok_ukuran"], "parallelizable": false }
  ],
  "ambiguous_spans": [
    { "text": "yang kemarin itu gimana ya", "reason": "deictic_underspecified_intent", "needs_llm_fallback": true, "clarification_prompt": "Maksud dari 'yang kemarin itu gimana ya' mengacu pada permintaan yang mana?" }
  ],
  "irrelevant_spans": [
    { "text": "Halo min, gila macet banget Jakarta hari ini", "reason": "out_of_domain(cos=0.120<0.212)", "needs_llm_fallback": false }
  ],
  "latency_ms": 2.392
}
```

Full JSON payloads, rendered Mermaid DAG, 4-turn stateful lifecycle walkthrough, and HTTP `curl` examples: **[docs/EXAMPLES.md](docs/EXAMPLES.md)**.

### 2. Durable Multi-Turn Tracking with Idempotency & Conditional Branch Pruning

```python
from intentgraph import IntentGraphOrchestrator, OnnxIntentScorer, SQLiteSessionStore

orch = IntentGraphOrchestrator(
    OnnxIntentScorer("artifacts"),
    session_store=SQLiteSessionStore("sessions.db"),
)

# Turn 1 (idempotent webhook delivery)
p1 = orch.ingest_turn(
    "sess-42",
    "Cek resi #8812 dulu, kalau emang hilang sekalian ajuin refund, sama ganti alamat ke Bandung.",
    specs,
    idempotency_key="wa-msg-001",
)

# Courier confirms package was ALREADY delivered -> prune conditional refund branch to SKIPPED!
p2 = orch.mark_completed(
    "sess-42",
    "cek_resi",
    result_summary="Delivered",
    condition_outcomes={"retur_refund": False},
)

# Complete OTP verification -> ganti_alamat immediately unblocks to READY
p3 = orch.mark_completed("sess-42", "verify_identity", result_summary="OTP verified")
```

### 3. Open Intent Discovery, Custom Slots & Zero-Config Auto-Calibration (`v0.3.0`)

```python
from intentgraph import CalibrationSample, CompositeSlotExtractor, RegexSlotExtractor

# Plug custom regex or external NER (GLiNER / spaCy) into the decomposer & tracker
slots = CompositeSlotExtractor([RegexSlotExtractor(extra_patterns={"bpjs_id": r"\bBPJS-(\d{10,13})\b"})])

# Auto-calibrate OOD & ambiguity thresholds in <50ms from labeled examples (zero retraining)
cal_report = orch.calibrate(specs, [
    CalibrationSample("Tolong cek resi #8812", "cek_resi"),
    CalibrationSample("Resep soto betawi", None),
], apply=True)

# Discover emerging unlabeled intents from accumulated OOD logs
disc_report = orch.discover_emerging_intents(similarity_threshold=0.45, min_cluster_size=3)
new_specs = disc_report.suggested_specs()  # ready-to-register IntentSpecs!
```

### 4. HTTP Microservice & CLI

```bash
# FastAPI sidecar: /v1/plan, /v1/sessions/{id}/turn, /complete, /fail, /retry, /events, /v1/discover, /v1/calibrate, /metrics, /health
intentgraph serve --artifact-dir artifacts --host 127.0.0.1 --port 8091

# CLI planning with Mermaid DAG output
intentgraph plan "Cek saldo dulu lalu transfer dana ke BCA" --specs specs.json --mermaid
```

---

## Documentation

- **[Why IntentGraph Exists](docs/WHY_IT_EXISTS.md)** — Production failure modes of single-intent routers and autoregressive LLM planners.
- **[Live Input & Output Examples](docs/EXAMPLES.md)** — Real JSON payloads, Mermaid DAG output, 4-turn stateful slot propagation & conditional `SKIPPED` pruning walkthrough, and HTTP `curl` examples.
- **[Scaling Degradation Study ($K = 1 \dots 10$)](docs/SCALING_BENCHMARK.md)** — Exact per-$K$ accuracy, DAG violation, and latency curves (`intentgraph` vs `llama3.2:3b` vs `qwen2.5:7b` + `MixSNIPS_clean` per-$K$ breakdown).
- **[Architecture & R&D Analysis](docs/ARCHITECTURE_AND_RD.md)** — Five-pillar internals, Kahn's priority tuple, cycle breaking, and honest trade-offs.
- **[Competitive Analysis](docs/COMPETITIVE_ANALYSIS.md)** — Objective comparison against `aurelio-labs/semantic-router`, `RasaHQ/rasa`, `thuiar/TEXTOIR`, `open-intent-classifier`, and bipartite graph methods.
- **[Production Deployment & Operations Guide](docs/PRODUCTION_GUIDE.md)** — WAL SQLite vs LRU/TTL stores, webhook idempotency, conditional pruning, adversarial bounds, and Prometheus alerting.

---

## Testing & Reproducing Benchmarks

```bash
# Full verification suite (92 unit, 50 randomized 10-intent DAG property, SQLite persistence, concurrency, discovery, calibration, adversarial & API tests)
pytest -v

# Reproduce official MixSNIPS_clean (2,199 utterances, K=1..3 breakdown)
python data/fetch_public_multi_intent.py
python benchmarks/bench_public_mixsnips.py

# Reproduce K=1..10 scaling degradation curve vs local Ollama (llama3.2:3b, qwen2.5:7b)
python benchmarks/bench_scaling_k1_to_10.py

# Reproduce messy 1-to-10 intent noise + ambiguity + DAG stress suite
python benchmarks/bench_10intent_vs_ollama.py
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
