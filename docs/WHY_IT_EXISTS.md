# Why IntentGraph Exists

## The Real-World Failure Mode Behind Every Chatbot & Workflow Engine

Most intent routers assume a clean world where **one user message equals one intent**:

```text
"Check my order status"  -->  cek_resi
```

Real customer messages on WhatsApp, support desks, banking apps, and travel portals do not look like that. They look like this:

> *"Halo min, macet banget hari ini. Kemarin barang datang cuma 1 padahal pesan 2, kecewa banget! Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. Abis itu cek stok jaket hitam ukuran XL masih ada gak, sama ganti alamat pengiriman akun saya ke Bandung. Oh ya promo member bulan ini apa ya? Terus yang kemarin itu gimana ya?"*

When that single message hits a conventional stack, **four distinct production failures happen immediately**:

| Failure Mode | What Single-Intent Routers Do | What Pure LLM Planners (`3B`–`7B`) Do | What `intentgraph` Does |
| :--- | :--- | :--- | :--- |
| **1. Multi-intent collapse** | Picks only 1 winner (`komplain`) and silently drops the other 5 requests. | Extracts most intents at `1–5 s` latency, but `3B` models drop `~19%` of intents when `K >= 6`. | Decomposes into atomic clauses and scores all `1..32` clauses in one batched ONNX pass (`~0.6–2.3 ms` CPU). |
| **2. Silent guessing on vague text** | Forces *"Terus yang kemarin itu gimana ya?"* into whichever class has the highest dot product. | Often hallucinates an intent or ignores the ambiguity. | Flags deictic underspecification and margin collapse as `AMBIGUOUS` with a targeted `clarification_prompt` and `needs_llm_fallback=True`. |
| **3. Broken execution order & skipped security gates** | No concept of prerequisites or execution waves. | **Violates `60%–68%` of hard dependency, auth-gate, and priority constraints** (forgets `verify_identity`, executes `transfer_dana` before `cek_saldo`, leaves `blokir_kartu` at the end). | Enforces Kahn's Lexicographic Priority DAG deterministically: auto-injects `verify_identity`, enforces `depends_on` & conditional edges, breaks cycles safely, and outputs parallel `Wave 0..K`. |
| **4. Blind execution after false conditions or mid-stream cancels** | Stateless; forgets previous turns and ignores *"eh refund gak jadi"*. | Requires re-sending growing chat history (`3,000+` tokens) every turn. | Stateful WAL-SQLite tracker handles cross-turn slot propagation, mid-stream `CANCELLED`, conditional pruning (`SKIPPED`), webhook `idempotency_key`, and localized `FAILED -> retry`. |

---

## Why Not Just Prompt a Larger LLM for Everything?

Prompting a frontier or 7B+ LLM as an inline synchronous planner for every incoming message creates three structural bottlenecks:

1. **Latency scales linearly with intent count:** Generating structured JSON plans for 8–10 intents takes `4,000–5,700 ms` on a local 7B GPU model (and `1,500–4,000 ms` over cloud APIs with tail spikes), compared to **`0.5–2.5 ms`** for batched ONNX + topological sorting.
2. **Autoregressive planning is not a topological sort:** Next-token prediction does not provide mathematical guarantees over DAG constraints (`verify_identity` before `ganti_pin`, `cek_saldo` before `transfer_dana`, `tier 0` safety before `tier 3` promo). Even with explicit system rules, local 3B–7B LLMs violated **60.7%–67.9%** of constraints in our multi-intent stress suite.
3. **Token burn on trivial & noisy traffic:** In real production support queues, the majority of spans are either clear actionable commands or irrelevant greetings/chitchat. Escalating **only** `AMBIGUOUS` clauses to an LLM cuts LLM spend dramatically while preserving deterministic execution safety.

---

## Design Principles

1. **Deterministic control plane, neural perception:** Use compact ONNX embeddings (`656.5 KB` heads, zero PyTorch at runtime) strictly for fast clause perception and sentiment; use graph theory (Kahn's Algorithm + 3-color cycle breaking + state machines) for execution ordering, auth gating, and lifecycle transitions.
2. **Never silently guess when uncertain:** Separate `ACTIONABLE`, `AMBIGUOUS`, `IRRELEVANT`, and `CONTROL` explicitly so downstream workflows know *why* a clause was executed, held for clarification, or dropped.
3. **Zero lock-in to any LLM vendor:** Run `100%` offline zero-LLM on CPU by default, or attach any OpenAI-compatible endpoint (`Ollama`, `vLLM`, `OpenAI`, `LiteLLM`) strictly as a Stage-2 disambiguator for `AMBIGUOUS` clauses.
4. **Built for real backend operations:** Thread-safe locking (`RLock`), crash-safe WAL SQLite persistence, webhook idempotency keys, Prometheus `/metrics`, and append-only audit trails out of the box.
