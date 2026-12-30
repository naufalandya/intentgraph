# Live Input & Output Examples

All JSON payloads, `rank_reason` strings, latency measurements, and Mermaid DAG diagrams below are **exact, unmodified outputs** captured from `intentgraph v0.2.0` running on CPU (`benchmarks/gen_live_examples.py`).

---

## Example 1: Single-Turn Messy Multi-Intent Message (6 Intents + Noise + Ambiguous Clause + Conditional + Auth Gate)

### Input Message

```text
Halo min, gila macet banget Jakarta hari ini.
Kemarin barang pesanan saya datang cuma 1 padahal pesan 2, kecewa banget!
Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund.
Abis itu cek stok jaket hitam ukuran XL masih ada gak,
sama ganti alamat pengiriman akun saya ke Bandung.
Oh ya promo member bulan ini apa ya?
Terus yang kemarin itu gimana ya?
```

### Real Output JSON (`2.392 ms` CPU, Zero-LLM)

```json
{
  "session_id": null,
  "turn": 1,
  "ordered_plan": [
    {
      "intent_key": "verify_identity",
      "label": "Verify Identity / Auth Gate",
      "status": "ready",
      "execution_rank": 1,
      "wave_index": 0,
      "confidence": 1.0,
      "synthetic": true,
      "blocked_by": [],
      "rank_reason": "tier=0; wave=0; auto_auth_gate; critical_path_depth=1"
    },
    {
      "intent_key": "komplain",
      "label": "Komplain Pesanan",
      "status": "ready",
      "execution_rank": 2,
      "wave_index": 0,
      "confidence": 0.971,
      "sentiment": "negative",
      "source_spans": ["Kemarin barang pesanan saya datang cuma 1 padahal pesan 2, kecewa banget"],
      "slots": { "order_id": "8812", "size": "XL", "date_ref": "hari ini", "city": "Bandung" },
      "blocked_by": [],
      "rank_reason": "tier=1; wave=0; urgent_negative_sentiment"
    },
    {
      "intent_key": "cek_resi",
      "label": "Cek Resi",
      "status": "ready",
      "execution_rank": 3,
      "wave_index": 0,
      "confidence": 0.8018,
      "source_spans": ["Tolong cek resi JNE #8812 dulu"],
      "slots": { "order_id": "8812", "size": "XL", "date_ref": "hari ini", "city": "Bandung" },
      "missing_slots": [],
      "blocked_by": [],
      "rank_reason": "tier=2; wave=0; urgent_negative_sentiment; critical_path_depth=2"
    },
    {
      "intent_key": "retur_refund",
      "label": "Retur & Refund",
      "status": "blocked",
      "execution_rank": 4,
      "wave_index": 1,
      "confidence": 0.9991,
      "source_spans": ["ajuin refund"],
      "blocked_by": ["cek_resi"],
      "condition": "kalau emang hilang",
      "rank_reason": "tier=2; wave=1; urgent_negative_sentiment; critical_path_depth=1; blocked_by=[cek_resi](if:kalau emang hilang)"
    },
    {
      "intent_key": "stok_ukuran",
      "label": "Stok & Ukuran",
      "status": "blocked",
      "execution_rank": 5,
      "wave_index": 2,
      "confidence": 0.9943,
      "source_spans": ["cek stok jaket hitam ukuran XL masih ada gak"],
      "blocked_by": ["retur_refund"],
      "rank_reason": "tier=2; wave=2; blocked_by=[retur_refund]"
    },
    {
      "intent_key": "ganti_alamat",
      "label": "Ganti Alamat",
      "status": "blocked",
      "execution_rank": 6,
      "wave_index": 1,
      "confidence": 0.9923,
      "source_spans": ["ganti alamat pengiriman akun saya ke Bandung"],
      "blocked_by": ["verify_identity"],
      "rank_reason": "tier=2; wave=1; blocked_by=[verify_identity]"
    },
    {
      "intent_key": "cek_promo",
      "label": "Promo & Voucher",
      "status": "ready",
      "execution_rank": 7,
      "wave_index": 0,
      "confidence": 0.9978,
      "source_spans": ["promo member bulan ini apa ya"],
      "blocked_by": [],
      "rank_reason": "tier=3; wave=0"
    }
  ],
  "execution_waves": [
    { "wave_index": 0, "intent_keys": ["verify_identity", "komplain", "cek_resi", "cek_promo"], "parallelizable": true },
    { "wave_index": 1, "intent_keys": ["retur_refund", "ganti_alamat"], "parallelizable": true },
    { "wave_index": 2, "intent_keys": ["stok_ukuran"], "parallelizable": false }
  ],
  "edges": [
    { "source": "cek_resi", "target": "retur_refund", "edge_type": "schema_prereq", "condition": "kalau emang hilang" },
    { "source": "retur_refund", "target": "stok_ukuran", "edge_type": "discourse_sequential", "condition": null },
    { "source": "verify_identity", "target": "ganti_alamat", "edge_type": "auth_gate", "condition": null }
  ],
  "ambiguous_spans": [
    {
      "span_id": 7,
      "text": "yang kemarin itu gimana ya",
      "bucket": "ambiguous",
      "reason": "deictic_underspecified_intent",
      "candidate_intents": ["komplain", "cek_resi"],
      "needs_llm_fallback": true,
      "clarification_prompt": "Maksud dari 'yang kemarin itu gimana ya' mengacu pada permintaan yang mana?"
    }
  ],
  "irrelevant_spans": [
    {
      "span_id": 0,
      "text": "Halo min, gila macet banget Jakarta hari ini",
      "bucket": "irrelevant",
      "best_cosine": 0.1202,
      "reason": "out_of_domain(cos=0.120<0.212)",
      "needs_llm_fallback": false
    }
  ],
  "mutex_conflicts": [],
  "cycles_broken": [],
  "needs_llm_fallback": true,
  "latency_ms": 2.392
}
```

### Auto-Generated Mermaid Execution DAG (`plan.to_mermaid()`)

```mermaid
flowchart TD
    verify_identity["#1 [W0] verify_identity (ready)"]
    komplain["#2 [W0] komplain (ready)"]
    cek_resi["#3 [W0] cek_resi (ready)"]
    retur_refund["#4 [W1] retur_refund (blocked)"]
    stok_ukuran["#5 [W2] stok_ukuran (blocked)"]
    ganti_alamat["#6 [W1] ganti_alamat (blocked)"]
    cek_promo["#7 [W0] cek_promo (ready)"]
    cek_resi -->|"schema_prereq: kalau emang hilang"| retur_refund
    retur_refund -->|"discourse_sequential"| stok_ukuran
    verify_identity -->|"auth_gate"| ganti_alamat
```

---

## Example 2: 4-Step Multi-Turn Lifecycle (Missing Slot → Slot Propagation → Conditional `SKIPPED` Pruning → Auth Unblock)

### Turn 1 Input (`0.901 ms` CPU)
> *"Tolong cek resi paket saya, kalau hilang ajuin refund, sama ganti alamat pengiriman ke Bandung."*

**Resulting State:**
- `#1 [W0] verify_identity` → **`ready`** (auto-injected because `ganti_alamat.requires_auth=True`)
- `#2 [W0] cek_resi` → **`waiting_slots`** (`missing_slots: ["order_id"]`)
- `#3 [W1] retur_refund` → **`blocked`** (`blocked_by: ["cek_resi"]`, `missing_slots: ["order_id"]`)
- `#4 [W1] ganti_alamat` → **`blocked`** (`blocked_by: ["verify_identity"]`, `slots: {"city": "Bandung"}`)

### Turn 2 Input (`0.796 ms` CPU)
> *"Nomor ordernya #9941. Eh stok jaket ukuran XL masih ada gak?"*

**What happened automatically:**
- Slot `order_id: "9941"` propagated across the entire session → `cek_resi` automatically transitioned `waiting_slots` → **`ready`**, and `retur_refund.missing_slots` cleared to `[]`.
- New intent `stok_ukuran` (`size: "XL"`) joined Wave 0 in parallel.

### Step 3: `mark_completed("demo-42", "cek_resi", condition_outcomes={"retur_refund": False})` (`0.237 ms` CPU)
Courier API reports the package was **already delivered** (condition *"hilang"* is `False`):

```json
{
  "ordered_plan": [
    { "intent_key": "verify_identity", "status": "ready", "execution_rank": 1, "wave_index": 0 },
    { "intent_key": "stok_ukuran", "status": "ready", "execution_rank": 2, "wave_index": 0 },
    { "intent_key": "ganti_alamat", "status": "blocked", "execution_rank": 3, "wave_index": 1, "blocked_by": ["verify_identity"] }
  ],
  "control_actions": [
    { "action": "completed", "intent_key": "cek_resi" },
    { "action": "skipped_condition_false", "intent_key": "retur_refund", "source": "cek_resi" }
  ],
  "latency_ms": 0.237
}
```

`retur_refund` is pruned cleanly to `IntentStatus.SKIPPED` — zero accidental refunds fired!

### Step 4: `mark_completed("demo-42", "verify_identity", result_summary="OTP verified")` (`0.195 ms` CPU)

```json
{
  "ordered_plan": [
    { "intent_key": "stok_ukuran", "status": "ready", "execution_rank": 1, "wave_index": 0 },
    { "intent_key": "ganti_alamat", "status": "ready", "execution_rank": 2, "wave_index": 0, "slots": { "city": "Bandung", "order_id": "9941", "size": "XL" } }
  ],
  "execution_waves": [
    { "wave_index": 0, "intent_keys": ["stok_ukuran", "ganti_alamat"], "parallelizable": true }
  ],
  "edges": [],
  "control_actions": [
    { "action": "completed", "intent_key": "verify_identity" }
  ],
  "latency_ms": 0.195
}
```

---

## Example 3: HTTP Sidecar Request & Response (`curl`)

```bash
curl -s http://127.0.0.1:8091/v1/plan \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Cek saldo dulu lalu transfer dana ke BCA, sama promo bulan ini apa?",
    "include_mermaid": true,
    "specs": [
      {"key": "cek_saldo", "label": "Cek Saldo", "description": "Cek sisa saldo tabungan", "priority_tier": 2},
      {"key": "transfer_dana", "label": "Transfer Dana", "description": "Transfer uang ke bank lain", "priority_tier": 2, "depends_on": ["cek_saldo"], "requires_auth": true, "is_mutating": true},
      {"key": "cek_promo", "label": "Promo", "description": "Tanya promo bulan ini", "priority_tier": 3}
    ]
  }'
```

Returns `ordered_plan` (`verify_identity` → `cek_saldo` → `transfer_dana` → `cek_promo`), `execution_waves`, `edges`, `ambiguous_spans`, `irrelevant_spans`, `latency_ms`, and `mermaid` in a single `< 2 ms` JSON response.
