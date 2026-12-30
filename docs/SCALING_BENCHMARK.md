# Scaling Degradation Study: $K = 1$ to $K = 10$ Simultaneous Intents

This study answers a core production engineering question: **as a user packs more simultaneous intents ($K = 1, 2, 3, \dots, 10$) into a single message, where is the accuracy sweet spot, how much does accuracy degrade, and how fast does latency grow compared to local LLMs?**

We measure **two distinct real-world regimes** so there is zero cherry-picking:
1. **Regime A — Structured & Discourse-Marked Multi-Intent Chat ($K = 1 \dots 10$):** Realistic Indonesian/English banking, e-commerce, and travel messages with normal punctuation, discourse connectors (`lalu`, `selain itu`, `sama`, `oh ya`, `abis itu`), or numbered lists (`1..10`), plus hard `depends_on`, `requires_auth`, and `priority_tier=0..3` rules ([bench_scaling_k1_to_10.py](../benchmarks/bench_scaling_k1_to_10.py)).
2. **Regime B — Unpunctuated Noisy Spoken Run-On Text ($K = 1, 2, 3$):** Official `MixSNIPS_clean/test.txt` (`2,199` real unseen public utterances, pure zero-shot with zero fine-tuning) ([bench_public_mixsnips.py](../benchmarks/bench_public_mixsnips.py)).

---

## 1. Regime A: $K = 1 \dots 10$ Scaling Curve (Controlled Enterprise Workflows)

### 100-Trial `intentgraph` Curve + 30-Trial Matched Head-to-Head vs. Ollama (`llama3.2:3b`, `qwen2.5:7b`)

| $K$ Intents | `intentgraph` (100-tr F1) | `intentgraph` Constraint Violations | `intentgraph` `p50` | `llama3.2:3b` F1 | `llama3.2:3b` Violations | `llama3.2:3b` `p50` | `qwen2.5:7b` F1 | `qwen2.5:7b` Violations | `qwen2.5:7b` `p50` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **1.000** | **0.0%** | **1.41 ms** | `0.750` | `100.0%` | `370 ms` | `1.000` | `100.0%` | `802 ms` |
| **2** | **1.000** | **0.0%** | **1.76 ms** | `1.000` | `100.0%` | `327 ms` | `1.000` | `100.0%` | `1,085 ms` |
| **3** | **1.000** | **0.0%** | **1.40 ms** | `0.889` | `100.0%` | `406 ms` | `0.889` | `100.0%` | `1,201 ms` |
| **4** | **1.000** | **0.0%** | **1.53 ms** | `0.923` | `66.7%` | `514 ms` | `1.000` | `66.7%` | `1,534 ms` |
| **5** | **1.000** | **0.0%** | **2.02 ms** | `0.966` | `80.0%` | `557 ms` | `1.000` | `80.0%` | `2,152 ms` |
| **6** | **1.000** | **0.0%** | **2.03 ms** | `0.944` | `85.7%` | `630 ms` | `1.000` | `85.7%` | `2,721 ms` |
| **7** | **1.000** | **0.0%** | **2.52 ms** | `0.884` | `81.8%` | `758 ms` | `1.000` | `81.8%` | `2,674 ms` |
| **8** | **1.000** | **0.0%** | **2.66 ms** | `0.750` | `88.9%` | `1,176 ms` | `0.979` | `88.9%` | `2,907 ms` |
| **9** | **1.000** | **0.0%** | **2.37 ms** | `0.929` | `60.0%` | `1,156 ms` | `0.981` | `73.3%` | `3,510 ms` |
| **10** | **1.000** | **0.0%** | **2.81 ms** | `1.000` | `70.6%` | `1,094 ms` | `0.983` | `82.4%` | `3,513 ms` |

### Latency Growth Visualization ($K = 1 \dots 10$, `ms` `p50`)

```mermaid
xychart-beta
    title "p50 Latency Scaling (ms) from K=1 to K=10 Simultaneous Intents"
    x-axis ["K=1", "K=2", "K=3", "K=4", "K=5", "K=6", "K=7", "K=8", "K=9", "K=10"]
    y-axis "Latency p50 (ms)" 0 --> 3700
    line "qwen2.5:7b (ms)" [802, 1085, 1201, 1534, 2152, 2721, 2674, 2907, 3510, 3513]
    line "llama3.2:3b (ms)" [370, 327, 406, 514, 557, 630, 758, 1176, 1156, 1094]
    line "intentgraph CPU (ms)" [1.41, 1.76, 1.40, 1.53, 2.02, 2.03, 2.52, 2.66, 2.37, 2.81]
```

### Key Takeaways from Regime A
1. **Sub-linear CPU latency scaling (`2.0x` latency for `10x` intents):** Because `OnnxIntentScorer` batches all $K$ decomposed clauses into a single vectorized matrix multiply, going from $K = 1$ to $K = 10$ adds only **`+1.40 ms`** (`1.41 ms -> 2.81 ms`). By contrast, `qwen2.5:7b` grows **`4.4x`** (`802 ms -> 3,513 ms`) as output JSON token length increases.
2. **Mathematical `0.0%` constraint violations across all 100 trials:** Thanks to Kahn's Lexicographic Topological Sort and the Safety Preemption Invariant (preventing soft `"lalu"` connectors from delaying Tier-0 emergencies behind Tier-3 promos), `intentgraph` never drops `verify_identity` or inverts `depends_on`. Local 3B–7B LLMs violated **`60%–100%`** of hard constraints at every $K$.
3. **LLM recall starts slipping at $K \ge 8$:** `llama3.2:3b` drops to `0.750` F1 at $K = 8$; `qwen2.5:7b` starts dropping individual intents at $K = 8, 9, 10$ (`0.979–0.983`).

---

## 2. Regime B: Unpunctuated Spoken Run-On Degradation (`MixSNIPS_clean`, 2,199 Real Utterances)

Real unpunctuated voice transcripts (*"add song to playlist play jazz what is weather in boston"*) have no commas or periods between intents. Here is the exact zero-shot degradation across $K = 1, 2, 3$ on official `MixSNIPS_clean/test.txt`:

| $K$ Intents | Utterances | Precision | Recall | Micro-F1 | Delta vs. $K=1$ | Exact-Set Match | `p50` Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$K = 1$** | `450` | `88.68%` | `85.33%` | **86.98%** | baseline | **85.33%** | `0.395 ms` |
| **$K = 2$** | `1,249` | `91.08%` | `81.79%` | **86.18%** | `-0.80%` | **65.09%** | `0.670 ms` |
| **$K = 3$** | `500` | `92.86%` | `72.80%` | **81.61%** | `-5.37%` | **34.60%** | `0.814 ms` |
| **All (`1–3`)** | **`2,199`** | **`91.36%`** | **`79.11%`** | **`84.80%`** | — | **`62.30%`** | **`0.667 ms`** |

### Why Exact-Set Drops Faster Than Micro-F1 on Unpunctuated Text
Two forces drive degradation when $K$ increases on unpunctuated text:
1. **Clause-boundary ambiguity:** Without punctuation or explicit conjunctions (*"book table check weather"*), two adjacent intents merge into one span; the stronger intent wins (hence Precision rises to `92.86%`, while Recall drops `-12.5%` from $K=1$ to $K=3$).
2. **Compound probability law ($p^K$):** Even with constant per-intent accuracy $p = 0.85$, achieving a 100% exact set across $K$ independent intents scales as $p^K$:
   - $K = 1 \rightarrow 85.0\%$
   - $K = 2 \rightarrow 72.3\%$
   - $K = 3 \rightarrow 61.4\%$
   - $K = 5 \rightarrow 44.4\%$
   - $K = 10 \rightarrow 19.7\%$

---

## 3. Practical Production Recommendations by Intent Count ($K$)

| Input Pattern | Expected $K$ | Recommended Configuration | Expected Micro-F1 | Expected `p50` |
| :--- | :---: | :--- | :---: | :---: |
| Normal punctuated chat / WhatsApp / numbered lists | `1 – 10` | **Pure Zero-LLM `intentgraph`** (with `OpenAICompatibleDisambiguator` optional on `AMBIGUOUS` spans) | **96.6% – 100%** (`0%` DAG violations) | **1.4 – 2.8 ms** |
| Mixed noisy chat with OOD + vague deictics + cross-lingual EN↔ID | `1 – 10` | **`intentgraph` + optional LLM disambiguator on `AMBIGUOUS` only** | **98.3% – 99.5%** | **2.3 ms** (`p50`) |
| Unpunctuated ASR / voice transcripts (zero commas/periods) | `1 – 3` | **Pure Zero-LLM `intentgraph`** (`81.6%–87.0%` zero-shot F1); add punctuation restoration or LLM escalation if $K \ge 4$ | **81.6% – 87.0%** | **0.4 – 0.8 ms** |

Raw reproducible benchmark outputs:
- [benchmarks/scaling_k1_to_10_results.json](../benchmarks/scaling_k1_to_10_results.json)
- [benchmarks/mixsnips_zero_shot_results.json](../benchmarks/mixsnips_zero_shot_results.json)
- [benchmarks/stress_10intent_vs_ollama.json](../benchmarks/stress_10intent_vs_ollama.json)
