from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from intentgraph import IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer, TriageConfig
from intentgraph.domain.triage import FourWayTriageEngine

ROOT = Path(__file__).resolve().parents[1]
MIXSNIPS_PATH = ROOT / "data" / "public" / "mixsnips_test.jsonl"

# Canonical 7 SNIPS intent descriptions (pure zero-shot: zero training on MixSNIPS!)
MIXSNIPS_SPECS = [
    IntentSpec("AddToPlaylist", "Add To Playlist", "Add a song, track, or artist to a music playlist"),
    IntentSpec("BookRestaurant", "Book Restaurant", "Reserve or book a table at a restaurant, bar, or pub for dining"),
    IntentSpec("GetWeather", "Get Weather", "Check the weather forecast, temperature, rain, snow, or climate in a city"),
    IntentSpec("PlayMusic", "Play Music", "Play a song, album, track, chant, or music by an artist on Spotify or player"),
    IntentSpec("RateBook", "Rate Book", "Give a star rating or points score out of 6 to a book, novel, or textbook"),
    IntentSpec("SearchCreativeWork", "Search Creative Work", "Find or search for a movie, TV show, book, album, saga, painting, or video game"),
    IntentSpec("SearchScreeningEvent", "Search Screening Event", "Find movie showtimes, film schedules, or cinema screenings at a theater"),
]


def main() -> None:
    rows = [json.loads(l) for l in MIXSNIPS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    scorer = OnnxIntentScorer(ROOT / "artifacts")
    # MixSNIPS has no OOD/noise sentences, so use standard in-domain floor
    orch = IntentGraphOrchestrator(
        scorer,
        triage_engine=FourWayTriageEngine(TriageConfig(min_cosine_floor=0.14, ambiguity_margin=0.02)),
    )
    # Warmup
    orch.plan(rows[0]["text"], MIXSNIPS_SPECS, auth_verified=True)

    tp = fp = fn = exact = 0
    by_k: dict[int, dict[str, Any]] = {}
    lats: list[float] = []
    t_start = time.perf_counter()

    for r in rows:
        plan = orch.plan(r["text"], MIXSNIPS_SPECS, auth_verified=True)
        lats.append(plan.latency_ms)
        pred_set = {n.intent_key for n in plan.ordered_plan}
        # Include top candidate of any ambiguous span since MixSNIPS is closed-world multi-label
        for amb in plan.ambiguous_spans:
            if amb.intent_key:
                pred_set.add(amb.intent_key)
        gold_set = set(r["intents"])
        k = len(gold_set)
        bk = by_k.setdefault(k, {"count": 0, "tp": 0, "fp": 0, "fn": 0, "exact": 0, "lats": []})
        bk["count"] += 1
        bk["tp"] += len(pred_set & gold_set)
        bk["fp"] += len(pred_set - gold_set)
        bk["fn"] += len(gold_set - pred_set)
        if pred_set == gold_set:
            bk["exact"] += 1
        bk["lats"].append(plan.latency_ms)

        tp += len(pred_set & gold_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
        if pred_set == gold_set:
            exact += 1

    wall = time.perf_counter() - t_start
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    arr = np.array(lats)

    by_k_summary = {}
    for k, bk in sorted(by_k.items()):
        kp = bk["tp"] / max(1, bk["tp"] + bk["fp"])
        kr = bk["tp"] / max(1, bk["tp"] + bk["fn"])
        kf1 = 2 * kp * kr / max(1e-9, kp + kr)
        by_k_summary[str(k)] = {
            "utterances": bk["count"],
            "precision": round(kp, 4),
            "recall": round(kr, 4),
            "micro_f1": round(kf1, 4),
            "exact_set_accuracy": round(bk["exact"] / max(1, bk["count"]), 4),
            "p50_ms": round(float(np.percentile(bk["lats"], 50)), 3),
        }

    summary = {
        "dataset": "MixSNIPS_clean (test.txt, zero-shot, zero fine-tuning)",
        "total_utterances": len(rows),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "micro_f1": round(f1, 4),
        "exact_set_accuracy": round(exact / len(rows), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_req_per_sec": round(len(rows) / wall, 1),
        "total_wall_seconds": round(wall, 2),
        "by_intent_count_k": by_k_summary,
    }
    (ROOT / "benchmarks" / "mixsnips_zero_shot_results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
