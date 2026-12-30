from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_10intent_vs_ollama import DOMAINS, SCENARIOS
from intentgraph import IntentGraphOrchestrator, OnnxIntentScorer

scorer = OnnxIntentScorer(ROOT / "artifacts")
orch = IntentGraphOrchestrator(scorer)

for sc in SCENARIOS:
    specs = DOMAINS[sc["domain"]]
    plan = orch.plan(sc["text"], specs, auth_verified=False)
    pred = {n.intent_key for n in plan.ordered_plan if n.intent_key != "verify_identity"}
    gold = set(sc["expected_intents"])
    missed = gold - pred
    extra = pred - gold
    if missed or extra:
        print(f"=== {sc['id']} ({sc['domain']}) MISSED={missed} EXTRA={extra} ===")
        for sp in orch.decomposer.decompose(sc["text"]):
            sc_obj = scorer.score_batch([sp.text], specs)[0]
            tri = orch.triage_engine.triage(sp, sc_obj, {s.key: s for s in specs})
            print(f"  [{tri.bucket.value:10s}] rel={sp.relation.value:12s} best={sc_obj.best_key:18s} cos={sc_obj.best_cosine:.3f} m={sc_obj.margin:.3f} | {sp.text}")
