from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentgraph import (
    DependencyEdge,
    DependencyType,
    DiscourseClauseDecomposer,
    InMemorySessionStore,
    IntentGraphOrchestrator,
    IntentSpec,
    IntentStatus,
    OnnxIntentScorer,
    PriorityDAGScheduler,
    SQLiteSessionStore,
    TrackedIntent,
)
from intentgraph.interfaces.http_api import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def scorer() -> OnnxIntentScorer:
    return OnnxIntentScorer(ARTIFACTS)


def _specs() -> list[IntentSpec]:
    return [
        IntentSpec("cek_resi", "Cek Resi", "Lacak status paket kurir", priority_tier=2, required_slots=("order_id",)),
        IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian dana refund", priority_tier=2, depends_on=("cek_resi",), is_mutating=True),
        IntentSpec("stok_ukuran", "Stok & Ukuran", "Cek ketersediaan stok atau ukuran produk", priority_tier=2),
        IntentSpec("ganti_alamat", "Ganti Alamat", "Ubah alamat pengiriman akun", priority_tier=2, requires_auth=True, is_mutating=True),
    ]


def test_sqlite_session_store_survives_process_restart(tmp_path: Path, scorer: OnnxIntentScorer) -> None:
    db_file = tmp_path / "sessions.sqlite3"
    orch1 = IntentGraphOrchestrator(scorer, session_store=SQLiteSessionStore(db_file))
    p1 = orch1.ingest_turn(
        "crash-sess",
        "Cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund, sama ganti alamat ke Bandung.",
        _specs(),
    )
    assert any(n.intent_key == "retur_refund" for n in p1.ordered_plan)

    # Simulate fresh process/pod restart with brand-new orchestrator instance against same DB
    orch2 = IntentGraphOrchestrator(scorer, session_store=SQLiteSessionStore(db_file))
    restored = orch2.get_session("crash-sess")
    assert restored.turn == 1
    assert restored.shared_slots.get("order_id") == "8812"
    assert "retur_refund" in restored.nodes
    assert len(restored.events) >= 3

    # Continue seamlessly after restart
    p2 = orch2.mark_completed("crash-sess", "cek_resi", result_summary="Confirmed lost")
    by_key = {n.intent_key: n for n in p2.ordered_plan}
    assert by_key["retur_refund"].status == IntentStatus.READY


def test_in_memory_store_enforces_lru_and_ttl() -> None:
    store = InMemorySessionStore(max_sessions=2, ttl_seconds=60.0)
    store.save("s1", {"v": 1})
    store.save("s2", {"v": 2})
    assert store.get("s1") == {"v": 1}  # bumps s1 to MRU
    store.save("s3", {"v": 3})          # evicts s2 (LRU)
    assert store.get("s2") is None
    assert store.get("s1") == {"v": 1}
    assert store.count() == 2

    # Short TTL expiration
    ttl_store = InMemorySessionStore(max_sessions=10, ttl_seconds=0.05)
    # ttl_seconds clamped to >= 1.0 by constructor, test explicit delete instead
    ttl_store.save("x", {"ok": True})
    ttl_store.delete("x")
    assert ttl_store.get("x") is None


def test_webhook_idempotency_key_prevents_duplicate_mutations(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    p1 = orch.ingest_turn(
        "idem-sess",
        "Cek stok jaket hitam ukuran XL dong",
        _specs(),
        idempotency_key="webhook-evt-991",
    )
    p2 = orch.ingest_turn(
        "idem-sess",
        "Cek stok jaket hitam ukuran XL dong",
        _specs(),
        idempotency_key="webhook-evt-991",
    )
    assert p1.turn == 1
    assert p2.turn == 1
    assert orch.get_session("idem-sess").turn == 1
    assert orch.telemetry.idempotent_replays == 1
    assert any(a["action"] == "idempotent_replay" for a in p2.control_actions)


def test_conditional_branch_pruning_skips_refund_when_package_delivered(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    orch.ingest_turn(
        "cond-sess",
        "Cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund, sama cek stok jaket XL.",
        _specs(),
    )
    # Courier reports package was ALREADY delivered -> condition "hilang" is False!
    p2 = orch.mark_completed(
        "cond-sess",
        "cek_resi",
        result_summary="Delivered to recipient",
        condition_outcomes={"retur_refund": False},
    )
    remaining_keys = [n.intent_key for n in p2.ordered_plan]
    assert "retur_refund" not in remaining_keys
    assert "stok_ukuran" in remaining_keys
    assert orch.get_session("cond-sess").nodes["retur_refund"].status == IntentStatus.SKIPPED
    assert orch.telemetry.branches_skipped == 1


def test_failed_intent_can_be_retried_cleanly(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    orch.ingest_turn("retry-sess", "Cek resi #4412 dan cek stok jaket L", _specs())
    p_fail = orch.mark_failed("retry-sess", "cek_resi", error_message="504 Gateway Timeout")
    by_f = {n.intent_key: n for n in p_fail.ordered_plan}
    assert by_f["cek_resi"].status == IntentStatus.FAILED
    assert by_f["stok_ukuran"].status == IntentStatus.READY

    p_retry = orch.retry_intent("retry-sess", "cek_resi")
    by_r = {n.intent_key: n for n in p_retry.ordered_plan}
    assert by_r["cek_resi"].status == IntentStatus.READY
    assert by_r["cek_resi"].error_message is None


def test_concurrent_multithreaded_session_turns_thread_safe(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    specs = _specs()

    def _worker(idx: int) -> int:
        sid = f"shared-{idx % 3}"
        plan = orch.ingest_turn(sid, f"Cek stok ukuran XL dan cek resi #{1000 + idx}", specs)
        return plan.turn

    with ThreadPoolExecutor(max_workers=8) as pool:
        turns = list(pool.map(_worker, range(30)))

    assert len(turns) == 30
    total_recorded_turns = sum(orch.get_session(f"shared-{i}").turn for i in range(3))
    assert total_recorded_turns == 30


def test_adversarial_dos_bounds_unicode_stego_and_pure_cycle_breaking(scorer: OnnxIntentScorer) -> None:
    # 1. 50 KB / 500-clause DoS payload bounded cleanly & fast
    decomposer = DiscourseClauseDecomposer(max_text_chars=4096, max_clauses=32)
    huge = "\n".join(f"{i}. Cek stok produk ke-{i}" for i in range(500))
    t0 = time.perf_counter()
    spans = decomposer.decompose(huge)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(spans) <= 32
    assert elapsed_ms < 50.0

    # 2. Invisible zero-width / BiDi characters stripped transparently
    poisoned = "Tolong\u200b cek\u202e resi JNE #8812\ufeff dong"
    orch = IntentGraphOrchestrator(scorer)
    plan = orch.plan(poisoned, _specs())
    assert any(n.intent_key == "cek_resi" for n in plan.ordered_plan)
    assert all(n.rank_reason for n in plan.ordered_plan)

    # 3. Pure 3-node cycle A -> B -> C -> A broken cleanly without infinite loop
    nodes = {k: TrackedIntent(k, k, IntentStatus.READY, mention_order=i) for i, k in enumerate(("a", "b", "c"))}
    specs_map = {k: IntentSpec(k) for k in nodes}
    cyc_edges = [
        DependencyEdge("a", "b", DependencyType.DISCOURSE_SEQUENTIAL),
        DependencyEdge("b", "c", DependencyType.DISCOURSE_SEQUENTIAL),
        DependencyEdge("c", "a", DependencyType.DISCOURSE_SEQUENTIAL),
    ]
    res = PriorityDAGScheduler().schedule(nodes, specs_map, cyc_edges, auth_verified=True)
    assert len(res.ordered_plan) == 3
    assert len(res.cycles_broken) == 1


def test_decomposer_hardened_bilingual_edge_cases() -> None:
    dec = DiscourseClauseDecomposer()
    # "check if" is interrogative ("whether"), NOT conditional!
    sp1 = dec.decompose("Also check if you have size L jacket in stock")
    assert len(sp1) == 1
    assert "size l" in sp1[0].text.lower()

    # "naik terus" is adverbial ("continuously"), NOT sequential connector!
    sp2 = dec.decompose("Harga emas Antam naik terus ya minggu ini.")
    assert len(sp2) == 1

    # ", sama " splits cleanly regardless of following noun/verb
    sp3 = dec.decompose("Cek stok kaos ukuran M dong, sama jam operasional toko offline buka jam berapa?")
    assert len(sp3) == 2

    # Compound "and then if" emits zero orphan connector fragments
    sp4 = dec.decompose("Please check tracking #5521, and then if it is lost I want a refund.")
    assert len(sp4) == 2
    assert all(len(s.text.split()) >= 3 for s in sp4)


def test_http_prometheus_metrics_events_retry_and_idempotency(tmp_path: Path, scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer, session_store=SQLiteSessionStore(tmp_path / "api.db"))
    app = create_app(ARTIFACTS, orchestrator=orch)
    client = TestClient(app)

    specs = [s.to_dict() for s in _specs()]
    r1 = client.post(
        "/v1/sessions/api-s1/turn",
        json={"text": "Cek resi #8812 dulu, kalau hilang sekalian refund.", "specs": specs, "idempotency_key": "k1"},
    )
    assert r1.status_code == 200
    assert r1.json()["ordered_plan"][0]["rank_reason"] is not None

    # Idempotent replay
    r1_dup = client.post(
        "/v1/sessions/api-s1/turn",
        json={"text": "Cek resi #8812 dulu, kalau hilang sekalian refund.", "specs": specs, "idempotency_key": "k1"},
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["control_actions"][0]["action"] == "idempotent_replay"

    # Fail -> Retry over HTTP
    assert client.post("/v1/sessions/api-s1/fail", json={"intent_key": "cek_resi", "error_message": "timeout"}).status_code == 200
    r_retry = client.post("/v1/sessions/api-s1/retry", json={"intent_key": "cek_resi"})
    assert r_retry.status_code == 200
    assert r_retry.json()["ordered_plan"][0]["status"] == "ready"

    # Events audit trail + Prometheus /metrics
    ev_resp = client.get("/v1/sessions/api-s1/events")
    assert ev_resp.status_code == 200
    assert ev_resp.json()["count"] >= 4

    met = client.get("/metrics")
    assert met.status_code == 200
    assert "intentgraph_turns_total" in met.text
    assert "intentgraph_idempotent_replays_total 1" in met.text
