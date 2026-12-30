from __future__ import annotations

from pathlib import Path

import pytest

from intentgraph import (
    AUTH_NODE_KEY,
    DisambiguationResult,
    IntentGraphOrchestrator,
    IntentSpec,
    IntentStatus,
    OnnxIntentScorer,
    TriagedSpan,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def _ecommerce_specs() -> list[IntentSpec]:
    return [
        IntentSpec("blokir_akun", "Blokir Akun Darurat", "Laporkan akun diretas, transaksi mencurigakan, atau minta blokir akun segera", priority_tier=0, is_mutating=True),
        IntentSpec("komplain", "Komplain Pesanan", "Pelanggan mengeluhkan barang kurang, rusak, cacat, atau pelayanan mengecewakan", priority_tier=1),
        IntentSpec("cek_resi", "Cek Resi Pengiriman", "Pelanggan menanyakan posisi paket atau status pengiriman resi kurir", priority_tier=2, required_slots=("order_id",)),
        IntentSpec("retur_refund", "Retur & Refund", "Pelanggan ingin mengembalikan barang, tukar barang, atau mengajukan pengembalian dana refund", priority_tier=2, depends_on=("cek_resi",), is_mutating=True, required_slots=("order_id",)),
        IntentSpec("ganti_alamat", "Ganti Alamat", "Pelanggan ingin mengubah alamat pengiriman rumah atau kantor di akun", priority_tier=2, requires_auth=True, is_mutating=True),
        IntentSpec("stok_ukuran", "Stok & Ukuran", "Pelanggan menanyakan ketersediaan stok, warna, atau ukuran produk", priority_tier=2),
        IntentSpec("cek_promo", "Promo & Diskon", "Pelanggan menanyakan voucher diskon, promo member, atau cashback bulan ini", priority_tier=3),
    ]


@pytest.fixture(scope="module")
def scorer() -> OnnxIntentScorer:
    return OnnxIntentScorer(ARTIFACTS)


def test_messy_bilingual_multi_intent_with_noise_ambiguity_conditional_and_auth(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    msg = (
        "Halo min, gila macet banget Jakarta hari ini. "
        "Kemarin barang pesanan saya datang cuma 1 padahal pesan 2, kecewa banget! "
        "Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. "
        "Abis itu cek stok jaket hitam ukuran XL masih ada gak, "
        "sama ganti alamat pengiriman akun saya ke Bandung. "
        "Oh ya promo member bulan ini apa ya? "
        "Terus yang kemarin itu gimana ya?"
    )
    plan = orch.plan(msg, _ecommerce_specs(), auth_verified=False)

    planned_keys = [n.intent_key for n in plan.ordered_plan]
    # 1. Irrelevant noise dropped
    assert len(plan.irrelevant_spans) >= 1
    assert any("macet" in s.span.text.lower() for s in plan.irrelevant_spans)
    # 2. Underspecified deictic flagged AMBIGUOUS (not guessed!)
    assert len(plan.ambiguous_spans) >= 1
    assert any("kemarin" in s.span.text.lower() for s in plan.ambiguous_spans)
    # 3. Core intents detected & ordered with zero dependency violations
    for expected in (AUTH_NODE_KEY, "komplain", "cek_resi", "retur_refund", "stok_ukuran", "ganti_alamat", "cek_promo"):
        assert expected in planned_keys, f"Missing {expected} in {planned_keys}"
    # Hard DAG ordering invariants
    assert planned_keys.index(AUTH_NODE_KEY) < planned_keys.index("ganti_alamat")
    assert planned_keys.index("cek_resi") < planned_keys.index("retur_refund")
    assert planned_keys.index("komplain") < planned_keys.index("cek_promo")
    # Conditional edge metadata preserved
    refund_node = next(n for n in plan.ordered_plan if n.intent_key == "retur_refund")
    assert refund_node.condition is not None and "hilang" in refund_node.condition.lower()
    # Shared slot #8812 propagated to both cek_resi and retur_refund!
    assert refund_node.slots.get("order_id") == "8812"
    assert refund_node.missing_slots == []
    # Mermaid rendering works
    assert "flowchart TD" in plan.to_mermaid()
    assert plan.latency_ms < 25.0


def test_multi_turn_slot_propagation_auth_unblock_cancel_and_failure_isolation(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    specs = _ecommerce_specs()

    # Turn 1: Missing order_id for cek_resi + retur_refund, plus auth-gated ganti_alamat
    p1 = orch.ingest_turn(
        "sess-1",
        "Tolong cek resi paket saya, kalau hilang ajuin refund, sama ganti alamat pengiriman ke Bandung.",
        specs,
    )
    by_key1 = {n.intent_key: n for n in p1.ordered_plan}
    assert by_key1["cek_resi"].status == IntentStatus.WAITING_SLOTS
    assert "order_id" in by_key1["cek_resi"].missing_slots
    assert AUTH_NODE_KEY in by_key1
    assert by_key1["ganti_alamat"].status == IntentStatus.BLOCKED

    # Turn 2: User supplies ONLY order number + cancels refund mid-stream!
    p2 = orch.ingest_turn("sess-1", "Nomor ordernya #9941. Eh gak jadi refund ya.", specs)
    by_key2 = {n.intent_key: n for n in p2.ordered_plan}
    assert "retur_refund" not in by_key2  # Cancelled cleanly!
    assert orch.get_session("sess-1").nodes["retur_refund"].status == IntentStatus.CANCELLED
    assert by_key2["cek_resi"].slots.get("order_id") == "9941"
    assert by_key2["cek_resi"].status == IntentStatus.READY  # Unblocked automatically!

    # Turn 3: Complete verify_identity -> ganti_alamat becomes READY!
    p3 = orch.mark_completed("sess-1", AUTH_NODE_KEY, result_summary="OTP verified")
    by_key3 = {n.intent_key: n for n in p3.ordered_plan}
    assert by_key3["ganti_alamat"].status == IntentStatus.READY
    assert by_key3["ganti_alamat"].blocked_by == []

    # Turn 4: Partial failure on cek_resi does NOT break ganti_alamat!
    p4 = orch.mark_failed("sess-1", "cek_resi", error_message="Courier API 504 timeout")
    by_key4 = {n.intent_key: n for n in p4.ordered_plan}
    assert by_key4["cek_resi"].status == IntentStatus.FAILED
    assert by_key4["ganti_alamat"].status == IntentStatus.READY


def test_optional_llm_disambiguator_only_invoked_on_ambiguous_spans(scorer: OnnxIntentScorer) -> None:
    class _StubDisambiguator:
        def __init__(self) -> None:
            self.calls = 0

        def disambiguate(self, triaged: TriagedSpan, specs: list[IntentSpec], full_utterance: str) -> DisambiguationResult:
            self.calls += 1
            return DisambiguationResult(intent_key="cek_resi", confidence=0.91, provider="stub_llm")

    stub = _StubDisambiguator()
    orch = IntentGraphOrchestrator(scorer, disambiguator=stub)
    specs = _ecommerce_specs()

    # Pure clear + noise message -> 0 LLM calls!
    orch.plan("Gila panas banget hari ini. Cek stok jaket ukuran L dong.", specs)
    assert stub.calls == 0

    # Message containing vague deictic -> escalates ONLY that ambiguous span!
    plan = orch.plan("Cek stok jaket ukuran L dong. Terus yang kemarin itu gimana ya?", specs)
    assert stub.calls == 1
    assert any(n.intent_key == "cek_resi" for n in plan.ordered_plan)
    assert orch.telemetry.llm_disambiguations == 1
