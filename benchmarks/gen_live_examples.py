from __future__ import annotations

import json
from pathlib import Path

from intentgraph import IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer

ROOT = Path(__file__).resolve().parents[1]
orch = IntentGraphOrchestrator(OnnxIntentScorer(ROOT / "artifacts"))

specs = [
    IntentSpec("blokir_akun", "Blokir Akun Darurat", "Laporkan akun diretas atau minta blokir akun segera", priority_tier=0, is_mutating=True),
    IntentSpec("komplain", "Komplain Pesanan", "Keluhan barang kurang, rusak, atau mengecewakan", priority_tier=1),
    IntentSpec("cek_resi", "Cek Resi", "Lacak status paket kurir", priority_tier=2, required_slots=("order_id",)),
    IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian barang atau refund dana", priority_tier=2, depends_on=("cek_resi",), is_mutating=True, required_slots=("order_id",)),
    IntentSpec("ganti_alamat", "Ganti Alamat", "Ubah alamat pengiriman akun", priority_tier=2, requires_auth=True, is_mutating=True),
    IntentSpec("stok_ukuran", "Stok & Ukuran", "Tanya ketersediaan stok warna atau ukuran produk", priority_tier=2),
    IntentSpec("cek_promo", "Promo & Voucher", "Tanya promo diskon member bulan ini", priority_tier=3),
]

# Warmup
orch.plan("warmup", specs)

# Example 1: Messy 1-paragraph bilingual message (6 intents + noise + vague deictic + conditional + auth gate)
msg1 = (
    "Halo min, gila macet banget Jakarta hari ini. "
    "Kemarin barang pesanan saya datang cuma 1 padahal pesan 2, kecewa banget! "
    "Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. "
    "Abis itu cek stok jaket hitam ukuran XL masih ada gak, "
    "sama ganti alamat pengiriman akun saya ke Bandung. "
    "Oh ya promo member bulan ini apa ya? "
    "Terus yang kemarin itu gimana ya?"
)
p1 = orch.plan(msg1, specs, auth_verified=False)

# Example 2: 4-Turn Stateful Lifecycle (missing slot -> slot fill + cancel -> auth complete -> conditional SKIPPED)
t1 = orch.ingest_turn(
    "demo-42",
    "Tolong cek resi paket saya, kalau hilang ajuin refund, sama ganti alamat pengiriman ke Bandung.",
    specs,
    idempotency_key="wa-001",
)
t2 = orch.ingest_turn(
    "demo-42",
    "Nomor ordernya #9941. Eh stok jaket ukuran XL masih ada gak?",
    specs,
    idempotency_key="wa-002",
)
t3 = orch.mark_completed(
    "demo-42",
    "cek_resi",
    result_summary="Courier confirmed package delivered safely at 14:20",
    condition_outcomes={"retur_refund": False},
)
t4 = orch.mark_completed(
    "demo-42",
    "verify_identity",
    result_summary="OTP verified",
)

out = {
    "example1_input": msg1,
    "example1_output": p1.to_dict(),
    "example1_mermaid": p1.to_mermaid(),
    "example2_turns": {
        "turn1_missing_slot_and_auth_blocked": t1.to_dict(),
        "turn2_slot_propagated_and_new_intent": t2.to_dict(),
        "turn3_conditional_pruned_skipped": t3.to_dict(),
        "turn4_auth_completed_unblocked": t4.to_dict(),
    },
}
print(json.dumps(out, indent=2, ensure_ascii=False))
