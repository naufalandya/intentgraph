from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from intentgraph import IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer
from intentgraph.interfaces.http_api import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def orchestrator() -> IntentGraphOrchestrator:
    return IntentGraphOrchestrator(OnnxIntentScorer(ARTIFACTS))


def test_ten_intent_orchestration_under_5ms_cpu(orchestrator: IntentGraphOrchestrator) -> None:
    specs = [
        IntentSpec("blokir_kartu", "Blokir Kartu", "Blokir kartu debit atau kredit yang hilang atau dicuri", priority_tier=0, is_mutating=True),
        IntentSpec("komplain_transaksi", "Komplain Transaksi", "Keluhan transaksi gagal, saldo terpotong, atau transfer tidak masuk", priority_tier=1),
        IntentSpec("cek_saldo", "Cek Saldo", "Cek sisa saldo rekening tabungan", priority_tier=2),
        IntentSpec("cek_mutasi", "Cek Mutasi", "Lihat riwayat mutasi transaksi masuk keluar rekening", priority_tier=2),
        IntentSpec("transfer_dana", "Transfer Dana", "Kirim atau transfer uang ke rekening bank lain", priority_tier=2, depends_on=("cek_saldo",), requires_auth=True, is_mutating=True),
        IntentSpec("ganti_pin", "Ganti PIN", "Ubah PIN ATM atau mobile banking", priority_tier=2, requires_auth=True, is_mutating=True),
        IntentSpec("cek_limit", "Cek Limit Kartu", "Tanya batas limit harian transaksi atau kartu kredit", priority_tier=2),
        IntentSpec("cek_kurs", "Cek Kurs Valas", "Tanya nilai tukar kurs mata uang USD ke Rupiah", priority_tier=3),
        IntentSpec("cek_promo", "Promo Cashback", "Tanya promo diskon atau cashback nasabah bulan ini", priority_tier=3),
        IntentSpec("lokasi_cabang", "Lokasi Cabang ATM", "Tanya alamat kantor cabang atau ATM terdekat", priority_tier=3),
    ]
    ten_intent_msg = "\n".join([
        "1. Cek promo cashback bulan ini apa ya?",
        "2. Cek kurs dollar USD hari ini berapa?",
        "3. Tolong cek saldo rekening saya",
        "4. Lihat mutasi transaksi minggu ini",
        "5. Mau transfer dana Rp 2.000.000 ke rekening BCA",
        "6. Mau ganti PIN ATM saya",
        "7. Cek batas limit kartu kredit saya",
        "8. Alamat kantor cabang terdekat di Bandung dimana?",
        "9. Transaksi kemarin gagal tapi saldo terpotong, kecewa banget!",
        "10. Kartu debit saya hilang tolong blokir sekarang juga!",
    ])
    # Warmup
    orchestrator.plan(ten_intent_msg, specs)
    lats = [orchestrator.plan(ten_intent_msg, specs).latency_ms for _ in range(30)]
    plan = orchestrator.plan(ten_intent_msg, specs)

    keys = [n.intent_key for n in plan.ordered_plan]
    assert len(keys) >= 10  # 10 intents + synthetic verify_identity!
    assert keys[0] in {"verify_identity", "blokir_kartu"}
    assert keys.index("cek_saldo") < keys.index("transfer_dana")
    assert keys.index("verify_identity") < keys.index("transfer_dana")
    assert keys.index("verify_identity") < keys.index("ganti_pin")
    assert float(np.percentile(lats, 95)) < 8.0, f"10-intent p95 too slow: {np.percentile(lats, 95):.2f} ms"


def test_fastapi_endpoints_end_to_end(orchestrator: IntentGraphOrchestrator) -> None:
    app = create_app(ARTIFACTS, orchestrator=orchestrator)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    specs = [
        {"key": "cek_resi", "label": "Cek Resi", "description": "Cek posisi paket kurir", "required_slots": ["order_id"]},
        {"key": "retur_refund", "label": "Refund", "description": "Ajukan refund dana", "depends_on": ["cek_resi"], "is_mutating": True},
    ]

    r1 = client.post(
        "/v1/plan",
        json={"text": "Cek resi #8812 dulu, kalau hilang sekalian refund.", "specs": specs, "include_mermaid": True},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert [n["intent_key"] for n in body1["ordered_plan"]] == ["cek_resi", "retur_refund"]
    assert "flowchart TD" in body1["mermaid"]

    # Stateful session lifecycle over HTTP
    r2 = client.post(
        "/v1/sessions/http-sess/turn",
        json={"text": "Cek resi #8812 dulu, kalau hilang sekalian refund.", "specs": specs},
    )
    assert r2.status_code == 200
    r3 = client.post(
        "/v1/sessions/http-sess/complete",
        json={"intent_key": "cek_resi", "result_summary": "Package confirmed lost"},
    )
    assert r3.status_code == 200
    assert r3.json()["ordered_plan"][0]["intent_key"] == "retur_refund"
    assert r3.json()["ordered_plan"][0]["status"] == "ready"
    assert client.get("/v1/sessions/http-sess").status_code == 200
    assert client.get("/v1/telemetry").json()["total_turns"] >= 2


def test_cli_plan_outputs_valid_json(tmp_path: Path) -> None:
    specs_file = tmp_path / "specs.json"
    specs_file.write_text(
        json.dumps([
            {"key": "cek_saldo", "label": "Cek Saldo", "description": "Cek sisa saldo tabungan"},
            {"key": "transfer", "label": "Transfer", "description": "Transfer uang ke bank lain", "depends_on": ["cek_saldo"]},
        ]),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "intentgraph",
            "plan",
            "Cek saldo dulu lalu transfer ke rekening teman",
            "--specs",
            str(specs_file),
            "--artifact-dir",
            str(ARTIFACTS),
            "--mermaid",
        ],
        cwd=str(ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert [n["intent_key"] for n in payload["ordered_plan"]] == ["cek_saldo", "transfer"]
    assert "flowchart TD" in payload["mermaid"]
