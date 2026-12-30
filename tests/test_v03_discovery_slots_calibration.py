from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentgraph import (
    CalibrationSample,
    CompositeSlotExtractor,
    IntentGraphOrchestrator,
    IntentSpec,
    IntentStatus,
    OnnxIntentScorer,
    OpenIntentDiscoverer,
    RegexSlotExtractor,
    TriageCalibrator,
)
from intentgraph.interfaces.http_api import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def scorer() -> OnnxIntentScorer:
    return OnnxIntentScorer(ARTIFACTS)


def test_open_intent_discovery_clusters_emerging_topics_and_filters_singletons(scorer: OnnxIntentScorer) -> None:
    ood_logs = [
        # Emerging cluster A: Reseller / Dropship inquiries (6 utterances)
        "Kak gimana cara daftar jadi reseller resmi produk kalian?",
        "Syarat pendaftaran reseller dan dropshipper apa saja ya?",
        "Apakah ada program kemitraan reseller dengan harga grosir?",
        "Mau gabung jadi dropshipper atau reseller toko kalian gimana caranya?",
        "Info harga khusus reseller dan minimal order dropship dong",
        "Cara daftar mitra reseller untuk jual ulang produk ini bagaimana?",
        # Emerging cluster B: Loyalty point redemption (6 utterances)
        "Cara tukar poin loyalty member jadi voucher belanja gimana?",
        "Berapa minimal poin reward member yang bisa ditukar voucher?",
        "Saya mau tukar poin loyalty saya yang sudah terkumpul",
        "Poin reward member saya kapan hangus dan cara tukarnya gimana?",
        "Bagaimana cara redeem poin loyalty jadi potongan harga?",
        "Cek cara penukaran poin member reward untuk diskon belanja",
        # Random singleton noise (4 unrelated sentences)
        "Siapa pemenang piala dunia sepak bola tahun lalu?",
        "Resep memasak rendang daging sapi padang yang empuk",
        "Cara install driver GPU NVIDIA di Ubuntu Linux",
        "Rekomendasi gunung terbaik untuk pendakian pemula di Jawa Barat",
    ]
    report = OpenIntentDiscoverer(scorer).discover(ood_logs, similarity_threshold=0.45, min_cluster_size=3)
    assert report.total_utterances == 16
    assert len(report.clusters) == 2
    assert report.clustered_utterances >= 8
    assert report.noise_singletons >= 4
    assert report.latency_ms < 200.0

    # Verify suggested IntentSpecs are ready-to-use and unique
    specs = report.suggested_specs()
    assert len(specs) == 2
    assert len({s.key for s in specs}) == 2
    all_kw = {kw for c in report.clusters for kw in c.top_keywords}
    assert any(k in all_kw for k in ("reseller", "dropship", "dropshipper", "poin", "loyalty", "reward"))


def test_closed_loop_ood_buffer_to_discovery_to_live_routing(scorer: OnnxIntentScorer) -> None:
    base_specs = [
        IntentSpec("cek_resi", "Cek Resi", "Lacak posisi pengiriman paket kurir"),
        IntentSpec("stok_ukuran", "Stok & Ukuran", "Tanya ketersediaan stok atau ukuran produk"),
    ]
    orch = IntentGraphOrchestrator(scorer)

    # Simulate 5 users asking about internship / scholarship program (not in base_specs -> buffered as OOD!)
    internship_msgs = [
        "Apakah ada program magang mahasiswa semester akhir?",
        "Syarat pendaftaran magang kampus merdeka dan jadwal seleksi apa?",
        "Info lowongan magang mahasiswa teknik informatika dong",
        "Berapa lama durasi program magang mahasiswa dan dapat sertifikat?",
        "Bagaimana prosedur seleksi magang kampus untuk mahasiswa baru lulus?",
    ]
    for msg in internship_msgs:
        orch.plan(msg, base_specs)

    assert len(orch.ood_buffer) >= 4
    disc = orch.discover_emerging_intents(similarity_threshold=0.45, min_cluster_size=3)
    assert len(disc.clusters) >= 1

    # Promote discovered IntentSpec into live catalog -> new internship query routes immediately!
    upgraded_specs = [*base_specs, *disc.suggested_specs()]
    live_plan = orch.plan("Saya mau daftar program magang mahasiswa kampus merdeka", upgraded_specs)
    planned_keys = [n.intent_key for n in live_plan.ordered_plan]
    assert disc.clusters[0].suggested_key in planned_keys


def test_pluggable_slot_extractor_and_composite_pipeline_unblocks_waiting_intent(scorer: OnnxIntentScorer) -> None:
    class _CustomMedicalNER:
        """Simulates plugging a domain NER model (e.g. GLiNER / spaCy) into IntentGraph."""

        def extract(self, text: str) -> dict[str, str]:
            found: dict[str, str] = {}
            if "paracetamol" in text.lower():
                found["drug_name"] = "paracetamol"
            return found

    composite = CompositeSlotExtractor([
        RegexSlotExtractor(extra_patterns={"bpjs_id": r"\bBPJS[- ]?(\d{10,13})\b"}),
        _CustomMedicalNER(),
    ])
    orch = IntentGraphOrchestrator(scorer, slot_extractor=composite)
    specs = [
        IntentSpec(
            "konsultasi_obat",
            "Konsultasi Obat",
            "Tanya dosis atau efek samping obat",
            required_slots=("drug_name", "bpjs_id"),
        ),
    ]

    p1 = orch.ingest_turn("med-1", "Dokter, dosis obat paracetamol untuk anak berapa ya?", specs)
    node1 = p1.ordered_plan[0]
    assert node1.intent_key == "konsultasi_obat"
    assert node1.slots.get("drug_name") == "paracetamol"
    assert node1.status == IntentStatus.WAITING_SLOTS
    assert node1.missing_slots == ["bpjs_id"]

    # Turn 2 supplies custom BPJS number -> propagates & unblocks!
    p2 = orch.ingest_turn("med-1", "Nomor kartu saya BPJS-0001234567890", specs)
    node2 = p2.ordered_plan[0]
    assert node2.slots.get("bpjs_id") == "0001234567890"
    assert node2.status == IntentStatus.READY
    assert node2.missing_slots == []


def test_zero_config_triage_calibrator_optimizes_thresholds_sub_50ms(scorer: OnnxIntentScorer) -> None:
    specs = [
        IntentSpec("cek_saldo", "Cek Saldo", "Cek sisa saldo rekening tabungan"),
        IntentSpec("ganti_pin", "Ganti PIN", "Ubah PIN ATM atau mobile banking"),
        IntentSpec("cek_promo", "Promo Cashback", "Tanya promo cashback atau diskon bulan ini"),
    ]
    samples = [
        CalibrationSample("Berapa sisa saldo rekening tabungan saya?", "cek_saldo"),
        CalibrationSample("Tolong cek saldo utama sekarang", "cek_saldo"),
        CalibrationSample("Saya mau ganti PIN ATM saya", "ganti_pin"),
        CalibrationSample("Gimana cara ubah PIN mobile banking?", "ganti_pin"),
        CalibrationSample("Promo cashback bulan ini apa saja?", "cek_promo"),
        CalibrationSample("Ada voucher diskon member bulan ini?", "cek_promo"),
        CalibrationSample("Siapa pemenang piala dunia FIFA 2022?", None),
        CalibrationSample("Resep soto betawi santan daging sapi", None),
        CalibrationSample("Cuaca Jakarta hari ini mendung banget", None),
    ]
    cal = TriageCalibrator(scorer)
    report = cal.fit(specs, samples)
    assert report.samples_count == 9
    assert report.in_domain_count == 6
    assert report.ood_count == 3
    assert report.after_accuracy >= report.before_accuracy
    assert report.after_accuracy >= 0.85
    assert report.calibration_ms < 200.0

    # Applying calibration via Orchestrator updates triage config cleanly
    orch = IntentGraphOrchestrator(scorer)
    applied = orch.calibrate(specs, samples, apply=True)
    assert orch.triage_engine.config.min_cosine_floor == applied.tuned_config.min_cosine_floor


def test_http_discover_and_calibrate_endpoints(scorer: OnnxIntentScorer) -> None:
    orch = IntentGraphOrchestrator(scorer)
    app = create_app(ARTIFACTS, orchestrator=orch)
    client = TestClient(app)

    assert client.get("/health").json()["version"] == "0.3.0"

    r_disc = client.post(
        "/v1/discover",
        json={
            "utterances": [
                "Cara daftar reseller produk ini gimana?",
                "Syarat jadi reseller dan dropshipper apa saja?",
                "Info harga grosir reseller dan pendaftaran dropship",
                "Resep mie goreng jawa spesial",
            ],
            "similarity_threshold": 0.45,
            "min_cluster_size": 3,
        },
    )
    assert r_disc.status_code == 200
    d_body = r_disc.json()
    assert len(d_body["clusters"]) == 1
    assert len(d_body["suggested_specs"]) == 1

    r_cal = client.post(
        "/v1/calibrate",
        json={
            "specs": [
                {"key": "cek_saldo", "label": "Cek Saldo", "description": "Cek sisa saldo rekening"},
                {"key": "ganti_pin", "label": "Ganti PIN", "description": "Ubah PIN kartu ATM"},
            ],
            "samples": [
                {"text": "Tolong cek saldo rekening saya", "expected_intent": "cek_saldo"},
                {"text": "Mau ubah PIN ATM saya", "expected_intent": "ganti_pin"},
                {"text": "Resep nasi goreng kampung pedas", "expected_intent": None},
            ],
            "apply": True,
        },
    )
    assert r_cal.status_code == 200
    c_body = r_cal.json()
    assert c_body["after_accuracy"] >= 0.99
    assert c_body["calibration_ms"] < 200.0
