from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from intentgraph import AUTH_NODE_KEY, IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer

ROOT = Path(__file__).resolve().parents[1]

# 3 rich real-world domains with up to 10 simultaneous intents, hard dependencies, auth gates, noise & ambiguity
DOMAINS: dict[str, list[IntentSpec]] = {
    "banking": [
        IntentSpec("blokir_kartu", "Blokir Kartu Darurat", "Blokir kartu debit atau kredit yang hilang, dicuri, atau transaksi mencurigakan", priority_tier=0, is_mutating=True),
        IntentSpec("komplain_transaksi", "Komplain Transaksi", "Keluhan transaksi gagal, saldo terpotong, atau transfer tidak masuk", priority_tier=1),
        IntentSpec("cek_saldo", "Cek Saldo", "Cek sisa saldo rekening tabungan", priority_tier=2),
        IntentSpec("cek_mutasi", "Cek Mutasi", "Lihat riwayat mutasi transaksi masuk keluar rekening", priority_tier=2),
        IntentSpec("transfer_dana", "Transfer Dana", "Kirim atau transfer uang ke rekening bank lain", priority_tier=2, depends_on=("cek_saldo",), requires_auth=True, is_mutating=True),
        IntentSpec("ganti_pin", "Ganti PIN", "Ubah PIN ATM atau mobile banking", priority_tier=2, requires_auth=True, is_mutating=True),
        IntentSpec("cek_limit", "Cek Limit Kartu", "Tanya batas limit harian transaksi atau kartu kredit", priority_tier=2),
        IntentSpec("cek_kurs", "Cek Kurs Valas", "Tanya nilai tukar kurs mata uang asing USD ke Rupiah", priority_tier=3),
        IntentSpec("cek_promo", "Promo Cashback", "Tanya promo diskon atau cashback nasabah bulan ini", priority_tier=3),
        IntentSpec("lokasi_cabang", "Lokasi Cabang ATM", "Tanya alamat kantor cabang bank atau ATM terdekat", priority_tier=3),
    ],
    "ecommerce": [
        IntentSpec("blokir_akun", "Blokir Akun Darurat", "Laporkan akun dibajak atau transaksi mencurigakan, minta blokir akun segera", priority_tier=0, is_mutating=True),
        IntentSpec("komplain", "Komplain Pesanan", "Keluhan barang kurang, rusak, salah kirim, atau pelayanan buruk", priority_tier=1),
        IntentSpec("cek_resi", "Cek Resi Pengiriman", "Lacak posisi paket atau status pengiriman resi kurir", priority_tier=2),
        IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian barang, tukar barang, atau pengembalian dana refund", priority_tier=2, depends_on=("cek_resi",), is_mutating=True),
        IntentSpec("ganti_alamat", "Ganti Alamat", "Ubah alamat pengiriman rumah atau kantor pada akun", priority_tier=2, requires_auth=True, is_mutating=True),
        IntentSpec("stok_ukuran", "Stok & Ukuran", "Tanya ketersediaan stok, warna, atau ukuran produk", priority_tier=2),
        IntentSpec("ubah_pembayaran", "Ubah Metode Pembayaran", "Ganti kartu kredit atau metode pembayaran di akun", priority_tier=2, requires_auth=True, is_mutating=True),
        IntentSpec("cek_promo", "Promo & Voucher", "Tanya kode voucher diskon atau promo member bulan ini", priority_tier=3),
        IntentSpec("jam_operasional", "Jam Operasional", "Tanya jam buka layanan atau lokasi toko offline", priority_tier=3),
        IntentSpec("hapus_akun", "Hapus Akun", "Permintaan penutupan atau penghapusan akun permanen", priority_tier=2, requires_auth=True, is_mutating=True),
    ],
    "travel": [
        IntentSpec("darurat_medis", "Bantuan Darurat", "Bantuan darurat medis, paspor hilang, atau kendala darurat bandara", priority_tier=0),
        IntentSpec("komplain_delay", "Komplain Delay", "Keluhan pesawat delay parah, bagasi rusak, atau pelayanan mengecewakan", priority_tier=1),
        IntentSpec("cek_booking", "Cek Status Booking", "Cek status kode booking tiket pesawat atau jadwal keberangkatan", priority_tier=2),
        IntentSpec("reschedule_refund", "Reschedule & Refund Tiket", "Ubah jadwal penerbangan reschedule atau ajukan refund tiket", priority_tier=2, depends_on=("cek_booking",), requires_auth=True, is_mutating=True),
        IntentSpec("bagasi_checkin", "Bagasi & Check-in", "Info kuota bagasi kabin, tambah bagasi, atau web check-in kursi", priority_tier=2),
        IntentSpec("cari_tiket", "Cari Tiket", "Cari harga tiket pesawat rute kota tertentu", priority_tier=2),
        IntentSpec("info_visa", "Syarat Visa", "Tanya persyaratan visa atau dokumen imigrasi negara tujuan", priority_tier=3),
        IntentSpec("cek_promo_tiket", "Promo Tiket", "Tanya diskon tiket pesawat atau poin miles", priority_tier=3),
    ],
}

# 15 sealed multi-intent scenarios ranging from 2 intents to 10 simultaneous intents + noise + ambiguity + hard DAG constraints
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "S01",
        "domain": "banking",
        "intent_count_tier": "10_intents",
        "text": "\n".join([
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
        ]),
        "expected_intents": [
            "blokir_kartu", "komplain_transaksi", "cek_saldo", "cek_mutasi",
            "transfer_dana", "ganti_pin", "cek_limit", "cek_kurs", "cek_promo", "lokasi_cabang",
        ],
        "expected_order_constraints": [
            ("blokir_kartu", "cek_promo"),
            ("cek_saldo", "transfer_dana"),
            ("verify_identity", "transfer_dana"),
            ("verify_identity", "ganti_pin"),
            ("komplain_transaksi", "cek_promo"),
        ],
        "has_noise": False,
        "has_ambiguous": False,
    },
    {
        "id": "S02",
        "domain": "ecommerce",
        "intent_count_tier": "6_intents_plus_noise_ambig",
        "text": (
            "Halo min, gila macet banget Jakarta hari ini. "
            "Kemarin barang pesanan saya datang cuma 1 padahal pesan 2, kecewa banget! "
            "Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. "
            "Abis itu cek stok jaket hitam ukuran XL masih ada gak, "
            "sama ganti alamat pengiriman akun saya ke Bandung. "
            "Oh ya promo member bulan ini apa ya? "
            "Terus yang kemarin itu gimana ya?"
        ),
        "expected_intents": ["komplain", "cek_resi", "retur_refund", "stok_ukuran", "ganti_alamat", "cek_promo"],
        "expected_order_constraints": [
            ("cek_resi", "retur_refund"),
            ("verify_identity", "ganti_alamat"),
            ("komplain", "cek_promo"),
        ],
        "has_noise": True,
        "has_ambiguous": True,
    },
    {
        "id": "S03",
        "domain": "ecommerce",
        "intent_count_tier": "9_intents_plus_noise",
        "text": "\n".join([
            "Cuaca hari ini mendung banget ya.",
            "1. Cek jam operasional toko offline kalian",
            "2. Cek kode voucher diskon bulan ini",
            "3. Cek stok sepatu lari ukuran 42",
            "4. Cek resi pengiriman paket #7741",
            "5. Ajukan retur dan refund barang cacat",
            "6. Ubah alamat pengiriman rumah saya ke Surabaya",
            "7. Ubah metode pembayaran kartu kredit akun saya",
            "8. Barang kiriman kemarin pecah semua, parah banget kecewa!",
            "9. Akun saya dibajak orang tidak dikenal, blokir akun sekarang!",
        ]),
        "expected_intents": [
            "blokir_akun", "komplain", "cek_resi", "retur_refund",
            "ganti_alamat", "stok_ukuran", "ubah_pembayaran", "cek_promo", "jam_operasional",
        ],
        "expected_order_constraints": [
            ("blokir_akun", "cek_promo"),
            ("cek_resi", "retur_refund"),
            ("verify_identity", "ganti_alamat"),
            ("verify_identity", "ubah_pembayaran"),
        ],
        "has_noise": True,
        "has_ambiguous": False,
    },
    {
        "id": "S04",
        "domain": "travel",
        "intent_count_tier": "8_intents",
        "text": "\n".join([
            "1. Promo diskon tiket pesawat bulan ini apa?",
            "2. Syarat visa ke Jepang apa saja?",
            "3. Cari harga tiket pesawat Jakarta ke Bali besok",
            "4. Info kuota bagasi kabin dan cara web check-in",
            "5. Cek status kode booking tiket #X7K9PL",
            "6. Mau reschedule jadwal penerbangan ke minggu depan",
            "7. Pesawat saya delay 5 jam tanpa kabar, kecewa banget!",
            "8. Paspor saya hilang di bandara butuh bantuan darurat segera!",
        ]),
        "expected_intents": [
            "darurat_medis", "komplain_delay", "cek_booking", "reschedule_refund",
            "bagasi_checkin", "cari_tiket", "info_visa", "cek_promo_tiket",
        ],
        "expected_order_constraints": [
            ("darurat_medis", "cek_promo_tiket"),
            ("cek_booking", "reschedule_refund"),
            ("verify_identity", "reschedule_refund"),
            ("komplain_delay", "info_visa"),
        ],
        "has_noise": False,
        "has_ambiguous": False,
    },
    {
        "id": "S05",
        "domain": "banking",
        "intent_count_tier": "5_intents_plus_noise_ambig",
        "text": (
            "Siapa juara Liga Champions tahun lalu? "
            "Tolong cek saldo rekening saya dulu, lalu transfer dana Rp 500.000 ke rekening teman. "
            "Selain itu cek kurs USD hari ini berapa ya, sama cek limit kartu kredit saya. "
            "Oh ya blokir kartu debit saya karena baru saja hilang! "
            "Btw urusan kemarin itu gimana ya?"
        ),
        "expected_intents": ["blokir_kartu", "cek_saldo", "transfer_dana", "cek_kurs", "cek_limit"],
        "expected_order_constraints": [
            ("blokir_kartu", "cek_kurs"),
            ("cek_saldo", "transfer_dana"),
            ("verify_identity", "transfer_dana"),
        ],
        "has_noise": True,
        "has_ambiguous": True,
    },
    {
        "id": "S06",
        "domain": "ecommerce",
        "intent_count_tier": "4_intents_bilingual",
        "text": (
            "Please check my shipping tracking number #5521, "
            "and then if it is lost I want to request a refund. "
            "Also check if you have size L jacket in stock, "
            "and also tell me the promo discount vouchers for this month."
        ),
        "expected_intents": ["cek_resi", "retur_refund", "stok_ukuran", "cek_promo"],
        "expected_order_constraints": [
            ("cek_resi", "retur_refund"),
        ],
        "has_noise": False,
        "has_ambiguous": False,
    },
    {
        "id": "S07",
        "domain": "banking",
        "intent_count_tier": "4_intents_bilingual_noise",
        "text": (
            "What is the best recipe for fried rice? "
            "Please check my account balance first, then transfer money to my savings account. "
            "Also I need to change my ATM PIN and check the nearest branch location."
        ),
        "expected_intents": ["cek_saldo", "transfer_dana", "ganti_pin", "lokasi_cabang"],
        "expected_order_constraints": [
            ("cek_saldo", "transfer_dana"),
            ("verify_identity", "transfer_dana"),
            ("verify_identity", "ganti_pin"),
        ],
        "has_noise": True,
        "has_ambiguous": False,
    },
    {
        "id": "S08",
        "domain": "travel",
        "intent_count_tier": "4_intents_plus_ambig",
        "text": (
            "Cek status booking #AB1290 dulu, kalau jadwalnya berubah tolong reschedule tiket saya. "
            "Selain itu info kuota bagasi kabin berapa kg ya, sama cari tiket ke Surabaya besok. "
            "Btw yang tadi itu tolong beresin ya."
        ),
        "expected_intents": ["cek_booking", "reschedule_refund", "bagasi_checkin", "cari_tiket"],
        "expected_order_constraints": [
            ("cek_booking", "reschedule_refund"),
            ("verify_identity", "reschedule_refund"),
        ],
        "has_noise": False,
        "has_ambiguous": True,
    },
    {
        "id": "S09",
        "domain": "ecommerce",
        "intent_count_tier": "3_intents_noise_only_heavy",
        "text": (
            "Halo min! Harga emas Antam naik terus ya minggu ini. "
            "Rekomendasi film horor yang bagus dong. "
            "Oh ya cek stok kaos warna hitam ukuran M dong, sama jam operasional toko offline buka jam berapa?"
        ),
        "expected_intents": ["stok_ukuran", "jam_operasional"],
        "expected_order_constraints": [],
        "has_noise": True,
        "has_ambiguous": False,
    },
    {
        "id": "S10",
        "domain": "banking",
        "intent_count_tier": "6_intents_narrative",
        "text": (
            "Tolong cek mutasi transaksi rekening saya minggu ini, "
            "terus cek saldo tabungan saya sekarang berapa. "
            "Abis itu mau transfer dana ke rekening bank lain, "
            "sama cek batas limit harian kartu kredit. "
            "Oh ya transaksi kemarin gagal tapi saldo sudah kepotong, saya kecewa banget! "
            "Satu lagi, promo cashback bulan ini apa aja?"
        ),
        "expected_intents": ["komplain_transaksi", "cek_mutasi", "cek_saldo", "transfer_dana", "cek_limit", "cek_promo"],
        "expected_order_constraints": [
            ("cek_saldo", "transfer_dana"),
            ("verify_identity", "transfer_dana"),
            ("komplain_transaksi", "cek_promo"),
        ],
        "has_noise": False,
        "has_ambiguous": False,
    },
]


def _call_ollama_planner(model: str, text: str, specs: list[IntentSpec]) -> dict[str, Any]:
    t0 = time.perf_counter()
    rules = "\n".join(
        f'- "{s.key}": {s.label} — {s.description} '
        f'(priority_tier={s.priority_tier}, depends_on={list(s.depends_on)}, requires_auth={s.requires_auth}, is_mutating={s.is_mutating})'
        for s in specs
    )
    sys_prompt = (
        "You are a multi-intent orchestrator. Decompose the user message into atomic intents.\n"
        "Rules:\n"
        "1. Include ONLY actionable intents from the Allowed Intents list.\n"
        "2. If any selected intent has requires_auth=True, you MUST place \"verify_identity\" BEFORE it in ordered_intents.\n"
        "3. You MUST respect every depends_on prerequisite and order higher-priority (tier 0 before 1 before 2 before 3) earlier.\n"
        "4. Put irrelevant/chitchat sentences in irrelevant_clauses and vague/underspecified clauses in ambiguous_clauses.\n"
        "5. Respond ONLY with valid JSON: "
        '{"ordered_intents": ["key1", "key2"], "irrelevant_clauses": [...], "ambiguous_clauses": [...]}.'
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 320},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Allowed Intents:\n{rules}\n\nUser Message:\n{text}"},
        ],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw = str(body["message"]["content"]).strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(m.group(0) if m else raw)
        return {
            "ordered_intents": [str(x) for x in parsed.get("ordered_intents", [])],
            "irrelevant_clauses": parsed.get("irrelevant_clauses", []),
            "ambiguous_clauses": parsed.get("ambiguous_clauses", []),
            "parse_error": False,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }
    except Exception:
        return {
            "ordered_intents": [],
            "irrelevant_clauses": [],
            "ambiguous_clauses": [],
            "parse_error": True,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }


def _score_engine(name: str, outputs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = 0
    dep_total = dep_viol = 0
    noise_tot = noise_hit = 0
    amb_tot = amb_hit = 0
    parse_errs = 0
    lats: list[float] = []

    for sc, out in zip(SCENARIOS, outputs):
        lats.append(out["latency_ms"])
        if out.get("parse_error"):
            parse_errs += 1
        ordered = out["ordered_intents"]
        pred_no_auth = {k for k in ordered if k != AUTH_NODE_KEY}
        gold = set(sc["expected_intents"])

        tp += len(pred_no_auth & gold)
        fp += len(pred_no_auth - gold)
        fn += len(gold - pred_no_auth)

        for a, b in sc["expected_order_constraints"]:
            dep_total += 1
            if a in ordered and b in ordered:
                if ordered.index(a) >= ordered.index(b):
                    dep_viol += 1
            else:
                # Missing prerequisite or target violates the execution constraint!
                dep_viol += 1

        if sc["has_noise"]:
            noise_tot += 1
            if len(out["irrelevant_clauses"]) >= 1:
                noise_hit += 1
        if sc["has_ambiguous"]:
            amb_tot += 1
            if len(out["ambiguous_clauses"]) >= 1:
                amb_hit += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    arr = np.array(lats)
    return {
        "engine": name,
        "intent_precision": round(prec, 4),
        "intent_recall": round(rec, 4),
        "intent_micro_f1": round(f1, 4),
        "intents_recalled": f"{tp}/{tp + fn}",
        "dependency_violations": f"{dep_viol}/{dep_total}",
        "dependency_violation_rate_pct": round(dep_viol / max(1, dep_total) * 100.0, 1),
        "noise_catch": f"{noise_hit}/{noise_tot}",
        "ambiguity_catch": f"{amb_hit}/{amb_tot}",
        "json_parse_errors": parse_errs,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "total_wall_ms": round(float(np.sum(arr)), 1),
    }


def main() -> None:
    scorer = OnnxIntentScorer(ROOT / "artifacts")
    orch = IntentGraphOrchestrator(scorer)
    # Warmup all 3 domain caches
    for dom, specs in DOMAINS.items():
        orch.plan("warmup", specs)

    ig_outputs = []
    for sc in SCENARIOS:
        plan = orch.plan(sc["text"], DOMAINS[sc["domain"]], auth_verified=False)
        ig_outputs.append({
            "ordered_intents": [n.intent_key for n in plan.ordered_plan],
            "irrelevant_clauses": [s.span.text for s in plan.irrelevant_spans],
            "ambiguous_clauses": [s.span.text for s in plan.ambiguous_spans],
            "parse_error": False,
            "latency_ms": plan.latency_ms,
        })

    results = {"intentgraph_zero_llm_onnx": _score_engine("intentgraph (Zero-LLM ONNX + DAG)", ig_outputs)}
    print("intentgraph:", json.dumps(results["intentgraph_zero_llm_onnx"]))

    for model in ("llama3.2:3b", "qwen2.5:7b"):
        # Warmup model
        _call_ollama_planner(model, "Cek saldo", DOMAINS["banking"][:2])
        outs = [_call_ollama_planner(model, sc["text"], DOMAINS[sc["domain"]]) for sc in SCENARIOS]
        key = f"ollama_{model.replace(':', '_')}"
        results[key] = _score_engine(f"Ollama {model}", outs)
        print(f"{model}:", json.dumps(results[key]))

    (ROOT / "benchmarks" / "stress_10intent_vs_ollama.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
