from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from intentgraph import AUTH_NODE_KEY, IntentGraphOrchestrator, IntentSpec, OnnxIntentScorer

ROOT = Path(__file__).resolve().parents[1]

# Three complete 10-intent enterprise domains (each with 10 distinct intents + realistic bilingual phrasings + hard DAG rules)
DOMAINS: dict[str, dict[str, Any]] = {
    "banking": {
        "specs": [
            IntentSpec("blokir_kartu", "Blokir Kartu Darurat", "Blokir kartu debit atau kredit yang hilang atau dicuri", priority_tier=0, is_mutating=True),
            IntentSpec("komplain_transaksi", "Komplain Transaksi", "Keluhan transaksi gagal atau saldo terpotong tapi transfer tidak masuk", priority_tier=1),
            IntentSpec("cek_saldo", "Cek Saldo", "Cek sisa saldo rekening tabungan utama", priority_tier=2),
            IntentSpec("cek_mutasi", "Cek Mutasi", "Lihat riwayat mutasi transaksi rekening minggu ini", priority_tier=2),
            IntentSpec("transfer_dana", "Transfer Dana", "Kirim atau transfer uang ke rekening bank lain", priority_tier=2, depends_on=("cek_saldo",), requires_auth=True, is_mutating=True),
            IntentSpec("ganti_pin", "Ganti PIN", "Ubah PIN kartu ATM atau mobile banking", priority_tier=2, requires_auth=True, is_mutating=True),
            IntentSpec("cek_limit", "Cek Limit Kartu", "Tanya batas limit harian transaksi atau kartu kredit", priority_tier=2),
            IntentSpec("cek_kurs", "Cek Kurs Valas", "Tanya nilai tukar kurs mata uang asing USD ke Rupiah", priority_tier=3),
            IntentSpec("cek_promo", "Promo Cashback", "Tanya promo diskon atau cashback nasabah bulan ini", priority_tier=3),
            IntentSpec("lokasi_cabang", "Lokasi Cabang ATM", "Tanya alamat kantor cabang bank atau ATM terdekat", priority_tier=3),
        ],
        "utterances": {
            "blokir_kartu": [
                "Kartu debit saya baru saja hilang, tolong blokir kartu segera",
                "Tolong blokir kartu kredit saya karena ada transaksi mencurigakan",
            ],
            "komplain_transaksi": [
                "Transaksi kemarin gagal tapi saldo sudah terpotong, kecewa banget",
                "Transfer saya dari pagi tidak masuk padahal saldo berkurang, parah banget",
            ],
            "cek_saldo": [
                "Tolong cek sisa saldo rekening tabungan saya sekarang",
                "Berapa sisa saldo di rekening utama saya saat ini",
            ],
            "cek_mutasi": [
                "Minta lihat riwayat mutasi transaksi rekening minggu ini",
                "Tampilkan daftar mutasi keluar masuk rekening saya bulan ini",
            ],
            "transfer_dana": [
                "Mau transfer dana Rp 1.500.000 ke rekening BCA teman saya",
                "Tolong kirim uang Rp 2.000.000 ke rekening tujuan bank lain",
            ],
            "ganti_pin": [
                "Saya mau ganti PIN ATM dan mobile banking saya",
                "Bagaimana cara ubah PIN kartu debit saya sekarang",
            ],
            "cek_limit": [
                "Berapa batas limit harian transaksi kartu kredit saya",
                "Cek sisa limit transaksi kartu debit harian saya",
            ],
            "cek_kurs": [
                "Kurs nilai tukar mata uang USD ke Rupiah hari ini berapa",
                "Berapa kurs valas dollar Amerika hari ini",
            ],
            "cek_promo": [
                "Promo cashback dan diskon nasabah bulan ini apa saja",
                "Ada promo cashback kartu kredit yang berlaku bulan ini",
            ],
            "lokasi_cabang": [
                "Alamat kantor cabang bank atau ATM terdekat di Bandung dimana",
                "Lokasi cabang bank terdekat dari daerah Jakarta Selatan dimana",
            ],
        },
    },
    "ecommerce": {
        "specs": [
            IntentSpec("blokir_akun", "Blokir Akun Darurat", "Laporkan akun diretas atau minta blokir akun segera", priority_tier=0, is_mutating=True),
            IntentSpec("komplain", "Komplain Pesanan", "Keluhan barang rusak, kurang, atau salah kirim", priority_tier=1),
            IntentSpec("cek_resi", "Cek Resi Pengiriman", "Lacak posisi paket atau status pengiriman resi kurir", priority_tier=2),
            IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian barang atau refund dana", priority_tier=2, depends_on=("cek_resi",), is_mutating=True),
            IntentSpec("ganti_alamat", "Ganti Alamat", "Ubah alamat pengiriman rumah atau kantor di akun", priority_tier=2, requires_auth=True, is_mutating=True),
            IntentSpec("stok_ukuran", "Stok & Ukuran", "Tanya ketersediaan stok warna atau ukuran produk", priority_tier=2),
            IntentSpec("ubah_pembayaran", "Ubah Pembayaran", "Ganti metode pembayaran atau kartu kredit akun", priority_tier=2, requires_auth=True, is_mutating=True),
            IntentSpec("cek_promo", "Promo & Voucher", "Tanya kode voucher diskon atau promo member bulan ini", priority_tier=3),
            IntentSpec("jam_operasional", "Jam Operasional", "Tanya jam buka layanan atau toko offline", priority_tier=3),
            IntentSpec("hapus_akun", "Hapus Akun", "Permintaan penutupan atau penghapusan akun permanen", priority_tier=2, requires_auth=True, is_mutating=True),
        ],
        "utterances": {
            "blokir_akun": [
                "Akun belanja saya dibajak orang asing, blokir akun sekarang",
                "Ada login mencurigakan di akun saya, tolong blokir akun segera",
            ],
            "komplain": [
                "Barang kiriman kemarin pecah dan kurang satu, kecewa banget",
                "Pesanan saya salah kirim warna dan rusak parah, tolong komplain",
            ],
            "cek_resi": [
                "Tolong cek resi pengiriman JNE #8812 posisi paket dimana",
                "Lacak status pengiriman resi paket #9921 sudah sampai mana",
            ],
            "retur_refund": [
                "Saya ingin ajukan retur barang dan pengembalian dana refund",
                "Mau proses refund dana untuk pesanan saya yang bermasalah",
            ],
            "ganti_alamat": [
                "Tolong ubah alamat pengiriman rumah di akun saya ke Bandung",
                "Mau ganti alamat pengiriman paket ke kantor saya di Surabaya",
            ],
            "stok_ukuran": [
                "Cek ketersediaan stok jaket warna hitam ukuran XL masih ada",
                "Apakah stok sepatu lari ukuran 42 masih tersedia",
            ],
            "ubah_pembayaran": [
                "Saya mau ubah metode pembayaran kartu kredit di akun saya",
                "Ganti metode pembayaran default akun saya ke transfer bank",
            ],
            "cek_promo": [
                "Kode voucher diskon dan promo member bulan ini apa saja",
                "Ada promo potongan harga atau voucher gratis ongkir bulan ini",
            ],
            "jam_operasional": [
                "Jam operasional buka toko offline kalian sampai jam berapa",
                "Kapan jam buka layanan toko offline hari Minggu",
            ],
            "hapus_akun": [
                "Saya ingin minta penghapusan dan penutupan akun permanen",
                "Tolong proses tutup dan hapus akun saya secara permanen",
            ],
        },
    },
    "travel": {
        "specs": [
            IntentSpec("darurat_bandara", "Bantuan Darurat", "Bantuan darurat medis atau paspor hilang di bandara", priority_tier=0),
            IntentSpec("komplain_delay", "Komplain Delay", "Keluhan pesawat delay parah atau bagasi rusak", priority_tier=1),
            IntentSpec("cek_booking", "Cek Status Booking", "Cek status kode booking tiket pesawat atau jadwal terbang", priority_tier=2),
            IntentSpec("reschedule_refund", "Reschedule & Refund", "Ubah jadwal penerbangan reschedule atau ajukan refund tiket", priority_tier=2, depends_on=("cek_booking",), requires_auth=True, is_mutating=True),
            IntentSpec("bagasi_checkin", "Bagasi & Check-in", "Info kuota bagasi kabin atau cara web check-in kursi", priority_tier=2),
            IntentSpec("cari_tiket", "Cari Tiket", "Cari harga tiket pesawat rute kota tertentu", priority_tier=2),
            IntentSpec("pesan_hotel", "Pesan Hotel", "Booking kamar hotel dekat bandara atau pusat kota", priority_tier=2, is_mutating=True),
            IntentSpec("antar_jemput", "Antar Jemput Bandara", "Pesan layanan transportasi antar jemput airport shuttle", priority_tier=2, depends_on=("cek_booking",), is_mutating=True),
            IntentSpec("info_visa", "Syarat Visa", "Tanya persyaratan visa atau dokumen imigrasi negara tujuan", priority_tier=3),
            IntentSpec("cek_promo_tiket", "Promo Tiket", "Tanya diskon tiket pesawat atau penukaran poin miles", priority_tier=3),
        ],
        "utterances": {
            "darurat_bandara": [
                "Paspor saya hilang di bandara, butuh bantuan darurat segera",
                "Ada kondisi darurat medis di ruang tunggu bandara, butuh bantuan cepat",
            ],
            "komplain_delay": [
                "Pesawat saya delay 5 jam tanpa informasi jelas, sangat kecewa",
                "Bagasi saya rusak parah saat keluar pesawat, saya mau komplain",
            ],
            "cek_booking": [
                "Cek status kode booking tiket pesawat #X7K9PL jadwal keberangkatan",
                "Tolong cek status booking penerbangan #TR4421 apakah tepat waktu",
            ],
            "reschedule_refund": [
                "Saya mau ubah jadwal reschedule penerbangan ke hari Senin",
                "Tolong ajukan refund tiket penerbangan saya yang dibatalkan",
            ],
            "bagasi_checkin": [
                "Info kuota bagasi kabin dan cara web check-in pilih kursi",
                "Berapa batas berat bagasi kabin dan bagaimana cara web check-in",
            ],
            "cari_tiket": [
                "Cari harga tiket pesawat Jakarta ke Bali untuk besok pagi",
                "Berapa harga tiket penerbangan Surabaya ke Jakarta minggu depan",
            ],
            "pesan_hotel": [
                "Mau booking kamar hotel dekat bandara Bali untuk 2 malam",
                "Pesan kamar hotel di pusat kota Tokyo mulai besok",
            ],
            "antar_jemput": [
                "Pesan layanan transportasi antar jemput airport shuttle ke hotel",
                "Saya butuh mobil antar jemput bandara saat tiba nanti malam",
            ],
            "info_visa": [
                "Apa saja syarat visa dan dokumen imigrasi ke Jepang",
                "Bagaimana persyaratan visa turis ke negara tujuan Eropa",
            ],
            "cek_promo_tiket": [
                "Promo diskon tiket pesawat dan tukar poin miles bulan ini apa",
                "Ada diskon khusus tiket pesawat untuk member bulan ini",
            ],
        },
    },
}

CONNECTORS = [
    ". Selain itu, ",
    ", sama ",
    ". Lalu ",
    ". Oh ya, ",
    ". Abis itu ",
    ". Satu lagi, ",
]


def _compose_message(phrases: list[str], rng: random.Random, use_list: bool) -> str:
    if len(phrases) == 1:
        return phrases[0] + "."
    if use_list:
        return "\n".join(f"{i + 1}. {p}" for i, p in enumerate(phrases))
    parts = [phrases[0]]
    for p in phrases[1:]:
        parts.append(rng.choice(CONNECTORS) + p[0].lower() + p[1:])
    return "".join(parts) + "."


def _build_expected_constraints(chosen_keys: set[str], specs: list[IntentSpec]) -> list[tuple[str, str]]:
    spec_map = {s.key: s for s in specs}
    constraints: list[tuple[str, str]] = []
    for k in chosen_keys:
        sp = spec_map[k]
        if sp.requires_auth:
            constraints.append((AUTH_NODE_KEY, k))
        for dep in sp.depends_on:
            if dep in chosen_keys:
                constraints.append((dep, k))
    # Safety tier 0 must precede low-priority tier 3 (unless blocked by a dep, which tier 0 never is)
    tier0 = [k for k in chosen_keys if spec_map[k].priority_tier == 0]
    tier3 = [k for k in chosen_keys if spec_map[k].priority_tier == 3]
    for a in tier0:
        for b in tier3:
            constraints.append((a, b))
    return constraints


def _call_ollama_planner(model: str, text: str, specs: list[IntentSpec]) -> dict[str, Any]:
    t0 = time.perf_counter()
    rules = "\n".join(
        f'- "{s.key}": {s.label} — {s.description} '
        f'(priority_tier={s.priority_tier}, depends_on={list(s.depends_on)}, requires_auth={s.requires_auth})'
        for s in specs
    )
    sys_prompt = (
        "You are a multi-intent orchestrator. Extract ALL actionable intents from the user message.\n"
        "Rules:\n"
        "1. Include ONLY keys from Allowed Intents.\n"
        '2. If any selected intent has requires_auth=True, you MUST place "verify_identity" BEFORE it in ordered_intents.\n'
        "3. You MUST respect every depends_on prerequisite and place priority_tier=0 before priority_tier=3.\n"
        '4. Respond ONLY with valid JSON: {"ordered_intents": ["key1", "key2"]}.'
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 256},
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
            "parse_error": False,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }
    except Exception:
        return {
            "ordered_intents": [],
            "parse_error": True,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }


def _aggregate_level(trials: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = exact = 0
    dep_tot = dep_viol = 0
    lats = []
    for tr, out in zip(trials, outputs):
        lats.append(out["latency_ms"])
        ordered = out["ordered_intents"]
        pred = {x for x in ordered if x != AUTH_NODE_KEY}
        gold = set(tr["expected_intents"])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if pred == gold:
            exact += 1
        for a, b in tr["constraints"]:
            dep_tot += 1
            if a not in ordered or b not in ordered or ordered.index(a) >= ordered.index(b):
                dep_viol += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "trials": len(trials),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "micro_f1": round(f1, 4),
        "exact_set_pct": round(exact / max(1, len(trials)) * 100.0, 1),
        "dep_violations": f"{dep_viol}/{dep_tot}",
        "dep_violation_pct": round(dep_viol / max(1, dep_tot) * 100.0, 1) if dep_tot else 0.0,
        "p50_ms": round(float(np.percentile(lats, 50)), 2),
    }


def main() -> None:
    rng = random.Random(2026)
    scorer = OnnxIntentScorer(ROOT / "artifacts")
    orch = IntentGraphOrchestrator(scorer)
    for dom in DOMAINS.values():
        orch.plan("warmup", dom["specs"])

    # Build 100 trials (10 per K=1..10) across banking, ecommerce, travel
    domain_names = ["banking", "ecommerce", "travel"]
    scaling_100: dict[int, list[dict[str, Any]]] = {k: [] for k in range(1, 11)}
    for k in range(1, 11):
        for t_idx in range(10):
            dom_name = domain_names[t_idx % 3]
            dom = DOMAINS[dom_name]
            all_keys = [s.key for s in dom["specs"]]
            chosen = rng.sample(all_keys, k)
            use_list = (t_idx % 2 == 1) and k >= 4
            phrases = [rng.choice(dom["utterances"][ck]) for ck in chosen]
            msg = _compose_message(phrases, rng, use_list=use_list)
            scaling_100[k].append({
                "k": k,
                "domain": dom_name,
                "style": "list" if use_list else "prose",
                "text": msg,
                "expected_intents": chosen,
                "constraints": _build_expected_constraints(set(chosen), dom["specs"]),
            })

    results: dict[str, Any] = {
        "protocol": {
            "intentgraph_trials_per_k": 10,
            "intentgraph_total_trials": 100,
            "head_to_head_trials_per_k": 3,
            "head_to_head_total_trials": 30,
            "domains": domain_names,
            "k_range": list(range(1, 11)),
        },
        "intentgraph_100trial_curve": {},
        "head_to_head_by_k": {},
    }

    # Run each engine contiguously so Ollama loads each model into VRAM ONCE (zero swap overhead!)
    print("=== RUNNING K=1..10 SCALING DEGRADATION STUDY ===", flush=True)

    # 1. All 100 intentgraph trials (10 per K=1..10)
    ig_outs_by_k: dict[int, list[dict[str, Any]]] = {}
    for k in range(1, 11):
        outs = []
        for tr in scaling_100[k]:
            plan = orch.plan(tr["text"], DOMAINS[tr["domain"]]["specs"], auth_verified=False)
            outs.append({
                "ordered_intents": [n.intent_key for n in plan.ordered_plan],
                "latency_ms": plan.latency_ms,
            })
        ig_outs_by_k[k] = outs
        results["intentgraph_100trial_curve"][str(k)] = _aggregate_level(scaling_100[k], outs)
    print("Completed 100 intentgraph trials.", flush=True)

    # Reuse saved Ollama predictions on exact same seed=2026 trials if --reuse-ollama is passed
    import sys

    reuse_ollama = "--reuse-ollama" in sys.argv
    saved_path = ROOT / "benchmarks" / "scaling_k1_to_10_results.json"
    saved_h2h = json.loads(saved_path.read_text(encoding="utf-8"))["head_to_head_by_k"] if (reuse_ollama and saved_path.exists()) else None

    if saved_h2h is None:
        # 2. All 30 Ollama llama3.2:3b trials (1 VRAM load!)
        _call_ollama_planner("llama3.2:3b", "Cek saldo", DOMAINS["banking"]["specs"][:2])
        llama_by_k: dict[int, list[dict[str, Any]]] = {}
        for k in range(1, 11):
            llama_by_k[k] = [_call_ollama_planner("llama3.2:3b", tr["text"], DOMAINS[tr["domain"]]["specs"]) for tr in scaling_100[k][:3]]
        print("Completed 30 Ollama llama3.2:3b trials.", flush=True)

        # 3. All 30 Ollama qwen2.5:7b trials (1 VRAM load!)
        _call_ollama_planner("qwen2.5:7b", "Cek saldo", DOMAINS["banking"]["specs"][:2])
        qwen_by_k: dict[int, list[dict[str, Any]]] = {}
        for k in range(1, 11):
            qwen_by_k[k] = [_call_ollama_planner("qwen2.5:7b", tr["text"], DOMAINS[tr["domain"]]["specs"]) for tr in scaling_100[k][:3]]
        print("Completed 30 Ollama qwen2.5:7b trials.", flush=True)

    for k in range(1, 11):
        matched = scaling_100[k][:3]
        if saved_h2h is not None:
            row = {
                "intentgraph": _aggregate_level(matched, ig_outs_by_k[k][:3]),
                "llama3.2_3b": saved_h2h[str(k)]["llama3.2_3b"],
                "qwen2.5_7b": saved_h2h[str(k)]["qwen2.5_7b"],
            }
        else:
            row = {
                "intentgraph": _aggregate_level(matched, ig_outs_by_k[k][:3]),
                "llama3.2_3b": _aggregate_level(matched, llama_by_k[k]),
                "qwen2.5_7b": _aggregate_level(matched, qwen_by_k[k]),
            }
        results["head_to_head_by_k"][str(k)] = row
        print(
            f"K={k:2d} | IG(10-tr) F1={results['intentgraph_100trial_curve'][str(k)]['micro_f1']:.3f} exact={results['intentgraph_100trial_curve'][str(k)]['exact_set_pct']:5.1f}% viol={results['intentgraph_100trial_curve'][str(k)]['dep_violation_pct']:4.1f}% {results['intentgraph_100trial_curve'][str(k)]['p50_ms']:4.2f}ms"
            f" || H2H: IG F1={row['intentgraph']['micro_f1']:.3f} ({row['intentgraph']['dep_violation_pct']:4.1f}% viol, {row['intentgraph']['p50_ms']:4.2f}ms)"
            f" | Llama3B F1={row['llama3.2_3b']['micro_f1']:.3f} ({row['llama3.2_3b']['dep_violation_pct']:4.1f}% viol, {row['llama3.2_3b']['p50_ms']:6.0f}ms)"
            f" | Qwen7B F1={row['qwen2.5_7b']['micro_f1']:.3f} ({row['qwen2.5_7b']['dep_violation_pct']:4.1f}% viol, {row['qwen2.5_7b']['p50_ms']:6.0f}ms)",
            flush=True,
        )

    (ROOT / "benchmarks" / "scaling_k1_to_10_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\nSaved benchmarks/scaling_k1_to_10_results.json")


if __name__ == "__main__":
    main()
