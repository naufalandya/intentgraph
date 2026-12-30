from __future__ import annotations

import pytest

from intentgraph import DiscourseClauseDecomposer, DiscourseRelation, extract_slots


@pytest.fixture
def decomposer() -> DiscourseClauseDecomposer:
    return DiscourseClauseDecomposer()


def test_preserves_decimals_and_abbreviations_without_false_splits(decomposer: DiscourseClauseDecomposer) -> None:
    spans = decomposer.decompose("Apakah laptop 16.5 inch ini harganya Rp. 15.500.000 untuk order No. 4491?")
    assert len(spans) == 1
    assert "16.5" in spans[0].text
    assert spans[0].extracted_slots.get("order_id") == "4491"


def test_splits_indonesian_sequential_and_conditional_markers(decomposer: DiscourseClauseDecomposer) -> None:
    text = "Tolong cek resi JNE #8812 dulu, kalau emang hilang sekalian ajuin refund. Abis itu cek stok jaket ukuran XL."
    spans = decomposer.decompose(text)
    assert len(spans) == 3
    assert spans[0].relation == DiscourseRelation.ROOT
    assert spans[0].extracted_slots.get("order_id") == "8812"
    assert spans[1].relation == DiscourseRelation.CONDITIONAL
    assert spans[1].condition_text is not None and "hilang" in spans[1].condition_text.lower()
    assert "refund" in spans[1].text.lower()
    assert spans[2].relation == DiscourseRelation.SEQUENTIAL
    assert spans[2].extracted_slots.get("size") == "XL"


def test_splits_ten_numbered_intents_preserving_explicit_ranks(decomposer: DiscourseClauseDecomposer) -> None:
    text = "\n".join([
        "1. Cek saldo rekening utama",
        "2. Cek mutasi transaksi minggu ini",
        "3. Blokir kartu debit yang hilang",
        "4. Ganti alamat email akun ke budi@example.com",
        "5. Cek limit kartu kredit",
        "6. Ajukan kenaikan limit",
        "7. Cek kurs dollar hari ini",
        "8. Cek promo cashback bulan ini",
        "9. Download rekening koran PDF",
        "10. Hubungkan ke CS manusia",
    ])
    spans = decomposer.decompose(text)
    assert len(spans) == 10
    assert [s.explicit_priority_rank for s in spans] == list(range(1, 11))
    assert spans[3].extracted_slots.get("email") == "budi@example.com"


def test_detects_control_cancel_and_prioritize_markers(decomposer: DiscourseClauseDecomposer) -> None:
    spans = decomposer.decompose("Eh gak jadi refund ya. Yang paling penting blokir kartu dulu.")
    assert len(spans) == 2
    assert spans[0].relation == DiscourseRelation.CONTROL_CANCEL
    assert spans[1].relation == DiscourseRelation.CONTROL_PRIORITIZE
    assert spans[1].explicit_priority_rank == 0


def test_splits_english_mixsnips_compound_utterance(decomposer: DiscourseClauseDecomposer) -> None:
    text = "add the song to the gaming playlist and then play jazz music and also what is the weather in Tokyo"
    spans = decomposer.decompose(text)
    assert len(spans) == 3
    assert spans[1].relation == DiscourseRelation.SEQUENTIAL
    assert spans[2].relation == DiscourseRelation.PARALLEL
    assert spans[2].extracted_slots.get("city") == "Tokyo"


@pytest.mark.parametrize(
    ("text", "expected_slot", "expected_val"),
    [
        ("Tolong cek order #ORD9912 ya", "order_id", "ORD9912"),
        ("Kirim invoice ke finance@acme.co.id", "email", "finance@acme.co.id"),
        ("Hubungi saya di 081234567890", "phone", "081234567890"),
        ("Mau jaket ukuran XXL", "size", "XXL"),
        ("Reservasi meja buat 6 orang besok", "party_size", "6"),
        ("Kirim paket ke Bandung", "city", "Bandung"),
    ],
)
def test_deterministic_slot_extraction(text: str, expected_slot: str, expected_val: str) -> None:
    slots = extract_slots(text)
    assert slots.get(expected_slot) == expected_val
