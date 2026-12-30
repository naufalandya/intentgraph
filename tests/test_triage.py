from __future__ import annotations

from intentgraph import (
    ClauseScore,
    ClauseSpan,
    DiscourseRelation,
    FourWayTriageEngine,
    IntentSpec,
    TriageBucket,
    TriageConfig,
)


def _sample_specs() -> dict[str, IntentSpec]:
    specs = [
        IntentSpec("cek_resi", "Cek Resi", "Lacak status paket", required_slots=("order_id",)),
        IntentSpec("retur_refund", "Retur & Refund", "Ajukan pengembalian barang atau refund", required_slots=("order_id",)),
        IntentSpec("stok_ukuran", "Stok & Ukuran", "Tanya ketersediaan stok atau ukuran produk"),
    ]
    return {s.key: s for s in specs}


def test_triage_greeting_marked_irrelevant() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21))
    span = ClauseSpan(0, "Halo min!", 0, 9, DiscourseRelation.ROOT)
    sc = ClauseScore("cek_resi", "stok_ukuran", 0.05, 0.04, 0.01, 0.10, "neutral", 0.9, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.IRRELEVANT
    assert res.reason == "greeting_or_filler"
    assert res.needs_llm_fallback is False


def test_triage_deictic_underspecified_marked_ambiguous() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21))
    span = ClauseSpan(0, "Terus yang kemarin itu gimana ya?", 0, 33, DiscourseRelation.PARALLEL)
    sc = ClauseScore("cek_resi", "retur_refund", 0.19, 0.17, 0.02, 0.35, "neutral", 0.8, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.AMBIGUOUS
    assert res.reason == "deictic_underspecified_intent"
    assert res.needs_llm_fallback is True
    assert res.clarification_prompt is not None


def test_triage_competing_intents_margin_collapse_marked_ambiguous() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21, ambiguity_margin=0.06, clear_confidence=0.72))
    span = ClauseSpan(0, "Paket saya bermasalah tolong diurus", 0, 35, DiscourseRelation.ROOT)
    sc = ClauseScore("cek_resi", "retur_refund", 0.28, 0.26, 0.02, 0.58, "negative", 0.85, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.AMBIGUOUS
    assert res.candidate_intents == ("cek_resi", "retur_refund")
    assert res.needs_llm_fallback is True
    assert res.clarification_prompt is not None


def test_triage_ood_noise_rejected_as_irrelevant() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21))
    span = ClauseSpan(0, "Gila panas banget Jakarta hari ini", 0, 34, DiscourseRelation.ROOT)
    sc = ClauseScore("stok_ukuran", "cek_resi", 0.08, 0.06, 0.02, 0.09, "negative", 0.6, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.IRRELEVANT
    assert res.needs_llm_fallback is False


def test_triage_actionable_tracks_missing_required_slots() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21))
    span = ClauseSpan(0, "Tolong cek resi paket saya dong", 0, 31, DiscourseRelation.ROOT)
    sc = ClauseScore("cek_resi", "retur_refund", 0.42, 0.12, 0.30, 0.91, "neutral", 0.9, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.ACTIONABLE
    assert res.intent_key == "cek_resi"
    assert res.missing_slots == ("order_id",)
    assert res.clarification_prompt is not None


def test_triage_control_cancel_identifies_target_intent() -> None:
    eng = FourWayTriageEngine(TriageConfig(min_cosine_floor=0.21))
    span = ClauseSpan(0, "Eh gak jadi refund ya", 0, 21, DiscourseRelation.CONTROL_CANCEL)
    sc = ClauseScore("retur_refund", "cek_resi", 0.45, 0.11, 0.34, 0.92, "neutral", 0.9, {})
    res = eng.triage(span, sc, _sample_specs())
    assert res.bucket == TriageBucket.CONTROL
    assert res.intent_key == "retur_refund"
    assert res.needs_llm_fallback is False
