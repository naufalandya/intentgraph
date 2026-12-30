from __future__ import annotations

import re
from dataclasses import dataclass

from intentgraph.domain.models import (
    ClauseScore,
    ClauseSpan,
    DiscourseRelation,
    IntentSpec,
    TriageBucket,
    TriagedSpan,
)

# Deictic / underspecified bilingual expressions ("niatnya gajelas") lacking concrete referents
_VAGUE_DEICTIC_RE = re.compile(
    r"""
    \b(?:
        yang\s+kemarin|yg\s+kemarin|yang\s+tadi|yg\s+tadi|yang\s+itu|yg\s+itu
        |urusan\s+(?:kemarin|tadi|itu)|masalah\s+(?:kemarin|tadi|itu)
        |kelanjutannya|gimana\s+(?:ya|nih|tuh|dong|kemarin|tadi)\??
        |tolong\s+beresin\s+(?:itu|aja|dong)|urusin\s+(?:itu|yang\s+tadi)
        |that\s+thing|that\s+issue|from\s+yesterday|from\s+earlier|what\s+about\s+that
        |handle\s+that|fix\s+that|do\s+the\s+usual|same\s+as\s+before
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Pure greeting / filler phrases (1-3 tokens, e.g. "Halo min!", "Selamat pagi kak") with zero actionable intent
_FILLER_GREETING_RE = re.compile(
    r"^(?:(?:halo|hallo|hai|hi|hello|hey|permisi|selamat\s+(?:pagi|siang|sore|malam)|good\s+(?:morning|afternoon|evening)|min|admin|kak|kakak|gan|bro|sis|assalamualaikum)[\s,!?.]*){1,3}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TriageConfig:
    """Calibrated thresholds for 4-way clause triage (Actionable vs Ambiguous vs Irrelevant vs Control)."""

    min_cosine_floor: float = 0.2121
    actionable_confidence: float = 0.50
    ambiguity_margin: float = 0.055
    clear_confidence: float = 0.72
    borderline_ood_band: float = 0.045  # spans within [floor - band, floor) with vague signals -> ambiguous vs irrelevant


class FourWayTriageEngine:
    """Classifies every decomposed clause into ACTIONABLE, AMBIGUOUS, IRRELEVANT, or CONTROL.

    Ambiguity is detected via three grounded structural signals:
    1. Deictic underspecification (vague anaphora like 'yang kemarin itu gimana ya?' with no concrete entity).
    2. Competing-intent margin collapse (in-domain cosine but top-2 intents nearly tied).
    3. Missing required slots declared on the matched `IntentSpec`.
    """

    def __init__(self, config: TriageConfig | None = None) -> None:
        self.config = config or TriageConfig()

    def triage(
        self,
        span: ClauseSpan,
        score: ClauseScore,
        specs_by_key: dict[str, IntentSpec],
        known_slots: dict[str, str] | None = None,
    ) -> TriagedSpan:
        cfg = self.config
        merged_slots = {**(known_slots or {}), **span.extracted_slots}

        # 1. Explicit control mutations (cancel / reprioritize)
        if span.relation in {DiscourseRelation.CONTROL_CANCEL, DiscourseRelation.CONTROL_PRIORITIZE}:
            target = score.best_key if score.best_cosine >= (cfg.min_cosine_floor * 0.75) else None
            return TriagedSpan(
                span=span,
                bucket=TriageBucket.CONTROL,
                intent_key=target,
                confidence=score.confidence,
                best_cosine=score.best_cosine,
                margin=score.margin,
                sentiment=score.sentiment,
                sentiment_confidence=score.sentiment_confidence,
                reason=f"discourse_control:{span.relation.value}",
                candidate_intents=(target,) if target else (),
                needs_llm_fallback=target is None,
            )

        # 2. Pure greetings / standalone filler -> IRRELEVANT noise
        if _FILLER_GREETING_RE.match(span.text.strip()):
            return TriagedSpan(
                span=span,
                bucket=TriageBucket.IRRELEVANT,
                intent_key=None,
                confidence=0.0,
                best_cosine=score.best_cosine,
                margin=score.margin,
                sentiment=score.sentiment,
                sentiment_confidence=score.sentiment_confidence,
                reason="greeting_or_filler",
                needs_llm_fallback=False,
            )

        # 3. Deictic underspecification ("niatnya gajelas": vague pronoun + no concrete entity/slot + weak match)
        is_vague_deictic = bool(_VAGUE_DEICTIC_RE.search(span.text))
        if is_vague_deictic and not span.extracted_slots and score.best_cosine < 0.34:
            candidates = tuple(k for k in (score.best_key, score.second_key) if k)
            return TriagedSpan(
                span=span,
                bucket=TriageBucket.AMBIGUOUS,
                intent_key=None,
                confidence=score.confidence,
                best_cosine=score.best_cosine,
                margin=score.margin,
                sentiment=score.sentiment,
                sentiment_confidence=score.sentiment_confidence,
                reason="deictic_underspecified_intent",
                candidate_intents=candidates,
                needs_llm_fallback=True,
                clarification_prompt=f"Maksud dari '{span.text}' mengacu pada permintaan yang mana?",
            )

        # 4. Out-of-domain / Irrelevant noise
        # A margin escape hatch only applies very close to the floor (>= 90% of floor);
        # deeper OOD queries must never slip through just because runner-up cosine is near zero/negative.
        if score.best_cosine < cfg.min_cosine_floor and (
            score.best_cosine < (cfg.min_cosine_floor * 0.90) or score.margin < 0.14
        ):
            # Near-boundary borderline spans can optionally flag LLM fallback without polluting the DAG
            near_boundary = score.best_cosine >= (cfg.min_cosine_floor - cfg.borderline_ood_band)
            return TriagedSpan(
                span=span,
                bucket=TriageBucket.IRRELEVANT,
                intent_key=None,
                confidence=score.confidence,
                best_cosine=score.best_cosine,
                margin=score.margin,
                sentiment=score.sentiment,
                sentiment_confidence=score.sentiment_confidence,
                reason=f"out_of_domain(cos={score.best_cosine:.3f}<{cfg.min_cosine_floor:.3f})",
                needs_llm_fallback=near_boundary,
            )

        # 5. Competing-intent margin collapse (two intents nearly tied & confidence below clear bar)
        # Exception: if the clause supplies an explicit operational slot (e.g. #8812) AND matches key/label tokens
        # of the top intent (e.g. 'cek resi' / 'tracking'), it carries concrete disambiguating evidence.
        best_spec = specs_by_key.get(score.best_key)
        has_slot_evidence = bool(
            span.extracted_slots
            and best_spec is not None
            and (
                any(s in span.extracted_slots for s in best_spec.required_slots)
                or any(tok in span.text.lower() for tok in best_spec.key.lower().split("_") if len(tok) >= 4)
            )
        )
        if (
            len(specs_by_key) > 1
            and score.second_key is not None
            and score.margin < cfg.ambiguity_margin
            and score.confidence < cfg.clear_confidence
            and not has_slot_evidence
        ):
            lbl1 = specs_by_key[score.best_key].label or score.best_key
            lbl2 = specs_by_key[score.second_key].label or score.second_key
            return TriagedSpan(
                span=span,
                bucket=TriageBucket.AMBIGUOUS,
                intent_key=score.best_key,
                confidence=score.confidence,
                best_cosine=score.best_cosine,
                margin=score.margin,
                sentiment=score.sentiment,
                sentiment_confidence=score.sentiment_confidence,
                reason=f"competing_intents(margin={score.margin:.3f}<{cfg.ambiguity_margin:.3f})",
                candidate_intents=(score.best_key, score.second_key),
                needs_llm_fallback=True,
                clarification_prompt=f"Untuk '{span.text}', apakah maksudnya '{lbl1}' atau '{lbl2}'?",
            )

        # 6. Actionable intent (check required slots)
        spec = specs_by_key.get(score.best_key)
        missing: tuple[str, ...] = ()
        clarify: str | None = None
        if spec and spec.required_slots:
            missing = tuple(s for s in spec.required_slots if s not in merged_slots)
            if missing:
                clarify = f"Untuk memproses '{spec.label or spec.key}', mohon lengkapi: {', '.join(missing)}."

        needs_fallback = score.confidence < cfg.clear_confidence or (len(specs_by_key) > 1 and score.margin < 0.08)
        return TriagedSpan(
            span=span,
            bucket=TriageBucket.ACTIONABLE,
            intent_key=score.best_key,
            confidence=score.confidence,
            best_cosine=score.best_cosine,
            margin=score.margin,
            sentiment=score.sentiment,
            sentiment_confidence=score.sentiment_confidence,
            reason="clear_actionable_intent" if not missing else f"missing_required_slots:{','.join(missing)}",
            candidate_intents=(score.best_key,),
            missing_slots=missing,
            needs_llm_fallback=needs_fallback,
            clarification_prompt=clarify,
        )
