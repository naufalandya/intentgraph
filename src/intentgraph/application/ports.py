from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from intentgraph.domain.models import ClauseScore, IntentSpec, TriagedSpan


class IntentScorer(Protocol):
    """Port for scoring a batch of atomic clauses against arbitrary runtime IntentSpecs."""

    @property
    def min_cosine_floor(self) -> float: ...

    def score_batch(self, clauses: list[str], specs: list[IntentSpec]) -> list[ClauseScore]: ...


@dataclass(frozen=True)
class DisambiguationResult:
    """Validated Stage-2 LLM disambiguation decision for an AMBIGUOUS clause."""

    intent_key: str | None  # None means still ambiguous / irrelevant
    confidence: float
    clarification_prompt: str | None = None
    provider: str = "llm_disambiguator"


class LLMDisambiguator(Protocol):
    """Optional Stage-2 fallback invoked ONLY on clauses triaged as AMBIGUOUS."""

    def disambiguate(
        self,
        triaged: TriagedSpan,
        specs: list[IntentSpec],
        full_utterance: str,
    ) -> DisambiguationResult: ...
