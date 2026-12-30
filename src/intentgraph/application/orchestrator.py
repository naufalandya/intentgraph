from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from intentgraph.application.ports import IntentScorer, LLMDisambiguator
from intentgraph.domain.dag_scheduler import AUTH_NODE_KEY, PriorityDAGScheduler
from intentgraph.domain.decomposer import DiscourseClauseDecomposer, extract_slots
from intentgraph.domain.models import (
    DependencyEdge,
    DependencyType,
    DiscourseRelation,
    IntentSpec,
    IntentStatus,
    OrchestrationPlan,
    TrackedIntent,
    TriageBucket,
    TriagedSpan,
)
from intentgraph.domain.triage import FourWayTriageEngine, TriageConfig


@dataclass
class OrchestratorTelemetry:
    total_turns: int = 0
    total_clauses: int = 0
    actionable_clauses: int = 0
    ambiguous_clauses: int = 0
    irrelevant_clauses: int = 0
    control_clauses: int = 0
    llm_disambiguations: int = 0
    llm_errors: int = 0

    @property
    def llm_avoided_pct(self) -> float:
        if self.total_clauses == 0:
            return 100.0
        return round((1.0 - self.llm_disambiguations / self.total_clauses) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_turns": self.total_turns,
            "total_clauses": self.total_clauses,
            "actionable_clauses": self.actionable_clauses,
            "ambiguous_clauses": self.ambiguous_clauses,
            "irrelevant_clauses": self.irrelevant_clauses,
            "control_clauses": self.control_clauses,
            "llm_disambiguations": self.llm_disambiguations,
            "llm_errors": self.llm_errors,
            "llm_avoided_pct": self.llm_avoided_pct,
        }


@dataclass
class SessionState:
    """Persistent multi-turn dialogue state tracking intents, shared slots, dependencies, and auth."""

    session_id: str
    turn: int = 0
    auth_verified: bool = False
    shared_slots: dict[str, str] = field(default_factory=dict)
    nodes: dict[str, TrackedIntent] = field(default_factory=dict)
    discourse_edges: list[DependencyEdge] = field(default_factory=list)
    mention_counter: int = 0
    specs_by_key: dict[str, IntentSpec] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn": self.turn,
            "auth_verified": self.auth_verified,
            "shared_slots": dict(self.shared_slots),
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "discourse_edges": [e.to_dict() for e in self.discourse_edges],
        }


class IntentGraphOrchestrator:
    """Sub-5ms Zero-LLM Multi-Intent Decomposer, 4-Way Triage, Priority DAG Scheduler & Stateful Tracker.

    Accepts messy single-turn or multi-turn bilingual inputs containing 1..15+ intents mixed with
    irrelevant noise, vague/ambiguous clauses, conditional dependencies, and mid-stream cancellations.
    """

    def __init__(
        self,
        scorer: IntentScorer,
        *,
        decomposer: DiscourseClauseDecomposer | None = None,
        triage_engine: FourWayTriageEngine | None = None,
        scheduler: PriorityDAGScheduler | None = None,
        disambiguator: LLMDisambiguator | None = None,
    ) -> None:
        self.scorer = scorer
        self.decomposer = decomposer or DiscourseClauseDecomposer()
        self.triage_engine = triage_engine or FourWayTriageEngine(
            TriageConfig(min_cosine_floor=scorer.min_cosine_floor)
        )
        self.scheduler = scheduler or PriorityDAGScheduler()
        self.disambiguator = disambiguator
        self.sessions: dict[str, SessionState] = {}
        self.telemetry = OrchestratorTelemetry()

    def _normalize_specs(self, specs: list[IntentSpec | dict[str, Any]]) -> list[IntentSpec]:
        return [s if isinstance(s, IntentSpec) else IntentSpec.from_dict(s) for s in specs]

    def plan(
        self,
        text: str,
        specs: list[IntentSpec | dict[str, Any]],
        *,
        auth_verified: bool = False,
        initial_slots: dict[str, str] | None = None,
    ) -> OrchestrationPlan:
        """Stateless single-turn planning: decompose, triage, build DAG, and return ordered execution plan."""
        ephemeral = SessionState(
            session_id="stateless",
            auth_verified=auth_verified,
            shared_slots=dict(initial_slots or {}),
        )
        return self._process_turn(ephemeral, text, self._normalize_specs(specs), persist_session=False)

    def ingest_turn(
        self,
        session_id: str,
        text: str,
        specs: list[IntentSpec | dict[str, Any]],
        *,
        auth_verified: bool | None = None,
        extra_slots: dict[str, str] | None = None,
    ) -> OrchestrationPlan:
        """Stateful multi-turn ingestion: merges new intents, propagates slots, handles cancels/reprioritizations."""
        session = self.sessions.get(session_id)
        if session is None:
            session = SessionState(session_id=session_id)
            self.sessions[session_id] = session
        if auth_verified is not None:
            session.auth_verified = auth_verified
        if extra_slots:
            session.shared_slots.update(extra_slots)
        return self._process_turn(session, text, self._normalize_specs(specs), persist_session=True)

    def mark_completed(
        self,
        session_id: str,
        intent_key: str,
        *,
        result_summary: str | None = None,
        produced_slots: dict[str, str] | None = None,
    ) -> OrchestrationPlan:
        """Mark an intent completed, propagate any output slots, and recompute remaining execution waves."""
        t0 = time.perf_counter()
        session = self._require_session(session_id)
        node = session.nodes.get(intent_key)
        if node is None:
            raise KeyError(f"Intent '{intent_key}' not found in session '{session_id}'")

        node.status = IntentStatus.COMPLETED
        node.result_summary = result_summary
        node.turn_updated = session.turn
        if intent_key == AUTH_NODE_KEY:
            session.auth_verified = True
        if produced_slots:
            session.shared_slots.update(produced_slots)
            self._propagate_slots(session)

        sched = self.scheduler.schedule(
            session.nodes,
            session.specs_by_key,
            session.discourse_edges,
            auth_verified=session.auth_verified,
        )
        return OrchestrationPlan(
            session_id=session.session_id,
            turn=session.turn,
            raw_text="",
            ordered_plan=sched.ordered_plan,
            execution_waves=sched.execution_waves,
            edges=sched.edges,
            ambiguous_spans=(),
            irrelevant_spans=(),
            control_actions=({"action": "completed", "intent_key": intent_key},),
            mutex_conflicts=sched.mutex_conflicts,
            cycles_broken=sched.cycles_broken,
            needs_llm_fallback=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def mark_failed(
        self,
        session_id: str,
        intent_key: str,
        *,
        error_message: str,
    ) -> OrchestrationPlan:
        """Isolate a partial failure on one intent without losing or cancelling sibling intents."""
        t0 = time.perf_counter()
        session = self._require_session(session_id)
        node = session.nodes.get(intent_key)
        if node is None:
            raise KeyError(f"Intent '{intent_key}' not found in session '{session_id}'")
        node.status = IntentStatus.FAILED
        node.error_message = error_message
        node.turn_updated = session.turn

        sched = self.scheduler.schedule(
            session.nodes,
            session.specs_by_key,
            session.discourse_edges,
            auth_verified=session.auth_verified,
        )
        return OrchestrationPlan(
            session_id=session.session_id,
            turn=session.turn,
            raw_text="",
            ordered_plan=sched.ordered_plan,
            execution_waves=sched.execution_waves,
            edges=sched.edges,
            ambiguous_spans=(),
            irrelevant_spans=(),
            control_actions=({"action": "failed", "intent_key": intent_key, "error": error_message},),
            mutex_conflicts=sched.mutex_conflicts,
            cycles_broken=sched.cycles_broken,
            needs_llm_fallback=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def get_session(self, session_id: str) -> SessionState:
        return self._require_session(session_id)

    def _require_session(self, session_id: str) -> SessionState:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found")
        return session

    def _propagate_slots(self, session: SessionState) -> None:
        """Opportunistically propagate newly discovered shared slots across all active tracked intents."""
        for key, node in session.nodes.items():
            if node.status in {IntentStatus.COMPLETED, IntentStatus.CANCELLED}:
                continue
            node.slots.update(session.shared_slots)
            spec = session.specs_by_key.get(key)
            if spec and spec.required_slots:
                node.missing_slots = [s for s in spec.required_slots if s not in node.slots]
                if not node.missing_slots and node.status == IntentStatus.WAITING_SLOTS:
                    node.status = IntentStatus.READY

    def _process_turn(
        self,
        session: SessionState,
        text: str,
        specs: list[IntentSpec],
        *,
        persist_session: bool,
    ) -> OrchestrationPlan:
        t0 = time.perf_counter()
        self.telemetry.total_turns += 1
        session.turn += 1

        specs_by_key = {s.key: s for s in specs}
        session.specs_by_key.update(specs_by_key)

        # Extract utterance-wide slots immediately (covers short slot-only follow-up turns like "Order #8812")
        turn_slots = extract_slots(text)
        if turn_slots:
            session.shared_slots.update(turn_slots)

        spans = self.decomposer.decompose(text)
        if not spans or not specs:
            self._propagate_slots(session)
            sched = self.scheduler.schedule(
                session.nodes,
                session.specs_by_key,
                session.discourse_edges,
                auth_verified=session.auth_verified,
            )
            return OrchestrationPlan(
                session_id=session.session_id if persist_session else None,
                turn=session.turn,
                raw_text=text,
                ordered_plan=sched.ordered_plan,
                execution_waves=sched.execution_waves,
                edges=sched.edges,
                ambiguous_spans=(),
                irrelevant_spans=(),
                control_actions=(),
                mutex_conflicts=sched.mutex_conflicts,
                cycles_broken=sched.cycles_broken,
                needs_llm_fallback=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Single batched ONNX pass scores ALL clauses at once!
        scores = self.scorer.score_batch([sp.text for sp in spans], specs)

        ambiguous_list: list[TriagedSpan] = []
        irrelevant_list: list[TriagedSpan] = []
        control_actions: list[dict[str, Any]] = []
        last_actionable_key: str | None = None

        for sp, sc in zip(spans, scores):
            self.telemetry.total_clauses += 1
            if sp.extracted_slots:
                session.shared_slots.update(sp.extracted_slots)

            triaged = self.triage_engine.triage(sp, sc, specs_by_key, known_slots=session.shared_slots)

            # Optional Stage-2 LLM disambiguation ONLY for AMBIGUOUS spans
            if triaged.bucket == TriageBucket.AMBIGUOUS and self.disambiguator is not None:
                self.telemetry.llm_disambiguations += 1
                try:
                    dis = self.disambiguator.disambiguate(triaged, specs, text)
                    if dis.intent_key and dis.intent_key in specs_by_key and dis.confidence >= 0.55:
                        spec_d = specs_by_key[dis.intent_key]
                        miss = tuple(s for s in spec_d.required_slots if s not in session.shared_slots)
                        triaged = TriagedSpan(
                            span=sp,
                            bucket=TriageBucket.ACTIONABLE,
                            intent_key=dis.intent_key,
                            confidence=dis.confidence,
                            best_cosine=triaged.best_cosine,
                            margin=triaged.margin,
                            sentiment=triaged.sentiment,
                            sentiment_confidence=triaged.sentiment_confidence,
                            reason=f"llm_disambiguated({dis.provider})",
                            candidate_intents=(dis.intent_key,),
                            missing_slots=miss,
                            needs_llm_fallback=False,
                            clarification_prompt=dis.clarification_prompt,
                        )
                except Exception:
                    self.telemetry.llm_errors += 1

            if triaged.bucket == TriageBucket.IRRELEVANT:
                self.telemetry.irrelevant_clauses += 1
                # If a short follow-up turn ONLY provided slots (e.g. "Nomor ordernya #8812"), treat as slot-fill rather than pure noise
                if sp.extracted_slots and persist_session and any(n.missing_slots for n in session.nodes.values()):
                    control_actions.append({"action": "slot_provided", "slots": dict(sp.extracted_slots)})
                else:
                    irrelevant_list.append(triaged)
                continue

            if triaged.bucket == TriageBucket.AMBIGUOUS:
                self.telemetry.ambiguous_clauses += 1
                ambiguous_list.append(triaged)
                continue

            if triaged.bucket == TriageBucket.CONTROL:
                self.telemetry.control_clauses += 1
                target_key = triaged.intent_key
                if sp.relation == DiscourseRelation.CONTROL_CANCEL and target_key:
                    if target_key in session.nodes:
                        session.nodes[target_key].status = IntentStatus.CANCELLED
                        session.nodes[target_key].turn_updated = session.turn
                        control_actions.append({"action": "cancelled", "intent_key": target_key, "span": sp.text})
                    else:
                        control_actions.append({"action": "cancel_ignored_not_active", "intent_key": target_key, "span": sp.text})
                elif sp.relation == DiscourseRelation.CONTROL_PRIORITIZE and target_key:
                    if target_key in session.nodes:
                        session.nodes[target_key].explicit_priority_rank = 0
                        session.nodes[target_key].turn_updated = session.turn
                    else:
                        # Prioritize also creates the intent if not yet tracked!
                        self._upsert_actionable(session, specs_by_key, triaged, explicit_rank_override=0)
                        last_actionable_key = target_key
                    control_actions.append({"action": "prioritized", "intent_key": target_key, "span": sp.text})
                continue

            # ACTIONABLE span
            self.telemetry.actionable_clauses += 1
            assert triaged.intent_key is not None
            key = triaged.intent_key
            self._upsert_actionable(session, specs_by_key, triaged)

            # Attach discourse-inferred dependency edge from prior actionable intent in same turn
            if last_actionable_key is not None and last_actionable_key != key:
                if sp.relation == DiscourseRelation.CONDITIONAL:
                    session.discourse_edges.append(
                        DependencyEdge(
                            source=last_actionable_key,
                            target=key,
                            edge_type=DependencyType.DISCOURSE_CONDITIONAL,
                            condition=sp.condition_text or sp.marker,
                        )
                    )
                elif sp.relation == DiscourseRelation.SEQUENTIAL:
                    session.discourse_edges.append(
                        DependencyEdge(
                            source=last_actionable_key,
                            target=key,
                            edge_type=DependencyType.DISCOURSE_SEQUENTIAL,
                        )
                    )
            last_actionable_key = key

        # Propagate all slots discovered during this turn across all active nodes
        self._propagate_slots(session)

        # Run deterministic Lexicographic Priority DAG Scheduler
        sched = self.scheduler.schedule(
            session.nodes,
            session.specs_by_key,
            session.discourse_edges,
            auth_verified=session.auth_verified,
        )

        any_fallback = any(s.needs_llm_fallback for s in ambiguous_list) or any(
            s.needs_llm_fallback for s in irrelevant_list
        )
        return OrchestrationPlan(
            session_id=session.session_id if persist_session else None,
            turn=session.turn,
            raw_text=text,
            ordered_plan=sched.ordered_plan,
            execution_waves=sched.execution_waves,
            edges=sched.edges,
            ambiguous_spans=tuple(ambiguous_list),
            irrelevant_spans=tuple(irrelevant_list),
            control_actions=tuple(control_actions),
            mutex_conflicts=sched.mutex_conflicts,
            cycles_broken=sched.cycles_broken,
            needs_llm_fallback=any_fallback,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _upsert_actionable(
        self,
        session: SessionState,
        specs_by_key: dict[str, IntentSpec],
        triaged: TriagedSpan,
        *,
        explicit_rank_override: int | None = None,
    ) -> None:
        assert triaged.intent_key is not None
        key = triaged.intent_key
        spec = specs_by_key[key]
        existing = session.nodes.get(key)
        exp_rank = explicit_rank_override if explicit_rank_override is not None else triaged.span.explicit_priority_rank

        if existing is not None and existing.status not in {IntentStatus.CANCELLED, IntentStatus.COMPLETED}:
            # Deduplicate across turns/clauses & merge metadata
            if triaged.span.text not in existing.source_spans:
                existing.source_spans.append(triaged.span.text)
            existing.confidence = max(existing.confidence, triaged.confidence)
            if triaged.sentiment == "negative":
                existing.sentiment = "negative"
            if exp_rank is not None:
                if existing.explicit_priority_rank is None or exp_rank < existing.explicit_priority_rank:
                    existing.explicit_priority_rank = exp_rank
            existing.slots.update(session.shared_slots)
            existing.turn_updated = session.turn
            return

        session.mention_counter += 1
        slots = dict(session.shared_slots)
        missing = [s for s in spec.required_slots if s not in slots]
        session.nodes[key] = TrackedIntent(
            intent_key=key,
            label=spec.label or key,
            status=IntentStatus.WAITING_SLOTS if missing else IntentStatus.READY,
            confidence=triaged.confidence,
            sentiment=triaged.sentiment,
            source_spans=[triaged.span.text],
            slots=slots,
            missing_slots=missing,
            condition=triaged.span.condition_text,
            mention_order=session.mention_counter,
            explicit_priority_rank=exp_rank,
            turn_added=session.turn,
            turn_updated=session.turn,
        )
