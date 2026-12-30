from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from intentgraph.application.calibrator import CalibrationReport, CalibrationSample, TriageCalibrator
from intentgraph.application.discovery import DiscoveryReport, OpenIntentDiscoverer
from intentgraph.application.ports import IntentScorer, LLMDisambiguator
from intentgraph.domain.dag_scheduler import AUTH_NODE_KEY, PriorityDAGScheduler
from intentgraph.domain.decomposer import DiscourseClauseDecomposer
from intentgraph.domain.slots import RegexSlotExtractor, SlotExtractor
from intentgraph.domain.models import (
    DependencyEdge,
    DependencyType,
    DiscourseRelation,
    IntentSpec,
    IntentStatus,
    OrchestrationPlan,
    SessionEvent,
    TrackedIntent,
    TriageBucket,
    TriagedSpan,
)
from intentgraph.domain.triage import FourWayTriageEngine, TriageConfig
from intentgraph.infrastructure.session_store import InMemorySessionStore, SessionStore


@dataclass
class OrchestratorTelemetry:
    total_turns: int = 0
    idempotent_replays: int = 0
    total_clauses: int = 0
    actionable_clauses: int = 0
    ambiguous_clauses: int = 0
    irrelevant_clauses: int = 0
    control_clauses: int = 0
    branches_skipped: int = 0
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
            "idempotent_replays": self.idempotent_replays,
            "total_clauses": self.total_clauses,
            "actionable_clauses": self.actionable_clauses,
            "ambiguous_clauses": self.ambiguous_clauses,
            "irrelevant_clauses": self.irrelevant_clauses,
            "control_clauses": self.control_clauses,
            "branches_skipped": self.branches_skipped,
            "llm_disambiguations": self.llm_disambiguations,
            "llm_errors": self.llm_errors,
            "llm_avoided_pct": self.llm_avoided_pct,
        }

    def to_prometheus(self, active_sessions: int = 0) -> str:
        lines = [
            "# HELP intentgraph_turns_total Total orchestration turns processed.",
            "# TYPE intentgraph_turns_total counter",
            f"intentgraph_turns_total {self.total_turns}",
            "# HELP intentgraph_clauses_total Total clauses triaged by bucket.",
            "# TYPE intentgraph_clauses_total counter",
            f'intentgraph_clauses_total{{bucket="actionable"}} {self.actionable_clauses}',
            f'intentgraph_clauses_total{{bucket="ambiguous"}} {self.ambiguous_clauses}',
            f'intentgraph_clauses_total{{bucket="irrelevant"}} {self.irrelevant_clauses}',
            f'intentgraph_clauses_total{{bucket="control"}} {self.control_clauses}',
            "# HELP intentgraph_llm_disambiguations_total Total Stage-2 LLM disambiguation calls.",
            "# TYPE intentgraph_llm_disambiguations_total counter",
            f"intentgraph_llm_disambiguations_total {self.llm_disambiguations}",
            "# HELP intentgraph_idempotent_replays_total Total duplicate webhook turns served from idempotency cache.",
            "# TYPE intentgraph_idempotent_replays_total counter",
            f"intentgraph_idempotent_replays_total {self.idempotent_replays}",
            "# HELP intentgraph_branches_skipped_total Conditional DAG branches pruned via SKIPPED status.",
            "# TYPE intentgraph_branches_skipped_total counter",
            f"intentgraph_branches_skipped_total {self.branches_skipped}",
            "# HELP intentgraph_active_sessions Current active sessions in session store.",
            "# TYPE intentgraph_active_sessions gauge",
            f"intentgraph_active_sessions {active_sessions}",
        ]
        return "\n".join(lines) + "\n"


@dataclass
class SessionState:
    """Persistent multi-turn dialogue state tracking intents, shared slots, dependencies, audit log & auth."""

    session_id: str
    turn: int = 0
    auth_verified: bool = False
    shared_slots: dict[str, str] = field(default_factory=dict)
    nodes: dict[str, TrackedIntent] = field(default_factory=dict)
    discourse_edges: list[DependencyEdge] = field(default_factory=list)
    mention_counter: int = 0
    specs_by_key: dict[str, IntentSpec] = field(default_factory=dict)
    events: list[SessionEvent] = field(default_factory=list)
    seen_idempotency_keys: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record_event(self, event_type: str, intent_key: str | None = None, **detail: Any) -> None:
        self.events.append(SessionEvent(turn=self.turn, event_type=event_type, intent_key=intent_key, detail=detail))
        if len(self.events) > 500:
            self.events = self.events[-500:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn": self.turn,
            "auth_verified": self.auth_verified,
            "shared_slots": dict(self.shared_slots),
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "discourse_edges": [e.to_dict() for e in self.discourse_edges],
            "mention_counter": self.mention_counter,
            "specs_by_key": {k: v.to_dict() for k, v in self.specs_by_key.items()},
            "events": [ev.to_dict() for ev in self.events],
            "seen_idempotency_keys": dict(self.seen_idempotency_keys),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionState:
        return cls(
            session_id=str(data["session_id"]),
            turn=int(data.get("turn", 0)),
            auth_verified=bool(data.get("auth_verified", False)),
            shared_slots=dict(data.get("shared_slots") or {}),
            nodes={k: TrackedIntent.from_dict(v) for k, v in (data.get("nodes") or {}).items()},
            discourse_edges=[DependencyEdge.from_dict(e) for e in (data.get("discourse_edges") or [])],
            mention_counter=int(data.get("mention_counter", 0)),
            specs_by_key={k: IntentSpec.from_dict(v) for k, v in (data.get("specs_by_key") or {}).items()},
            events=[SessionEvent.from_dict(ev) for ev in (data.get("events") or [])],
            seen_idempotency_keys=dict(data.get("seen_idempotency_keys") or {}),
        )


class IntentGraphOrchestrator:
    """Thread-safe, durable Sub-2ms Zero-LLM Multi-Intent DAG Orchestrator & Stateful Dialogue Tracker.

    Production capabilities:
    - Reentrant locking (`RLock`) for safe concurrent ASGI/multi-thread access.
    - Pluggable `SessionStore` (bounded LRU+TTL in-memory default or crash-safe WAL `SQLiteSessionStore`).
    - Webhook idempotency keys (`idempotency_key`) preventing duplicate turn mutations on retries.
    - Conditional branch pruning (`SKIPPED`) when prerequisite outcomes negate conditional edges.
    - Append-only session audit trail (`events`) and deterministic `rank_reason` explainability.
    """

    def __init__(
        self,
        scorer: IntentScorer,
        *,
        decomposer: DiscourseClauseDecomposer | None = None,
        triage_engine: FourWayTriageEngine | None = None,
        scheduler: PriorityDAGScheduler | None = None,
        disambiguator: LLMDisambiguator | None = None,
        session_store: SessionStore | None = None,
        slot_extractor: SlotExtractor | None = None,
        max_ood_buffer: int = 5_000,
    ) -> None:
        self.scorer = scorer
        self.slot_extractor: SlotExtractor = slot_extractor or (
            decomposer.slot_extractor if decomposer is not None else RegexSlotExtractor()
        )
        self.decomposer = decomposer or DiscourseClauseDecomposer(slot_extractor=self.slot_extractor)
        self.triage_engine = triage_engine or FourWayTriageEngine(
            TriageConfig(min_cosine_floor=scorer.min_cosine_floor)
        )
        self.scheduler = scheduler or PriorityDAGScheduler()
        self.disambiguator = disambiguator
        self.session_store: SessionStore = session_store or InMemorySessionStore()
        self._lock = threading.RLock()
        self._ood_buffer: deque[str] = deque(maxlen=max(10, max_ood_buffer))
        self.telemetry = OrchestratorTelemetry()

    @property
    def ood_buffer(self) -> list[str]:
        with self._lock:
            return list(self._ood_buffer)

    def apply_calibration(self, config: TriageConfig) -> None:
        """Hot-swap the triage thresholds thread-safely at runtime."""
        with self._lock:
            self.triage_engine = FourWayTriageEngine(config)

    def calibrate(
        self,
        specs: list[IntentSpec | dict[str, Any]],
        samples: list[CalibrationSample | dict[str, Any]],
        *,
        apply: bool = True,
    ) -> CalibrationReport:
        """Auto-calibrate OOD and ambiguity thresholds in <50ms from labeled examples."""
        report = TriageCalibrator(self.scorer).fit(specs, samples, base_config=self.triage_engine.config)
        if apply:
            self.apply_calibration(report.tuned_config)
        return report

    def discover_emerging_intents(
        self,
        utterances: list[str] | None = None,
        *,
        similarity_threshold: float = 0.45,
        min_cluster_size: int = 3,
        max_clusters: int = 20,
    ) -> DiscoveryReport:
        """Cluster provided utterances (or accumulated OOD logs) to surface new unlabeled intent candidates."""
        target = utterances if utterances is not None else self.ood_buffer
        return OpenIntentDiscoverer(self.scorer).discover(
            target,
            similarity_threshold=similarity_threshold,
            min_cluster_size=min_cluster_size,
            max_clusters=max_clusters,
        )

    @property
    def active_session_count(self) -> int:
        return self.session_store.count()

    def _normalize_specs(self, specs: list[IntentSpec | dict[str, Any]]) -> list[IntentSpec]:
        return [s if isinstance(s, IntentSpec) else IntentSpec.from_dict(s) for s in specs]

    def _load_session(self, session_id: str) -> SessionState | None:
        raw = self.session_store.get(session_id)
        return SessionState.from_dict(raw) if raw is not None else None

    def _save_session(self, session: SessionState) -> None:
        self.session_store.save(session.session_id, session.to_dict())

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
        idempotency_key: str | None = None,
    ) -> OrchestrationPlan:
        """Thread-safe stateful multi-turn ingestion with optional webhook idempotency deduplication."""
        with self._lock:
            session = self._load_session(session_id)
            if session is None:
                session = SessionState(session_id=session_id)

            if idempotency_key and idempotency_key in session.seen_idempotency_keys:
                self.telemetry.idempotent_replays += 1
                cached = session.seen_idempotency_keys[idempotency_key]
                sched = self.scheduler.schedule(
                    session.nodes,
                    session.specs_by_key,
                    session.discourse_edges,
                    auth_verified=session.auth_verified,
                )
                return OrchestrationPlan(
                    session_id=session.session_id,
                    turn=int(cached.get("turn", session.turn)),
                    raw_text=text,
                    ordered_plan=sched.ordered_plan,
                    execution_waves=sched.execution_waves,
                    edges=sched.edges,
                    ambiguous_spans=(),
                    irrelevant_spans=(),
                    control_actions=({"action": "idempotent_replay", "idempotency_key": idempotency_key},),
                    mutex_conflicts=sched.mutex_conflicts,
                    cycles_broken=sched.cycles_broken,
                    needs_llm_fallback=bool(cached.get("needs_llm_fallback", False)),
                    latency_ms=0.05,
                )

            if auth_verified is not None:
                session.auth_verified = auth_verified
            if extra_slots:
                session.shared_slots.update(extra_slots)

            plan = self._process_turn(session, text, self._normalize_specs(specs), persist_session=True)
            if idempotency_key:
                session.seen_idempotency_keys[idempotency_key] = {
                    "turn": session.turn,
                    "needs_llm_fallback": plan.needs_llm_fallback,
                }
                if len(session.seen_idempotency_keys) > 200:
                    oldest_key = next(iter(session.seen_idempotency_keys))
                    del session.seen_idempotency_keys[oldest_key]
            self._save_session(session)
            return plan

    def mark_completed(
        self,
        session_id: str,
        intent_key: str,
        *,
        result_summary: str | None = None,
        produced_slots: dict[str, str] | None = None,
        condition_outcomes: dict[str, bool] | None = None,
    ) -> OrchestrationPlan:
        """Mark an intent completed, propagate output slots, prune false conditional branches, and reschedule."""
        t0 = time.perf_counter()
        with self._lock:
            session = self._require_session(session_id)
            node = session.nodes.get(intent_key)
            if node is None:
                raise KeyError(f"Intent '{intent_key}' not found in session '{session_id}'")

            node.status = IntentStatus.COMPLETED
            node.result_summary = result_summary
            node.turn_updated = session.turn
            session.record_event("intent_completed", intent_key, result_summary=result_summary)

            if intent_key == AUTH_NODE_KEY:
                session.auth_verified = True
            if produced_slots:
                session.shared_slots.update(produced_slots)
                self._propagate_slots(session)

            # Conditional branch pruning: if caller evaluated downstream conditional edge(s) as False, mark SKIPPED!
            skipped_keys: list[str] = []
            if condition_outcomes:
                for target_key, cond_met in condition_outcomes.items():
                    if not cond_met and target_key in session.nodes:
                        t_node = session.nodes[target_key]
                        if t_node.status not in {IntentStatus.COMPLETED, IntentStatus.CANCELLED, IntentStatus.SKIPPED}:
                            t_node.status = IntentStatus.SKIPPED
                            t_node.result_summary = f"Skipped: prerequisite condition from '{intent_key}' evaluated False"
                            t_node.turn_updated = session.turn
                            skipped_keys.append(target_key)
                            self.telemetry.branches_skipped += 1
                            session.record_event("intent_skipped", target_key, source=intent_key)

            sched = self.scheduler.schedule(
                session.nodes,
                session.specs_by_key,
                session.discourse_edges,
                auth_verified=session.auth_verified,
            )
            self._save_session(session)

            actions: list[dict[str, Any]] = [{"action": "completed", "intent_key": intent_key}]
            for sk in skipped_keys:
                actions.append({"action": "skipped_condition_false", "intent_key": sk, "source": intent_key})

            return OrchestrationPlan(
                session_id=session.session_id,
                turn=session.turn,
                raw_text="",
                ordered_plan=sched.ordered_plan,
                execution_waves=sched.execution_waves,
                edges=sched.edges,
                ambiguous_spans=(),
                irrelevant_spans=(),
                control_actions=tuple(actions),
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
        with self._lock:
            session = self._require_session(session_id)
            node = session.nodes.get(intent_key)
            if node is None:
                raise KeyError(f"Intent '{intent_key}' not found in session '{session_id}'")
            node.status = IntentStatus.FAILED
            node.error_message = error_message
            node.turn_updated = session.turn
            session.record_event("intent_failed", intent_key, error=error_message)

            sched = self.scheduler.schedule(
                session.nodes,
                session.specs_by_key,
                session.discourse_edges,
                auth_verified=session.auth_verified,
            )
            self._save_session(session)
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

    def retry_intent(self, session_id: str, intent_key: str) -> OrchestrationPlan:
        """Reset a FAILED intent back into the active scheduling DAG for localized retry."""
        t0 = time.perf_counter()
        with self._lock:
            session = self._require_session(session_id)
            node = session.nodes.get(intent_key)
            if node is None:
                raise KeyError(f"Intent '{intent_key}' not found in session '{session_id}'")
            node.status = IntentStatus.PENDING
            node.error_message = None
            node.turn_updated = session.turn
            session.record_event("intent_retried", intent_key)

            sched = self.scheduler.schedule(
                session.nodes,
                session.specs_by_key,
                session.discourse_edges,
                auth_verified=session.auth_verified,
            )
            self._save_session(session)
            return OrchestrationPlan(
                session_id=session.session_id,
                turn=session.turn,
                raw_text="",
                ordered_plan=sched.ordered_plan,
                execution_waves=sched.execution_waves,
                edges=sched.edges,
                ambiguous_spans=(),
                irrelevant_spans=(),
                control_actions=({"action": "retried", "intent_key": intent_key},),
                mutex_conflicts=sched.mutex_conflicts,
                cycles_broken=sched.cycles_broken,
                needs_llm_fallback=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def get_session(self, session_id: str) -> SessionState:
        with self._lock:
            return self._require_session(session_id)

    def _require_session(self, session_id: str) -> SessionState:
        session = self._load_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found")
        return session

    def _propagate_slots(self, session: SessionState) -> None:
        """Opportunistically propagate newly discovered shared slots across all active tracked intents."""
        for key, node in session.nodes.items():
            if node.status in {IntentStatus.COMPLETED, IntentStatus.CANCELLED, IntentStatus.SKIPPED}:
                continue
            prev_missing = list(node.missing_slots)
            node.slots.update(session.shared_slots)
            spec = session.specs_by_key.get(key)
            if spec and spec.required_slots:
                node.missing_slots = [s for s in spec.required_slots if s not in node.slots]
                if prev_missing and not node.missing_slots and node.status == IntentStatus.WAITING_SLOTS:
                    node.status = IntentStatus.READY
                    session.record_event("slots_satisfied", key, slots=dict(session.shared_slots))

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
        session.record_event("turn_ingested", detail={"text_len": len(text)})

        specs_by_key = {s.key: s for s in specs}
        session.specs_by_key.update(specs_by_key)

        turn_slots = self.slot_extractor.extract(text)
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
                if sp.extracted_slots and persist_session and any(n.missing_slots for n in session.nodes.values()):
                    control_actions.append({"action": "slot_provided", "slots": dict(sp.extracted_slots)})
                else:
                    irrelevant_list.append(triaged)
                    if triaged.reason != "greeting_or_filler":
                        with self._lock:
                            self._ood_buffer.append(sp.text)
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
                        session.record_event("intent_cancelled", target_key, span=sp.text)
                        control_actions.append({"action": "cancelled", "intent_key": target_key, "span": sp.text})
                    else:
                        control_actions.append({"action": "cancel_ignored_not_active", "intent_key": target_key, "span": sp.text})
                elif sp.relation == DiscourseRelation.CONTROL_PRIORITIZE and target_key:
                    if target_key in session.nodes:
                        session.nodes[target_key].explicit_priority_rank = 0
                        session.nodes[target_key].turn_updated = session.turn
                    else:
                        self._upsert_actionable(session, specs_by_key, triaged, explicit_rank_override=0)
                        last_actionable_key = target_key
                    session.record_event("intent_prioritized", target_key, span=sp.text)
                    control_actions.append({"action": "prioritized", "intent_key": target_key, "span": sp.text})
                continue

            self.telemetry.actionable_clauses += 1
            assert triaged.intent_key is not None
            key = triaged.intent_key
            self._upsert_actionable(session, specs_by_key, triaged)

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

        self._propagate_slots(session)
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

        if existing is not None and existing.status not in {
            IntentStatus.CANCELLED,
            IntentStatus.COMPLETED,
            IntentStatus.SKIPPED,
        }:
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
            session.record_event("intent_merged", key, span=triaged.span.text)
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
        session.record_event("intent_added", key, span=triaged.span.text, missing_slots=missing)
