from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DiscourseRelation(str, Enum):
    """Explicit discourse/control relation linking a clause to the prior clause or session."""

    ROOT = "root"
    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"
    CONDITIONAL = "conditional"
    CONTROL_CANCEL = "control_cancel"
    CONTROL_PRIORITIZE = "control_prioritize"


class TriageBucket(str, Enum):
    """4-way triage outcome for every decomposed atomic clause."""

    ACTIONABLE = "actionable"
    AMBIGUOUS = "ambiguous"
    IRRELEVANT = "irrelevant"
    CONTROL = "control"


class IntentStatus(str, Enum):
    """Lifecycle states for tracked intents inside a multi-turn session."""

    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    WAITING_SLOTS = "waiting_slots"
    WAITING_CLARIFICATION = "waiting_clarification"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    FAILED = "failed"


class DependencyType(str, Enum):
    """Type of directed dependency edge in the execution DAG."""

    SCHEMA_PREREQ = "schema_prereq"
    AUTH_GATE = "auth_gate"
    DISCOURSE_SEQUENTIAL = "discourse_sequential"
    DISCOURSE_CONDITIONAL = "discourse_conditional"


@dataclass(frozen=True)
class IntentSpec:
    """Workflow intent contract with optional orchestration metadata.

    Backwards-compatible with simple `{key, label, description}` definitions while enabling
    safety tiers, hard schema prerequisites, auth gating, mutual exclusion, and required slots.
    """

    key: str
    label: str = ""
    description: str = ""
    priority_tier: int = 2  # 0=safety/emergency/auth, 1=urgent/complaint, 2=standard, 3=low/informational
    depends_on: tuple[str, ...] = ()
    requires_auth: bool = False
    is_mutating: bool = False
    mutex_with: tuple[str, ...] = ()
    required_slots: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntentSpec:
        key = str(data.get("key") or data.get("id") or "").strip()
        if not key:
            raise ValueError("IntentSpec requires a non-empty 'key' or 'id'")
        return cls(
            key=key,
            label=str(data.get("label") or ""),
            description=str(data.get("description") or ""),
            priority_tier=int(data.get("priority_tier", 2)),
            depends_on=tuple(str(x) for x in data.get("depends_on", ()) if x),
            requires_auth=bool(data.get("requires_auth", False)),
            is_mutating=bool(data.get("is_mutating", False)),
            mutex_with=tuple(str(x) for x in data.get("mutex_with", ()) if x),
            required_slots=tuple(str(x) for x in data.get("required_slots", ()) if x),
        )

    def to_rule_text(self) -> str:
        clean_key = self.key.replace("_", " ").strip()
        parts = [p.strip() for p in (self.label, self.description) if p and p.strip()]
        if not parts:
            return clean_key
        if clean_key and clean_key.lower() not in " ".join(parts).lower():
            parts.insert(0, clean_key)
        return ": ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "priority_tier": self.priority_tier,
            "depends_on": list(self.depends_on),
            "requires_auth": self.requires_auth,
            "is_mutating": self.is_mutating,
            "mutex_with": list(self.mutex_with),
            "required_slots": list(self.required_slots),
        }


@dataclass(frozen=True)
class ClauseSpan:
    """Atomic discourse-segmented clause extracted from a multi-intent utterance."""

    span_id: int
    text: str
    start_char: int
    end_char: int
    relation: DiscourseRelation
    marker: str | None = None
    condition_text: str | None = None
    explicit_priority_rank: int | None = None
    extracted_slots: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "relation": self.relation.value,
            "marker": self.marker,
            "condition_text": self.condition_text,
            "explicit_priority_rank": self.explicit_priority_rank,
            "extracted_slots": dict(self.extracted_slots),
        }


@dataclass(frozen=True)
class ClauseScore:
    """Raw zero-LLM scoring vector produced by an IntentScorer for a single clause."""

    best_key: str
    second_key: str | None
    best_cosine: float
    second_cosine: float
    margin: float
    confidence: float
    sentiment: str
    sentiment_confidence: float
    scores: dict[str, float]


@dataclass(frozen=True)
class TriagedSpan:
    """Output of the 4-way Triage Classifier for one atomic clause."""

    span: ClauseSpan
    bucket: TriageBucket
    intent_key: str | None
    confidence: float
    best_cosine: float
    margin: float
    sentiment: str
    sentiment_confidence: float
    reason: str
    candidate_intents: tuple[str, ...] = ()
    missing_slots: tuple[str, ...] = ()
    needs_llm_fallback: bool = False
    clarification_prompt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span.span_id,
            "text": self.span.text,
            "relation": self.span.relation.value,
            "bucket": self.bucket.value,
            "intent_key": self.intent_key,
            "confidence": round(self.confidence, 4),
            "best_cosine": round(self.best_cosine, 4),
            "margin": round(self.margin, 4),
            "sentiment": self.sentiment,
            "reason": self.reason,
            "candidate_intents": list(self.candidate_intents),
            "missing_slots": list(self.missing_slots),
            "needs_llm_fallback": self.needs_llm_fallback,
            "clarification_prompt": self.clarification_prompt,
        }


@dataclass(frozen=True)
class DependencyEdge:
    """Directed edge `source -> target` meaning `source` must resolve before `target`."""

    source: str
    target: str
    edge_type: DependencyType
    condition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type.value,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DependencyEdge:
        return cls(
            source=str(data["source"]),
            target=str(data["target"]),
            edge_type=DependencyType(data["edge_type"]),
            condition=data.get("condition"),
        )


@dataclass(frozen=True)
class SessionEvent:
    """Append-only audit event recorded for session state transitions and replay."""

    turn: int
    event_type: str
    intent_key: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "event_type": self.event_type,
            "intent_key": self.intent_key,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionEvent:
        return cls(
            turn=int(data.get("turn", 0)),
            event_type=str(data.get("event_type", "")),
            intent_key=data.get("intent_key"),
            detail=dict(data.get("detail") or {}),
        )


@dataclass
class TrackedIntent:
    """Mutable stateful node inside a session's intent graph."""

    intent_key: str
    label: str
    status: IntentStatus
    priority_score: tuple[int, ...] = ()
    execution_rank: int | None = None
    wave_index: int | None = None
    confidence: float = 0.0
    sentiment: str = "neutral"
    source_spans: list[str] = field(default_factory=list)
    slots: dict[str, str] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    condition: str | None = None
    synthetic: bool = False
    mention_order: int = 0
    explicit_priority_rank: int | None = None
    turn_added: int = 1
    turn_updated: int = 1
    error_message: str | None = None
    result_summary: str | None = None
    rank_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent_key": self.intent_key,
            "label": self.label,
            "status": self.status.value,
            "execution_rank": self.execution_rank,
            "wave_index": self.wave_index,
            "confidence": round(self.confidence, 4),
            "sentiment": self.sentiment,
            "source_spans": list(self.source_spans),
            "slots": dict(self.slots),
            "missing_slots": list(self.missing_slots),
            "blocked_by": list(self.blocked_by),
            "condition": self.condition,
            "synthetic": self.synthetic,
            "turn_added": self.turn_added,
            "turn_updated": self.turn_updated,
            "error_message": self.error_message,
            "result_summary": self.result_summary,
            "rank_reason": self.rank_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackedIntent:
        return cls(
            intent_key=str(data["intent_key"]),
            label=str(data.get("label", "")),
            status=IntentStatus(data["status"]),
            execution_rank=data.get("execution_rank"),
            wave_index=data.get("wave_index"),
            confidence=float(data.get("confidence", 0.0)),
            sentiment=str(data.get("sentiment", "neutral")),
            source_spans=list(data.get("source_spans") or []),
            slots=dict(data.get("slots") or {}),
            missing_slots=list(data.get("missing_slots") or []),
            blocked_by=list(data.get("blocked_by") or []),
            condition=data.get("condition"),
            synthetic=bool(data.get("synthetic", False)),
            mention_order=int(data.get("mention_order", 0)),
            explicit_priority_rank=data.get("explicit_priority_rank"),
            turn_added=int(data.get("turn_added", 1)),
            turn_updated=int(data.get("turn_updated", 1)),
            error_message=data.get("error_message"),
            result_summary=data.get("result_summary"),
            rank_reason=data.get("rank_reason"),
        )


@dataclass(frozen=True)
class ExecutionWave:
    """A set of intents with zero unsatisfied dependencies that may execute concurrently."""

    wave_index: int
    intent_keys: tuple[str, ...]
    parallelizable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_index": self.wave_index,
            "intent_keys": list(self.intent_keys),
            "parallelizable": self.parallelizable,
        }


@dataclass(frozen=True)
class OrchestrationPlan:
    """Complete deterministic output of one turn of IntentGraph orchestration."""

    session_id: str | None
    turn: int
    raw_text: str
    ordered_plan: tuple[TrackedIntent, ...]
    execution_waves: tuple[ExecutionWave, ...]
    edges: tuple[DependencyEdge, ...]
    ambiguous_spans: tuple[TriagedSpan, ...]
    irrelevant_spans: tuple[TriagedSpan, ...]
    control_actions: tuple[dict[str, Any], ...]
    mutex_conflicts: tuple[tuple[str, str], ...]
    cycles_broken: tuple[tuple[str, str], ...]
    needs_llm_fallback: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn": self.turn,
            "raw_text": self.raw_text,
            "ordered_plan": [n.to_dict() for n in self.ordered_plan],
            "execution_waves": [w.to_dict() for w in self.execution_waves],
            "edges": [e.to_dict() for e in self.edges],
            "ambiguous_spans": [s.to_dict() for s in self.ambiguous_spans],
            "irrelevant_spans": [s.to_dict() for s in self.irrelevant_spans],
            "control_actions": list(self.control_actions),
            "mutex_conflicts": [list(pair) for pair in self.mutex_conflicts],
            "cycles_broken": [list(pair) for pair in self.cycles_broken],
            "needs_llm_fallback": self.needs_llm_fallback,
            "latency_ms": round(self.latency_ms, 3),
        }

    def to_mermaid(self) -> str:
        """Render the planned intent dependency DAG as a Mermaid flowchart."""
        lines = ["flowchart TD"]
        for node in self.ordered_plan:
            rank = f"#{node.execution_rank}" if node.execution_rank is not None else "-"
            wave = f"W{node.wave_index}" if node.wave_index is not None else "HOLD"
            tag = f"{rank} [{wave}] {node.intent_key} ({node.status.value})"
            lines.append(f'    {node.intent_key}["{tag}"]')
        for edge in self.edges:
            if edge.condition:
                cond = edge.condition.replace('"', "'")
                lines.append(f'    {edge.source} -->|"{edge.edge_type.value}: {cond}"| {edge.target}')
            else:
                lines.append(f'    {edge.source} -->|"{edge.edge_type.value}"| {edge.target}')
        return "\n".join(lines)
